"""Mission-chain scheduler v2 for Decode the Storm (WP-21).

The scheduler keeps the rolling-horizon auction/local-improvement structure
from v1 but evaluates mission chains before proposing work:

    current -> pickup hub -> deliver order(s) -> safe pad

Key WP-21 behaviors:
- Mission-chain feasibility uses conservative storm/surge/wind-aware route
  estimates and the aligned controller reserve guard
  (`energy * 1.25 + min(20, max(6, 0.20 * max_battery))` to a safe non-NFZ
  pad; powered/storm-free pads preferred, storm-covered/outage pads allowed as
  dock fallbacks).
- Two-tier evaluation: all proposals use fast conservative chain estimates;
  the top-K productive proposals per drone are replayed with full multi-tick
  `MotionPlanner.evaluate_route` simulation and cached.
- Storms are soft physical hazards: crossing/hovering is allowed when the
  reserve remains feasible; only the reserve/crash limit causes a divert.
- Charge proposals are emitted only when no productive mission is feasible or
  reserve demands it; charging under storms is allowed and powered alternate
  pads are preferred over waiting at an outage hub.
- Recon continuation tracks recent scans and boosts newly revealed orders for
  the scanning drone; payload fit is enforced and heavy orders are delegated
  to capable HEAVY/runner drones. Mission continuation/hysteresis keeps an
  ongoing feasible task across ticks without compounding on repeated calls.
- Mission-aware one-hop relay handoff is supported when a docked loaded drone
  cannot safely continue a delivery chain and a helper at the same hub can.

Outputs `TaskAssignment` objects ordered by the current drone draft order;
kinds remain compatible with `rl/candidates.py` and `rl/features.py`.
Runtime dependencies: Python stdlib + `skyfleet` helpers + local runtime
modules. Never reads scenario JSON files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from skyfleet.helpers import (
    DELIVERY_RADIUS,
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    distance,
    eta_ticks,
    intersects_storm,
    segment_intersects_circle,
)

from .candidates import CandidateGenerator, ReservationState
from .features import candidate_matches_task
from .forward_model import WorldPredictor, freshness_at
from .missions import (
    MissionEvaluator,
    MissionResult,
    delivery_sequence,
    order_expected_value,
)
from .motion_planner import MotionPlanner
from .types import Candidate, TaskAssignment
from .utils import clamp01, find_dock_hub


@dataclass
class SchedulerConfig:
    """Heuristic weights + mission-chain safety parameters for scheduler v2."""

    charge_threshold: float = 0.32
    critical_battery_ratio: float = 0.15
    charge_score_scale: float = 2.0
    critical_charge_bonus: float = 1.5
    stranded_charge_bonus: float = 0.6
    distance_penalty: float = 0.00002
    energy_penalty: float = 0.0004
    nfz_route_penalty: float = 0.6
    # Small routing preference only; storm costs are modeled physically as
    # time/energy/exposure in the mission chain rather than hard penalties.
    storm_route_penalty: float = 0.01
    safety_battery_margin: float = 8.0
    hysteresis_bonus: float = 0.03
    recon_order_value: float = 0.20
    recon_discount_per_tick: float = 0.004
    reposition_score: float = 0.05
    pending_charge_pads: bool = True
    enable_relay: bool = True
    max_local_improvement_passes: int = 2
    # WP-21 mission-chain parameters.
    mission_safety_factor: float = 1.25
    mission_margin_min: float = 6.0
    mission_margin_max: float = 20.0
    mission_margin_battery_frac: float = 0.20
    mission_reserve_sample_count: int = 5
    mission_reserve_tolerance: float = 0.5
    mission_top_k: int = 2
    mission_continuation_bonus: float = 0.05
    post_scan_bonus: float = 0.25
    post_scan_memory_ticks: int = 30
    pickup_try_orders: int = 3
    pickup_hub_candidates: int = 4
    role_heavy_batch_bonus: float = 0.10
    role_heavy_small_penalty: float = 0.30
    role_heavy_long_value_threshold: float = 0.75
    role_heavy_long_eta: int = 30
    role_heavy_long_penalty: float = 0.10
    relay_unload_score: float = 2.5
    storm_reposition_penalty: float = 0.0


@dataclass
class _Proposal:
    drone_id: str
    kind: str
    order_ids: list[str] = field(default_factory=list)
    hub_id: str | None = None
    point: tuple[float, float] | None = None
    score: float = 0.0
    eta_ticks: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    mission_result: MissionResult | None = None
    chain_type: str | None = None
    chain_hub: dict[str, Any] | None = None
    chain_orders: list[dict[str, Any]] = field(default_factory=list)
    chain_point: tuple[float, float] | None = None
    chain_context: dict[str, Any] = field(default_factory=dict)


class TaskScheduler:
    """Persistent rolling-horizon mission-chain scheduler."""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self.missions = MissionEvaluator()
        self.plan: dict[str, TaskAssignment] = {}
        self.last_tick: int = -1
        self.history: list[dict[str, Any]] = []
        self._active_zone_ids: set[str] = set()
        self._visible_order_ids: set[str] = set()
        self._prev_zones: dict[str, dict[str, Any]] = {}
        self._prev_drones: dict[str, dict[str, Any]] = {}
        self._post_scan_records: dict[str, list[dict[str, Any]]] = {}
        self._continuation_plan: dict[str, TaskAssignment] = {}
        self._continuation_tick: int = -1

    def reset(self) -> None:
        self.plan = {}
        self.last_tick = -1
        self.history = []
        self.missions.reset()
        self._active_zone_ids = set()
        self._visible_order_ids = set()
        self._prev_zones = {}
        self._prev_drones = {}
        self._post_scan_records = {}
        self._continuation_plan = {}
        self._continuation_tick = -1

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _priority_weight(order: dict[str, Any]) -> float:
        return {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}.get(
            order.get("priority", "STANDARD"), 1.0
        )

    def _expected_order_score(
        self,
        order: dict[str, Any],
        tick: int,
        travel_ticks: int,
        *,
        loaded: bool,
        load_start_tick: int | None = None,
    ) -> float:
        deadline = int(order.get("deadline_tick", tick + 100))
        expire = int(order.get("expire_tick", deadline + 30))
        arrival = tick + travel_ticks
        if arrival > expire:
            return 0.0
        if loaded:
            fresh = freshness_at(order, arrival) if order.get("perishable") else 1.0
        elif order.get("perishable") and load_start_tick is not None:
            decay = float(order.get("decay_rate", 0.0))
            fresh = max(
                0.35, min(1.0, 1.0 - decay * max(0, arrival - load_start_tick))
            )
        else:
            fresh = 1.0
        return order_expected_value(order, arrival, fresh)

    def _route_estimate(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        tick: int,
        predictor: WorldPredictor,
        payload_weight: float | None = None,
    ) -> dict[str, Any]:
        """Cheap legacy direct-segment estimate used for order ranking."""
        x, y = float(drone["x"]), float(drone["y"])
        dist = distance(x, y, target_x, target_y)
        storms = predictor.storms_at(tick)
        nfzs = predictor.active_nfzs_at(tick)
        nfz_hit = any(
            segment_intersects_circle(
                x, y, target_x, target_y, z["x"], z["y"], z["radius"]
            )
            for z in nfzs
        )
        storm_hit = bool(
            storms and intersects_storm(x, y, target_x, target_y, storms)
        )
        try:
            eta = int(
                eta_ticks(
                    drone,
                    target_x,
                    target_y,
                    wind=predictor.wind_at(tick),
                    storms=storms,
                    no_fly_zones=nfzs,
                )
            )
        except Exception:
            eta = max(
                1, int(dist / max(1.0, float(drone.get("max_speed", 20.0))))
            )
        if dist <= 1e-6:
            eta = 0
        max_speed = float(
            drone.get(
                "max_speed",
                DRONE_SPECS[drone["drone_class"]]["max_speed"],
            )
        )
        base_drain = float(
            drone.get(
                "base_drain",
                DRONE_SPECS[drone["drone_class"]]["base_drain"],
            )
        )
        payload = (
            float(drone.get("payload_weight", 0.0))
            if payload_weight is None
            else float(payload_weight)
        )
        energy_est = (
            base_drain * max(1, eta)
            + 0.035 * dist
            + 0.12 * payload * max(1, eta)
        ) * (2.4 if storm_hit else 1.0)
        if nfz_hit:
            energy_est += 6.0
        penalty = (
            self.config.distance_penalty * dist
            + self.config.energy_penalty * energy_est
        )
        if nfz_hit:
            penalty += self.config.nfz_route_penalty
        if storm_hit:
            penalty += self.config.storm_route_penalty
        return {
            "dist": dist,
            "eta": max(0, eta),
            "nfz_hit": nfz_hit,
            "storm_hit": storm_hit,
            "energy_est": energy_est,
            "penalty": penalty,
        }

    def _chain_penalty(self, result: MissionResult, cfg: SchedulerConfig | None = None) -> float:
        cfg = cfg or self.config
        penalty = (
            cfg.distance_penalty * float(result.total_distance)
            + cfg.energy_penalty * float(result.total_energy)
        )
        if result.nfz_blocked:
            penalty += cfg.nfz_route_penalty
        if result.storm_exposure > 0.0:
            penalty += cfg.storm_route_penalty * float(result.storm_exposure)
        return penalty

    def _post_scan_ids(self, drone_id: str, tick: int) -> set[str]:
        memory = int(self.config.post_scan_memory_ticks)
        records = self._post_scan_records.get(drone_id, [])
        ids = {
            str(rec.get("order_id"))
            for rec in records
            if int(tick) - int(rec.get("tick", tick)) <= memory
        }
        return ids

    def _score_order_chain(
        self,
        result: MissionResult,
        drone: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        cfg: SchedulerConfig,
        post_scan_ids: set[str],
    ) -> tuple[float, float, float]:
        """Return (score, expected_sum, penalty) for a delivery/pickup chain."""
        expected_sum = sum(float(o.expected_value) for o in result.orders)
        score = float(expected_sum)
        if not orders:
            return 0.0, 0.0, self._chain_penalty(result, cfg)
        drone_class = str(drone.get("drone_class", "SCOUT")).upper()
        total_weight = sum(float(o.get("weight", 0.0)) for o in orders)
        max_weight = max(float(o.get("weight", 0.0)) for o in orders)
        runner_cap = float(DRONE_SPECS["RUNNER"]["max_payload"])
        if drone_class == "HEAVY":
            heavy_batch = max_weight > runner_cap or total_weight > runner_cap
            if heavy_batch:
                score *= 1.0 + float(cfg.role_heavy_batch_bonus)
            else:
                score *= 1.0 - float(cfg.role_heavy_small_penalty)
                if (
                    result.total_ticks >= int(cfg.role_heavy_long_eta)
                    and expected_sum < float(cfg.role_heavy_long_value_threshold)
                ):
                    score *= 1.0 - float(cfg.role_heavy_long_penalty)
        if post_scan_ids and any(
            str(o.get("id", "")) in post_scan_ids for o in orders
        ):
            score *= 1.0 + float(cfg.post_scan_bonus)
        penalty = self._chain_penalty(result, cfg)
        return float(score - penalty), float(expected_sum), float(penalty)

    def _update_chain_metadata(
        self,
        proposal: _Proposal,
        result: MissionResult,
        expected_sum: float,
    ) -> None:
        meta = proposal.metadata
        meta["expected_value"] = float(expected_sum)
        meta["battery_est"] = float(result.total_energy)
        meta["nfz_hit"] = bool(result.nfz_blocked)
        meta["storm_exposure_frac"] = float(result.storm_exposure)
        meta["safe_pad_id"] = result.safe_pad_id
        meta["reserve_margin"] = result.reserve_margin
        meta["mission_chain"] = True
        meta["full_validated"] = bool(result.validated_full)
        if result.orders:
            meta["expected_delivery_ticks"] = max(
                (int(o.delivery_tick or result.end_tick) for o in result.orders),
                default=result.end_tick,
            )
        proposal.eta_ticks = int(result.total_ticks)

    # ------------------------------------------------------------------ recon tracking
    def _update_scan_tracking(self, state: dict[str, Any], tick: int) -> None:
        if self.last_tick >= 0 and tick <= self.last_tick:
            return
        current_zones = {
            str(z.get("id", "")): dict(z)
            for z in state.get("recon_zones", [])
            if not z.get("scanned", False)
        }
        current_order_ids = {
            str(o.get("id", "")) for o in state.get("orders", [])
        }
        current_drones = {
            str(d.get("id", "")): dict(d)
            for d in state.get("drones", [])
            if not d.get("crashed", False)
        }
        if self.last_tick >= 0:
            disappeared = set(self._prev_zones) - set(current_zones)
            new_order_ids = current_order_ids - self._visible_order_ids
            if disappeared and new_order_ids:
                # Prefer the drone whose previous plan was scanning the zone;
                # fall back to drones near the disappeared zone at scan time.
                for did, task in self.plan.items():
                    if task.kind == "scan" and str(
                        task.metadata.get("zone_id", "")
                    ) in disappeared:
                        records = self._post_scan_records.setdefault(did, [])
                        for oid in sorted(new_order_ids):
                            records.append(
                                {
                                    "order_id": oid,
                                    "tick": int(tick),
                                    "zone_id": str(
                                        task.metadata.get("zone_id", "")
                                    ),
                                }
                            )
                for zid in sorted(disappeared):
                    zone = self._prev_zones.get(zid)
                    if not zone:
                        continue
                    zx = float(zone.get("x", 0.0))
                    zy = float(zone.get("y", 0.0))
                    for did, prev in self._prev_drones.items():
                        if any(
                            rec.get("tick") == tick
                            and rec.get("order_id") in new_order_ids
                            for rec in self._post_scan_records.get(did, [])
                        ):
                            continue
                        sensor = float(
                            prev.get(
                                "sensor_radius",
                                DRONE_SPECS.get(
                                    str(prev.get("drone_class", "SCOUT")),
                                    DRONE_SPECS["SCOUT"],
                                )["sensor_radius"],
                            )
                        )
                        if (
                            distance(
                                float(prev.get("x", 0.0)),
                                float(prev.get("y", 0.0)),
                                zx,
                                zy,
                            )
                            <= sensor + 16.0
                        ):
                            records = self._post_scan_records.setdefault(
                                did, []
                            )
                            for oid in sorted(new_order_ids):
                                records.append(
                                    {
                                        "order_id": oid,
                                        "tick": int(tick),
                                        "zone_id": zid,
                                    }
                                )
        # Prune expired/revealed memory.
        memory = int(self.config.post_scan_memory_ticks)
        for did in list(self._post_scan_records):
            kept = [
                rec
                for rec in self._post_scan_records[did]
                if int(tick) - int(rec.get("tick", tick)) <= memory
                and str(rec.get("order_id")) in current_order_ids
            ]
            if kept:
                self._post_scan_records[did] = kept
            else:
                self._post_scan_records.pop(did, None)
        self._active_zone_ids = set(current_zones)
        self._visible_order_ids = current_order_ids
        self._prev_zones = current_zones
        self._prev_drones = current_drones

    # ------------------------------------------------------------------ full validation
    def _validate_proposal_full(
        self,
        proposal: _Proposal,
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: MotionPlanner,
        orders_by_id: dict[str, dict[str, Any]],
        hub_by_id: dict[str, dict[str, Any]],
    ) -> MissionResult | None:
        chain_type = proposal.chain_type
        if chain_type not in ("deliver", "pickup", "scan"):
            return proposal.mission_result
        tick = int(state.get("tick", 0))
        order_objs = [
            orders_by_id[oid]
            for oid in proposal.order_ids
            if oid in orders_by_id
        ]
        if chain_type == "pickup":
            hub = (
                proposal.chain_hub
                if proposal.chain_hub is not None
                else hub_by_id.get(proposal.hub_id or "")
            )
            if hub is None or len(order_objs) != len(proposal.order_ids):
                return None
            point = None
        elif chain_type == "deliver":
            if len(order_objs) != len(proposal.order_ids):
                return None
            hub = None
            point = proposal.chain_point
        else:
            hub = None
            point = proposal.chain_point or proposal.point
        key = (
            chain_type,
            str(drone.get("id", "")),
            tuple(proposal.order_ids),
            str(proposal.hub_id or ""),
            (
                round(float(point[0]), 2),
                round(float(point[1]), 2),
            )
            if point is not None
            else None,
            round(float(drone.get("x", 0.0)), 2),
            round(float(drone.get("y", 0.0)), 2),
            round(float(drone.get("battery", 0.0)), 2),
            round(float(drone.get("payload_weight", 0.0)), 2),
            tick,
        )
        cached = self.missions._full_cache.get(key)
        if cached is not None:
            return cached
        if chain_type == "deliver":
            result = self.missions.evaluate_delivery_full(
                drone,
                order_objs,
                tick,
                state,
                predictor,
                planner,
                self.config,
            )
        elif chain_type == "pickup":
            assert hub is not None
            result = self.missions.evaluate_pickup_full(
                drone,
                hub,
                order_objs,
                tick,
                state,
                predictor,
                planner,
                self.config,
            )
        else:
            assert point is not None
            result = self.missions.evaluate_scan_full(
                drone,
                point,
                tick,
                state,
                predictor,
                planner,
                self.config,
            )
        self.missions._full_cache[key] = result
        return result

    # ------------------------------------------------------------------ proposal generation
    def _build_proposals(
        self,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: MotionPlanner | None,
    ) -> list[_Proposal]:
        cfg = self.config
        tick = int(state.get("tick", 0))
        hubs = list(state.get("hubs", []))
        hub_by_id = {h["id"]: h for h in hubs}
        orders = list(state.get("orders", []))
        orders_by_id = {o["id"]: o for o in orders}
        available_orders = [
            o for o in orders if o.get("status") == "AVAILABLE"
        ]
        visible_nfzs = predictor.visible_nfzs_at(tick)
        self.missions.begin_tick(tick)
        proposals: list[_Proposal] = []

        for drone in state.get("drones", []):
            if drone.get("crashed", False):
                continue
            did = drone["id"]
            dx, dy = float(drone["x"]), float(drone["y"])
            battery = float(drone["battery"])
            max_battery = max(1e-9, float(drone.get("max_battery", 1.0)))
            ratio = battery / max_battery
            docked = find_dock_hub(dx, dy, hubs)
            payload_weight = float(drone.get("payload_weight", 0.0))
            max_payload = float(drone.get("max_payload", 0.0))
            remaining_cap = max(0.0, max_payload - payload_weight)
            cargo_ids = list(drone.get("cargo", []))
            post_scan_ids = self._post_scan_ids(did, tick)

            inside_visible_nfz = any(
                distance(dx, dy, float(z["x"]), float(z["y"]))
                <= float(z["radius"])
                for z in visible_nfzs
            )
            if docked is None and inside_visible_nfz:
                proposals.append(
                    _Proposal(
                        drone_id=did,
                        kind="evade",
                        point=(dx, dy),
                        score=10.0,
                        metadata={"reason": "inside_nfz"},
                    )
                )
                proposals.append(
                    _Proposal(
                        drone_id=did,
                        kind="idle",
                        score=0.0,
                        metadata={"fallback": True},
                    )
                )
                continue

            productive: list[_Proposal] = []
            battery_blocked = False
            reserve_failed_productive = False
            cargo_reserve_failed = False
            cargo_has_feasible_delivery = False

            # -------------------- loaded cargo delivery chains ----------------
            if cargo_ids:
                for oid in cargo_ids:
                    order = orders_by_id.get(oid)
                    if order is None:
                        continue
                    result = self.missions.evaluate_delivery_fast(
                        drone, [order], tick, predictor, cfg
                    )
                    if not result.feasible:
                        if result.failure_reason in (
                            "reserve_failed",
                            "battery_insufficient",
                            "no_safe_pad",
                            "reserve_failed_after_delivery",
                            "reserve_failed_final",
                        ):
                            cargo_reserve_failed = True
                            battery_blocked = True
                        continue
                    score, expected_sum, penalty = self._score_order_chain(
                        result, drone, [order], cfg, post_scan_ids
                    )
                    if expected_sum <= 0.0:
                        continue
                    ox, oy = float(order["x"]), float(order["y"])
                    in_range = distance(dx, dy, ox, oy) <= DELIVERY_RADIUS
                    proximity = 0.02 if in_range else 0.0
                    proposal = _Proposal(
                        drone_id=did,
                        kind="deliver",
                        order_ids=[oid],
                        point=(ox, oy),
                        score=score + proximity,
                        eta_ticks=int(result.total_ticks),
                        metadata={
                            "in_range": in_range,
                            "expected_value": expected_sum,
                            "battery_est": result.total_energy,
                            "nfz_hit": result.nfz_blocked,
                            "mission_chain": True,
                            "full_validated": False,
                        },
                        mission_result=result,
                        chain_type="deliver",
                        chain_point=(ox, oy),
                        chain_context={"proximity": proximity},
                    )
                    self._update_chain_metadata(proposal, result, expected_sum)
                    productive.append(proposal)
                    cargo_has_feasible_delivery = True

            # -------------------- pickup / delivery mission chains ------------
            if not cargo_ids and remaining_cap > 1e-6:
                by_hub: dict[str, list[dict[str, Any]]] = {}
                for order in available_orders:
                    hid = order.get("hub_id")
                    if hid not in hub_by_id:
                        continue
                    if float(order.get("weight", 0.0)) > remaining_cap + 1e-6:
                        continue
                    by_hub.setdefault(hid, []).append(order)
                def _hub_potential(hub_id: str) -> float:
                    hub_obj = hub_by_id[hub_id]
                    hx = float(hub_obj["x"])
                    hy = float(hub_obj["y"])
                    total = 0.0
                    for o in by_hub[hub_id]:
                        dist = distance(dx, dy, hx, hy) + distance(
                            hx, hy, float(o["x"]), float(o["y"])
                        )
                        fresh = (
                            freshness_at(o, tick)
                            if o.get("perishable")
                            else 1.0
                        )
                        total += (
                            self._priority_weight(o)
                            * float(o.get("base_reward", 0.0))
                            * fresh
                            / (1.0 + dist / 250.0)
                        )
                    return total

                ordered_hub_ids = sorted(
                    by_hub.keys(),
                    key=lambda hid: (-_hub_potential(hid), hid),
                )
                hub_limit = max(1, int(cfg.pickup_hub_candidates))
                for hub_id in ordered_hub_ids[:hub_limit]:
                    hub = hub_by_id[hub_id]
                    hx, hy = float(hub["x"]), float(hub["y"])
                    pool = list(by_hub[hub_id])
                    to_hub = self.missions._leg_estimate(
                        drone,
                        hx,
                        hy,
                        tick,
                        predictor,
                        payload_weight,
                        cfg,
                    )
                    load_start = tick + int(to_hub["eta"])
                    order_infos: list[dict[str, Any]] = []
                    for o in pool:
                        ox, oy = float(o["x"]), float(o["y"])
                        drop_nfz = any(
                            segment_intersects_circle(
                                hx, hy, ox, oy, z["x"], z["y"], z["radius"]
                            )
                            for z in predictor.active_nfzs_at(tick)
                        )
                        storms_now = predictor.storms_at(tick)
                        drop_storm = bool(
                            storms_now
                            and intersects_storm(hx, hy, ox, oy, storms_now)
                        )
                        drop_penalty = 0.0
                        if drop_nfz:
                            drop_penalty += cfg.nfz_route_penalty
                        if drop_storm:
                            drop_penalty += cfg.storm_route_penalty
                        try:
                            drop_eta = max(
                                1,
                                int(
                                    eta_ticks(
                                        {
                                            "x": hx,
                                            "y": hy,
                                            "drone_class": drone["drone_class"],
                                            "max_speed": drone.get(
                                                "max_speed",
                                                DRONE_SPECS[
                                                    drone["drone_class"]
                                                ]["max_speed"],
                                            ),
                                        },
                                        ox,
                                        oy,
                                        wind=predictor.wind_at(load_start),
                                        storms=storms_now,
                                        no_fly_zones=predictor.active_nfzs_at(
                                            tick
                                        ),
                                    )
                                ),
                            )
                        except Exception:
                            drop_eta = max(1, int(math.hypot(ox - hx, oy - hy) / 20.0))
                        expected = self._expected_order_score(
                            o,
                            load_start + 1,
                            drop_eta,
                            loaded=False,
                            load_start_tick=load_start,
                        )
                        effective = expected - drop_penalty
                        if expected <= 0.0 or effective <= 0.0:
                            continue
                        order_infos.append(
                            {
                                "order": o,
                                "drop_eta": drop_eta,
                                "expected": expected,
                                "drop_penalty": drop_penalty,
                                "drop_nfz": drop_nfz,
                                "drop_storm": drop_storm,
                                "effective": effective,
                            }
                        )
                    order_infos.sort(
                        key=lambda info: (
                            -float(info["effective"]),
                            int(info["order"].get("deadline_tick", 10**9)),
                            str(info["order"]["id"]),
                        )
                    )
                    if not order_infos:
                        continue
                    if str(drone.get("drone_class", "SCOUT")).upper() == "HEAVY":
                        # Role separation: HEAVY prioritizes heavy-cargo orders;
                        # small/fast orders stay available for scouts/runners.
                        runner_cap = float(DRONE_SPECS["RUNNER"]["max_payload"])
                        heavy_infos = [
                            info
                            for info in order_infos
                            if float(info["order"].get("weight", 0.0))
                            > runner_cap + 1e-6
                        ]
                        if heavy_infos:
                            order_infos = heavy_infos
                    batch_infos: list[dict[str, Any]] = []
                    total_w = 0.0
                    for info in order_infos:
                        w = float(info["order"].get("weight", 0.0))
                        if total_w + w <= remaining_cap + 1e-6:
                            batch_infos.append(info)
                            total_w += w
                    if not batch_infos:
                        continue
                    batch = [info["order"] for info in batch_infos]
                    result = self.missions.evaluate_pickup_fast(
                        drone, hub, batch, tick, predictor, cfg
                    )
                    while not result.feasible and len(batch) > 1:
                        batch = batch[:-1]
                        result = self.missions.evaluate_pickup_fast(
                            drone, hub, batch, tick, predictor, cfg
                        )
                    last_failure = result if not result.feasible else None
                    if not result.feasible:
                        result = None
                        for info in order_infos[: max(1, int(cfg.pickup_try_orders))]:
                            single = [info["order"]]
                            candidate = self.missions.evaluate_pickup_fast(
                                drone, hub, single, tick, predictor, cfg
                            )
                            if candidate.feasible:
                                batch = single
                                result = candidate
                                break
                            if last_failure is None or (
                                candidate.failure_reason
                                and candidate.failure_reason.startswith("reserve")
                            ):
                                last_failure = candidate
                    if result is None or not result.feasible:
                        failure = result if result is not None else last_failure
                        if failure is not None and failure.failure_reason in (
                            "reserve_failed",
                            "battery_insufficient",
                            "no_safe_pad",
                            "reserve_failed_after_delivery",
                            "reserve_failed_final",
                            "reserve_failed_after_load",
                        ):
                            reserve_failed_productive = True
                            battery_blocked = True
                        continue
                    # Prefer showing the mission-evaluated order sequence.
                    ordered_ids = [o.order_id for o in result.orders]
                    batch_by_id = {str(o["id"]): o for o in batch}
                    batch_objs = [
                        batch_by_id[oid]
                        for oid in ordered_ids
                        if oid in batch_by_id
                    ]
                    if not batch_objs:
                        batch_objs = batch
                    score, expected_sum, penalty = self._score_order_chain(
                        result, drone, batch_objs, cfg, post_scan_ids
                    )
                    if expected_sum <= 0.0:
                        continue
                    docked_bonus = (
                        0.02
                        if docked is not None and docked["id"] == hub_id
                        else 0.0
                    )
                    total_batch_weight = sum(
                        float(o.get("weight", 0.0)) for o in batch_objs
                    )
                    kind = (
                        "load"
                        if docked is not None and docked["id"] == hub_id
                        else "pickup"
                    )
                    proposal = _Proposal(
                        drone_id=did,
                        kind=kind,
                        order_ids=[str(o["id"]) for o in batch_objs],
                        hub_id=hub_id,
                        point=(hx, hy),
                        score=score + docked_bonus,
                        eta_ticks=int(result.total_ticks),
                        metadata={
                            "batch_weight": total_batch_weight,
                            "eta_to_hub": int(to_hub["eta"]),
                            "battery_est": result.total_energy,
                            "nfz_hit": result.nfz_blocked,
                            "mission_chain": True,
                            "full_validated": False,
                        },
                        mission_result=result,
                        chain_type="pickup",
                        chain_hub=hub,
                        chain_orders=batch_objs,
                        chain_point=(hx, hy),
                        chain_context={"proximity": docked_bonus},
                    )
                    self._update_chain_metadata(proposal, result, expected_sum)
                    productive.append(proposal)

            # -------------------- recon scan chains ---------------------------
            if not cargo_ids:
                for zone in state.get("recon_zones", []):
                    if zone.get("scanned", False):
                        continue
                    zx, zy = float(zone["x"]), float(zone["y"])
                    result = self.missions.evaluate_scan_fast(
                        drone, (zx, zy), tick, predictor, cfg
                    )
                    if not result.feasible:
                        if result.failure_reason in (
                            "reserve_failed",
                            "battery_insufficient",
                            "no_safe_pad",
                        ):
                            reserve_failed_productive = True
                            battery_blocked = True
                        continue
                    active = int(zone.get("active_tick", 0))
                    expire = int(zone.get("expire_tick", active + 1))
                    arrival = tick + int(result.total_ticks)
                    remaining = max(0, expire - arrival)
                    window = max(1, expire - active)
                    time_factor = clamp01(remaining / window)
                    hidden_count = float(zone.get("hidden_order_count", 0))
                    expected = (
                        hidden_count
                        * cfg.recon_order_value
                        * time_factor
                        * max(
                            0.0,
                            1.0
                            - cfg.recon_discount_per_tick
                            * int(result.total_ticks),
                        )
                    )
                    if expected <= 0.0:
                        continue
                    score = expected - self._chain_penalty(result, cfg)
                    proposal = _Proposal(
                        drone_id=did,
                        kind="scan",
                        point=(zx, zy),
                        score=score,
                        eta_ticks=int(result.total_ticks),
                        metadata={
                            "zone_id": zone["id"],
                            "hidden_order_count": hidden_count,
                            "expected_value": float(expected),
                            "battery_est": result.total_energy,
                            "nfz_hit": result.nfz_blocked,
                            "mission_chain": True,
                            "full_validated": False,
                        },
                        mission_result=result,
                        chain_type="scan",
                        chain_point=(zx, zy),
                        chain_context={"scan_expected": float(expected)},
                    )
                    self._update_chain_metadata(proposal, result, 0.0)
                    proposal.metadata["expected_value"] = float(expected)
                    productive.append(proposal)

            # -------------------- top-K full chain validation -----------------
            if productive:
                ordered_productive = sorted(
                    productive,
                    key=lambda p: (
                        -float(p.score),
                        p.kind,
                        tuple(p.order_ids),
                        p.hub_id or "",
                        str(p.metadata.get("zone_id", "")),
                    ),
                )
                top_n = max(0, int(cfg.mission_top_k))
                top_part = ordered_productive[:top_n] if top_n > 0 else []
                rest_part = ordered_productive[top_n:] if top_n > 0 else ordered_productive
                validated: list[_Proposal] = []
                full_available = planner is not None
                for proposal in top_part:
                    if not full_available or proposal.chain_type not in (
                        "deliver",
                        "pickup",
                        "scan",
                    ):
                        validated.append(proposal)
                        continue
                    full_result = self._validate_proposal_full(
                        proposal,
                        drone,
                        state,
                        predictor,
                        planner,
                        orders_by_id,
                        hub_by_id,
                    )
                    if full_result is None or not full_result.feasible:
                        if (
                            full_result is not None
                            and full_result.failure_reason
                            in (
                                "reserve_failed",
                                "reserve_failed_after_delivery",
                                "reserve_failed_final",
                                "reserve_failed_after_load",
                                "route_infeasible",
                            )
                        ):
                            if proposal.kind == "deliver":
                                cargo_reserve_failed = True
                            reserve_failed_productive = True
                            battery_blocked = True
                        continue
                    proposal.mission_result = full_result
                    if proposal.kind in ("deliver", "pickup", "load"):
                        order_objs = [
                            orders_by_id[oid]
                            for oid in proposal.order_ids
                            if oid in orders_by_id
                        ]
                        score, expected_sum, penalty = self._score_order_chain(
                            full_result, drone, order_objs, cfg, post_scan_ids
                        )
                        proximity = float(
                            proposal.chain_context.get("proximity", 0.0)
                        )
                        proposal.score = float(score + proximity)
                        self._update_chain_metadata(
                            proposal, full_result, expected_sum
                        )
                    else:
                        expected = float(
                            proposal.chain_context.get(
                                "scan_expected",
                                proposal.metadata.get("expected_value", 0.0),
                            )
                        )
                        proposal.score = float(
                            expected - self._chain_penalty(full_result, cfg)
                        )
                        self._update_chain_metadata(proposal, full_result, 0.0)
                        proposal.metadata["expected_value"] = expected
                        proposal.metadata["full_validated"] = True
                    validated.append(proposal)
                productive = validated + rest_part

            cargo_has_feasible_delivery = any(
                p.kind == "deliver" and p.score > 0.0 for p in productive
            )
            productive_feasible = any(
                p.kind in ("deliver", "pickup", "load", "scan")
                and p.score > 0.0
                for p in productive
            )
            for p in productive:
                proposals.append(p)

            # -------------------- mission-aware relay handoff ----------------
            if cfg.enable_relay and docked is not None and cargo_ids:
                cargo_orders = [
                    orders_by_id[oid]
                    for oid in cargo_ids
                    if oid in orders_by_id
                ]
                if cargo_orders:
                    total_cargo_w = sum(
                        float(o.get("weight", 0.0)) for o in cargo_orders
                    )
                    helpers = sorted(
                        (
                            other
                            for other in state.get("drones", [])
                            if other["id"] != did
                            and not other.get("crashed", False)
                            and find_dock_hub(
                                float(other["x"]),
                                float(other["y"]),
                                [docked],
                            )
                            is not None
                        ),
                        key=lambda d: str(d["id"]),
                    )
                    chosen_helper: dict[str, Any] | None = None
                    relay_reason = ""
                    hub_power_now = predictor.hub_power_at(
                        str(docked["id"]), tick
                    )
                    hub_powered_now = (
                        str(hub_power_now.get("power_status", "ONLINE"))
                        != "OUTAGE"
                    )
                    for helper in helpers:
                        helper_ratio = float(helper["battery"]) / max(
                            1e-9, float(helper.get("max_battery", 1.0))
                        )
                        helper_cap = max(
                            0.0,
                            float(helper.get("max_payload", 0.0))
                            - float(helper.get("payload_weight", 0.0)),
                        )
                        if total_cargo_w > helper_cap + 1e-6:
                            continue
                        helper_result = self.missions.evaluate_delivery_fast(
                            helper,
                            cargo_orders,
                            tick,
                            predictor,
                            cfg,
                        )
                        if not helper_result.feasible:
                            continue
                        low_battery_relay = (
                            ratio < 0.32 and helper_ratio > ratio + 0.25
                        )
                        # At a powered hub, prefer charging until the mission
                        # becomes feasible; hand off only if charging cannot
                        # help (outage or battery already near full).
                        handoff = (not cargo_has_feasible_delivery) and (
                            not hub_powered_now or ratio >= 0.95
                        )
                        if low_battery_relay or handoff:
                            chosen_helper = helper
                            relay_reason = (
                                "low_battery"
                                if low_battery_relay
                                else "mission_handoff"
                            )
                            break
                    if chosen_helper is not None:
                        proposals.append(
                            _Proposal(
                                drone_id=did,
                                kind="unload",
                                order_ids=list(cargo_ids),
                                hub_id=docked["id"],
                                point=(dx, dy),
                                score=float(cfg.relay_unload_score),
                                eta_ticks=0,
                                metadata={
                                    "relay": True,
                                    "battery_ratio": ratio,
                                    "helper_id": chosen_helper["id"],
                                    "reason": relay_reason,
                                },
                            )
                        )
                    elif (
                        cargo_reserve_failed
                        and ratio >= 0.95
                    ):
                        proposals.append(
                            _Proposal(
                                drone_id=did,
                                kind="unload",
                                order_ids=list(cargo_ids),
                                hub_id=docked["id"],
                                point=(dx, dy),
                                score=0.8,
                                eta_ticks=0,
                                metadata={
                                    "relay": True,
                                    "battery_ratio": ratio,
                                    "helper_id": None,
                                    "reason": "release_cargo",
                                },
                            )
                        )

            # -------------------- charge / alternate pad ----------------------
            needs_charge = bool(
                (
                    not productive_feasible
                    and (
                        ratio < cfg.charge_threshold
                        or battery_blocked
                        or reserve_failed_productive
                    )
                )
                or cargo_reserve_failed
                or (cargo_ids and battery_blocked and not cargo_has_feasible_delivery)
            )
            charge_proposal: _Proposal | None = None
            charge_options: list[dict[str, Any]] | None = None

            def _charge_options() -> list[dict[str, Any]]:
                nonlocal charge_options
                if charge_options is None:
                    charge_options = (
                        self.missions.evaluate_charge_options(
                            drone, tick, predictor, cfg
                        )
                        if hubs
                        else []
                    )
                return charge_options

            if needs_charge and _charge_options():
                best_opt = _charge_options()[0]
                hub_id = str(best_opt["hub_id"])
                need = max(0.0, cfg.charge_threshold - ratio)
                charge_score = need * cfg.charge_score_scale
                if ratio < cfg.critical_battery_ratio:
                    charge_score += cfg.critical_charge_bonus
                if (
                    battery_blocked
                    or cargo_reserve_failed
                    or reserve_failed_productive
                ):
                    charge_score += cfg.stranded_charge_bonus
                charge_score -= cfg.distance_penalty * float(
                    best_opt["distance"]
                )
                charge_proposal = _Proposal(
                    drone_id=did,
                    kind="charge",
                    hub_id=hub_id,
                    point=(float(best_opt["x"]), float(best_opt["y"])),
                    score=float(charge_score),
                    eta_ticks=int(best_opt["eta"]),
                    metadata={
                        "battery_ratio": ratio,
                        "critical": ratio < cfg.critical_battery_ratio,
                        "battery_blocked": battery_blocked,
                        "cargo_reserve_failed": cargo_reserve_failed,
                        "reserve_failed": reserve_failed_productive,
                        "reachable": bool(best_opt["reachable"]),
                        "power_status": str(
                            best_opt.get("power_status_at_arrival", "ONLINE")
                        ),
                        "storm_covered": bool(best_opt["storm_covered"]),
                        "distance": float(best_opt["distance"]),
                    },
                )
                proposals.append(charge_proposal)

            # -------------------- staging / reposition ------------------------
            has_reposition = False
            if hubs:
                safe_hubs = [
                    h
                    for h in hubs
                    if not any(
                        distance(
                            float(h["x"]),
                            float(h["y"]),
                            float(z["x"]),
                            float(z["y"]),
                        )
                        <= float(z["radius"])
                        for z in visible_nfzs
                    )
                ]
                hub_pool = safe_hubs if safe_hubs else hubs
                ordered_hubs = sorted(
                    hub_pool,
                    key=lambda h: (
                        0 if int(h.get("waiting_orders", 0)) > 0 else 1,
                        distance(dx, dy, float(h["x"]), float(h["y"])),
                        str(h["id"]),
                    ),
                )
                # Match CandidateGenerator's single staging target ordering.
                target_hub = ordered_hubs[0]
                target_id = str(target_hub["id"])
                if docked is not None and docked["id"] == target_id:
                    target_hub = None
                if target_hub is not None:
                    thx, thy = float(target_hub["x"]), float(target_hub["y"])
                    result = self.missions.evaluate_move_point_fast(
                        drone, (thx, thy), tick, predictor, cfg
                    )
                    if result.feasible:
                        penalty = self._chain_penalty(result, cfg)
                        score = max(cfg.reposition_score - penalty, 0.01)
                        proposals.append(
                            _Proposal(
                                drone_id=did,
                                kind="reposition",
                                hub_id=target_id,
                                point=(thx, thy),
                                score=float(score),
                                eta_ticks=int(result.total_ticks),
                                metadata={
                                    "battery_est": result.total_energy,
                                    "nfz_hit": result.nfz_blocked,
                                    "storm_exposure_frac": result.storm_exposure,
                                    "safe_pad_id": result.safe_pad_id,
                                },
                            )
                        )
                        has_reposition = True

            # Emergency support: airborne drone with no productive/charge/
            # reposition proposal still needs a safe move rather than hover.
            if (
                not productive
                and charge_proposal is None
                and not has_reposition
                and docked is None
                and _charge_options()
            ):
                best_opt = _charge_options()[0]
                proposals.append(
                    _Proposal(
                        drone_id=did,
                        kind="charge",
                        hub_id=str(best_opt["hub_id"]),
                        point=(float(best_opt["x"]), float(best_opt["y"])),
                        score=max(float(cfg.reposition_score), 0.01),
                        eta_ticks=int(best_opt["eta"]),
                        metadata={
                            "battery_ratio": ratio,
                            "critical": ratio < cfg.critical_battery_ratio,
                            "emergency_divert": True,
                            "reachable": bool(best_opt["reachable"]),
                            "power_status": str(
                                best_opt.get("power_status_at_arrival", "ONLINE")
                            ),
                            "storm_covered": bool(best_opt["storm_covered"]),
                            "distance": float(best_opt["distance"]),
                        },
                    )
                )

            proposals.append(
                _Proposal(
                    drone_id=did,
                    kind="idle",
                    score=0.0,
                    metadata={"fallback": True},
                )
            )

        for p in proposals:
            p.score = self._apply_hysteresis(p, tick)
        return proposals

    # ------------------------------------------------------------------ hysteresis
    def _matching_previous(
        self, drone_id: str, proposal_kind: str, target_key: str
    ) -> bool:
        if drone_id not in self._continuation_plan:
            return False
        task = self._continuation_plan[drone_id]
        if task.kind != proposal_kind:
            return False
        if proposal_kind in ("load", "pickup", "deliver", "unload"):
            prev_orders = set(task.order_ids)
            if target_key and any(
                oid in prev_orders for oid in target_key.split(",")
            ):
                return True
            return False
        if proposal_kind in ("charge", "reposition"):
            return task.hub_id == (target_key or task.hub_id)
        if proposal_kind == "scan":
            return task.metadata.get("zone_id") == target_key
        return True

    def _apply_hysteresis(self, proposal: _Proposal, tick: int) -> float:
        # Apply hysteresis against the previous tick's plan only; repeated
        # scheduling at the same tick is idempotent and non-compounding.
        if (
            not self._continuation_plan
            or self._continuation_tick < 0
            or tick <= self._continuation_tick
        ):
            return proposal.score
        target_key = ""
        if proposal.kind in ("load", "pickup", "deliver", "unload"):
            target_key = ",".join(proposal.order_ids)
        elif proposal.kind in ("charge", "reposition"):
            target_key = proposal.hub_id or ""
        elif proposal.kind == "scan":
            target_key = str(proposal.metadata.get("zone_id", ""))
        if not self._matching_previous(
            proposal.drone_id, proposal.kind, target_key
        ):
            return proposal.score
        bonus = float(self.config.hysteresis_bonus)
        if proposal.metadata.get("mission_chain", False):
            bonus += float(self.config.mission_continuation_bonus)
        return proposal.score * (1.0 + max(0.0, bonus))

    # ------------------------------------------------------------------ allocation
    def _conflict(
        self,
        p: _Proposal,
        claimed_orders: set[str],
        claimed_zones: set[str],
        pad_usage: dict[str, int],
        hub_caps: dict[str, int],
    ) -> bool:
        if p.kind in ("load", "pickup"):
            if any(oid in claimed_orders for oid in p.order_ids):
                return True
        if p.kind == "scan":
            zid = p.metadata.get("zone_id")
            if zid in claimed_zones:
                return True
        if p.kind == "charge" and self.config.pending_charge_pads:
            hub_id = p.hub_id
            if hub_id is None:
                return True
            if pad_usage.get(hub_id, 0) >= hub_caps.get(hub_id, 0):
                return True
        return False

    def _claim(
        self,
        p: _Proposal,
        claimed_orders: set[str],
        claimed_zones: set[str],
        pad_usage: dict[str, int],
    ) -> None:
        if p.kind in ("load", "pickup"):
            claimed_orders.update(p.order_ids)
        elif p.kind == "scan":
            zid = p.metadata.get("zone_id")
            if zid is not None:
                claimed_zones.add(zid)
        elif p.kind == "charge":
            if p.hub_id is not None:
                pad_usage[p.hub_id] = pad_usage.get(p.hub_id, 0) + 1

    def _assign(
        self,
        proposals: list[_Proposal],
        drones_in_order: Sequence[str],
        hub_caps: dict[str, int],
    ) -> dict[str, _Proposal]:
        cfg = self.config
        ordered = sorted(
            proposals,
            key=lambda p: (
                -p.score,
                p.drone_id,
                p.kind,
                tuple(p.order_ids),
                p.hub_id or "",
                str(p.metadata.get("zone_id", "")),
            ),
        )
        claimed_orders: set[str] = set()
        claimed_zones: set[str] = set()
        pad_usage: dict[str, int] = {}
        assigned: dict[str, _Proposal] = {}
        for p in ordered:
            if p.drone_id in assigned:
                continue
            if self._conflict(
                p, claimed_orders, claimed_zones, pad_usage, hub_caps
            ):
                continue
            assigned[p.drone_id] = p
            self._claim(p, claimed_orders, claimed_zones, pad_usage)
        by_drone: dict[str, list[_Proposal]] = {}
        for p in ordered:
            by_drone.setdefault(p.drone_id, []).append(p)
        for _ in range(max(0, cfg.max_local_improvement_passes)):
            changed = False
            for did in drones_in_order:
                current = assigned.get(did)
                other_orders: set[str] = set()
                other_zones: set[str] = set()
                other_pads: dict[str, int] = {}
                for other_id, op in assigned.items():
                    if other_id == did:
                        continue
                    if op.kind in ("load", "pickup"):
                        other_orders.update(op.order_ids)
                    elif op.kind == "scan":
                        zid = op.metadata.get("zone_id")
                        if zid is not None:
                            other_zones.add(zid)
                    elif op.kind == "charge" and op.hub_id is not None:
                        other_pads[op.hub_id] = other_pads.get(op.hub_id, 0) + 1
                for p in by_drone.get(did, []):
                    if current is not None and p is current:
                        continue
                    if self._conflict(
                        p, other_orders, other_zones, other_pads, hub_caps
                    ):
                        continue
                    if current is None or p.score > current.score + 1e-9:
                        assigned[did] = p
                        current = p
                        changed = True
            if not changed:
                break
        return assigned

    # ------------------------------------------------------------------ public API
    def schedule(
        self,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: MotionPlanner | None = None,
    ) -> list[TaskAssignment]:
        """Return per-drone task assignments ordered by drone draft order."""
        tick = int(state.get("tick", 0))
        if tick > self.last_tick:
            self._continuation_plan = self.plan
            self._continuation_tick = self.last_tick
        self._update_scan_tracking(state, tick)
        drone_order = [
            d["id"] for d in state.get("drones", []) if not d.get("crashed")
        ]
        hub_caps = {
            h["id"]: int(h.get("charge_pads", 0))
            for h in state.get("hubs", [])
        }
        proposals = self._build_proposals(state, predictor, planner)
        assigned = self._assign(proposals, drone_order, hub_caps)
        new_plan: dict[str, TaskAssignment] = {}
        ordered_tasks: list[TaskAssignment] = []
        for seq, did in enumerate(drone_order):
            p = assigned.get(did)
            if p is None:
                p = _Proposal(
                    drone_id=did,
                    kind="idle",
                    score=0.0,
                    point=None,
                    metadata={"fallback": True},
                )
            task = TaskAssignment(
                drone_id=did,
                kind=p.kind,
                order_ids=list(p.order_ids),
                hub_id=p.hub_id,
                point=p.point,
                priority=float(p.score),
                sequence=seq,
                metadata=dict(p.metadata, eta_ticks=p.eta_ticks),
            )
            new_plan[did] = task
            ordered_tasks.append(task)
        self.plan = new_plan
        self.last_tick = tick
        self.history.append(
            {
                "tick": tick,
                "tasks": {t.drone_id: t.kind for t in ordered_tasks},
                "scores": {
                    t.drone_id: round(t.priority, 4) for t in ordered_tasks
                },
            }
        )
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return ordered_tasks

    def task_for_drone(self, drone_id: str) -> TaskAssignment | None:
        return self.plan.get(drone_id)

    @staticmethod
    def _candidate_matches_task(candidate: Candidate, task: TaskAssignment) -> bool:
        return candidate_matches_task(candidate, task)

    def candidates_for_task(
        self,
        task: TaskAssignment,
        state: dict[str, Any],
        drone: dict[str, Any],
        predictor: WorldPredictor,
        generator: CandidateGenerator,
        reservations: ReservationState | None = None,
    ) -> list[Candidate]:
        """Return candidates compatible with a scheduled task (with fallback)."""
        candidates = generator.generate(
            state, drone, predictor, reservations=reservations
        )
        matching = [
            c for c in candidates if self._candidate_matches_task(c, task)
        ]
        return matching if matching else candidates
