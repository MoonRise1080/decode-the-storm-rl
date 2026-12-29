"""Long-horizon task scheduler and heuristic scoring for Decode the Storm.

Implements a rolling-horizon auction/greedy + local-improvement allocation of
orders, pickups, relays, recon scans, charging, hazard evasion, and staging
tasks across drones. The scheduler maintains persistent plan state across ticks
for hysteresis and replans when new orders or hazards appear.

Outputs `TaskAssignment` objects ordered by the current drone draft order; kinds
match `rl/candidates.py` candidates so a controller can select matching
candidates or feed task context to the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from skyfleet.helpers import (
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    distance,
    eta_ticks,
    in_nfz,
    in_storm,
    intersects_storm,
    segment_intersects_circle,
)

from .candidates import CandidateGenerator, ReservationState
from .forward_model import WorldPredictor, freshness_at
from .motion_planner import MotionPlanner
from .types import Candidate, TaskAssignment
from .utils import clamp01, find_dock_hub


@dataclass
class SchedulerConfig:
    """Heuristic weights for task valuation and allocation."""

    charge_threshold: float = 0.32
    critical_battery_ratio: float = 0.15
    charge_score_scale: float = 2.0
    critical_charge_bonus: float = 1.5
    stranded_charge_bonus: float = 0.6
    distance_penalty: float = 0.00002
    energy_penalty: float = 0.0004
    nfz_route_penalty: float = 0.6
    storm_route_penalty: float = 0.1
    safety_battery_margin: float = 8.0
    hysteresis_bonus: float = 0.03
    recon_order_value: float = 0.20
    recon_discount_per_tick: float = 0.004
    reposition_score: float = 0.05
    pending_charge_pads: bool = True
    enable_relay: bool = True
    max_local_improvement_passes: int = 2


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


class TaskScheduler:
    """Persistent rolling-horizon scheduler."""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self.plan: dict[str, TaskAssignment] = {}
        self.last_tick: int = -1
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.plan = {}
        self.last_tick = -1
        self.history = []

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
            fresh = max(0.35, min(1.0, 1.0 - decay * max(0, arrival - load_start_tick)))
        else:
            fresh = 1.0
        val = self._priority_weight(order) * float(order.get("base_reward", 0.0)) / 1000.0
        val *= fresh
        if arrival <= deadline:
            span = max(1, deadline - int(order.get("spawn_tick") or 0))
            slack = clamp01((deadline - arrival) / span)
            early_bonus_factor = (
                0.06 * slack
                if order.get("priority") in ("CRITICAL", "URGENT")
                else 0.0
            )
            return val * (0.70 + early_bonus_factor)
        return val * 0.225

    def _route_estimate(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        tick: int,
        predictor: WorldPredictor,
        payload_weight: float | None = None,
    ) -> dict[str, Any]:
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
            eta = max(1, int(dist / max(1.0, float(drone.get("max_speed", 20.0)))))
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

    def _matching_previous(self, drone_id: str, proposal_kind: str, target_key: str) -> bool:
        if drone_id not in self.plan:
            return False
        task = self.plan[drone_id]
        if task.kind != proposal_kind:
            return False
        if proposal_kind in ("load", "pickup", "deliver", "unload"):
            # Match if target order set overlaps or hub matches.
            prev_orders = set(task.order_ids)
            if target_key and any(oid in prev_orders for oid in target_key.split(",")):
                return True
            return False
        if proposal_kind in ("charge", "reposition"):
            return task.hub_id == (target_key or task.hub_id)
        if proposal_kind == "scan":
            return task.metadata.get("zone_id") == target_key
        return True

    def _apply_hysteresis(self, proposal: _Proposal, tick: int) -> float:
        # Apply hysteresis only when scheduling a new tick; repeated scheduling
        # of the exact same state/tick must be deterministic and non-compounding.
        if self.last_tick < 0 or tick <= self.last_tick:
            return proposal.score
        target_key = ""
        if proposal.kind in ("load", "pickup", "deliver", "unload"):
            target_key = ",".join(proposal.order_ids)
        elif proposal.kind in ("charge", "reposition"):
            target_key = proposal.hub_id or ""
        elif proposal.kind == "scan":
            target_key = str(proposal.metadata.get("zone_id", ""))
        if self._matching_previous(proposal.drone_id, proposal.kind, target_key):
            return proposal.score * (1.0 + self.config.hysteresis_bonus)
        return proposal.score

    # ------------------------------------------------------------------ proposal generation
    def _build_proposals(
        self,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: MotionPlanner | None,
    ) -> list[_Proposal]:
        cfg = self.config
        tick = int(state.get("tick", 0))
        map_size = float(state.get("map_size", 1000.0))
        hubs = state.get("hubs", [])
        hub_by_id = {h["id"]: h for h in hubs}
        orders = state.get("orders", [])
        available_orders = [
            o for o in orders if o.get("status") == "AVAILABLE"
        ]
        orders_by_id = {o["id"]: o for o in orders}
        active_nfzs = predictor.active_nfzs_at(tick)
        storms = predictor.storms_at(tick)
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

            # Escape visible NFZ zones while airborne (docked drones are safe
            # and storms are soft battery hazards handled by the motion planner).
            visible_nfzs = predictor.visible_nfzs_at(tick)
            inside_visible_nfz = any(
                distance(dx, dy, float(z["x"]), float(z["y"])) <= float(z["radius"])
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

            battery_blocked = False

            # Deliver loaded cargo orders.
            for oid in list(drone.get("cargo", [])):
                order = orders_by_id.get(oid)
                if order is None:
                    continue
                ox, oy = float(order["x"]), float(order["y"])
                route = self._route_estimate(
                    drone, ox, oy, tick, predictor, payload_weight=payload_weight
                )
                in_range = distance(dx, dy, ox, oy) <= 20.0
                eta_deliver = 0 if in_range else route["eta"]
                travel = eta_deliver
                expected = self._expected_order_score(
                    order, tick, travel, loaded=True
                )
                if expected <= 0.0:
                    continue
                if (
                    docked is not None
                    and distance(dx, dy, ox, oy) <= 20.0
                ):
                    needed_battery = 0.0
                else:
                    nearest_hub = min(
                        hubs,
                        key=lambda h: (
                            distance(ox, oy, float(h["x"]), float(h["y"])),
                            h["id"],
                        ),
                    )
                    return_drone = dict(drone)
                    return_drone["x"] = ox
                    return_drone["y"] = oy
                    return_drone["payload_weight"] = 0.0
                    return_route = self._route_estimate(
                        return_drone,
                        float(nearest_hub["x"]),
                        float(nearest_hub["y"]),
                        tick + route["eta"],
                        predictor,
                        payload_weight=0.0,
                    )
                    needed_battery = (
                        route["energy_est"]
                        + return_route["energy_est"]
                        + cfg.safety_battery_margin
                    )
                feasible_battery = battery + 1e-9 >= needed_battery
                if not feasible_battery:
                    battery_blocked = True
                    continue
                score = expected - route["penalty"]
                if in_range:
                    score += 0.02
                proposals.append(
                    _Proposal(
                        drone_id=did,
                        kind="deliver",
                        order_ids=[oid],
                        point=(ox, oy),
                        score=score,
                        eta_ticks=travel,
                        metadata={
                            "in_range": in_range,
                            "expected_value": expected,
                            "battery_est": route["energy_est"],
                            "nfz_hit": route["nfz_hit"],
                        },
                    )
                )

            # Pickup batches from hubs.
            if remaining_cap > 1e-6:
                by_hub: dict[str, list[dict[str, Any]]] = {}
                for order in available_orders:
                    hid = order.get("hub_id")
                    if hid not in hub_by_id:
                        continue
                    if float(order.get("weight", 0.0)) > remaining_cap + 1e-6:
                        continue
                    by_hub.setdefault(hid, []).append(order)
                for hub_id in sorted(by_hub.keys()):
                    hub = hub_by_id[hub_id]
                    hx, hy = float(hub["x"]), float(hub["y"])
                    pool = list(by_hub[hub_id])
                    route_to_hub = self._route_estimate(
                        drone, hx, hy, tick, predictor, payload_weight=payload_weight
                    )
                    if (
                        battery
                        < route_to_hub["energy_est"] + cfg.safety_battery_margin
                        and not (
                            docked is not None and docked["id"] == hub_id
                        )
                    ):
                        battery_blocked = True
                        continue
                    order_infos: list[dict[str, Any]] = []
                    for o in pool:
                        ox, oy = float(o["x"]), float(o["y"])
                        drop_nfz = any(
                            segment_intersects_circle(
                                hx, hy, ox, oy, z["x"], z["y"], z["radius"]
                            )
                            for z in active_nfzs
                        )
                        drop_storm = bool(
                            storms and intersects_storm(hx, hy, ox, oy, storms)
                        )
                        drop_penalty = 0.0
                        if drop_nfz:
                            drop_penalty += cfg.nfz_route_penalty
                        if drop_storm:
                            drop_penalty += cfg.storm_route_penalty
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
                                            DRONE_SPECS[drone["drone_class"]]["max_speed"],
                                        ),
                                    },
                                    ox,
                                    oy,
                                    wind=predictor.wind_at(tick),
                                    storms=storms,
                                    no_fly_zones=active_nfzs,
                                )
                            ),
                        )
                        arrival = tick + route_to_hub["eta"] + 1 + drop_eta
                        load_start = tick + route_to_hub["eta"]
                        expected = self._expected_order_score(
                            o,
                            arrival - drop_eta,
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
                            -info["effective"],
                            int(info["order"].get("deadline_tick", 10**9)),
                            info["order"]["id"],
                        )
                    )
                    batch: list[dict[str, Any]] = []
                    chosen_infos: list[dict[str, Any]] = []
                    total_w = 0.0
                    for info in order_infos:
                        o = info["order"]
                        w = float(o.get("weight", 0.0))
                        if total_w + w <= remaining_cap + 1e-6:
                            batch.append(o)
                            chosen_infos.append(info)
                            total_w += w
                    if not batch:
                        continue
                    expected_sum = sum(float(i["expected"]) for i in chosen_infos)
                    drop_penalty = sum(
                        float(i["drop_penalty"]) for i in chosen_infos
                    )
                    hub_to_drop_eta = max(
                        int(i["drop_eta"]) for i in chosen_infos
                    )
                    drop_nfz_hit = any(bool(i["drop_nfz"]) for i in chosen_infos)
                    drop_storm_hit = any(
                        bool(i["drop_storm"]) for i in chosen_infos
                    )
                    if expected_sum <= 0.0:
                        continue
                    score = expected_sum - route_to_hub["penalty"] - drop_penalty
                    if docked is not None and docked["id"] == hub_id:
                        score += 0.02
                    proposals.append(
                        _Proposal(
                            drone_id=did,
                            kind=(
                                "load"
                                if docked is not None and docked["id"] == hub_id
                                else "pickup"
                            ),
                            order_ids=[o["id"] for o in batch],
                            hub_id=hub_id,
                            point=(hx, hy),
                            score=score,
                            eta_ticks=route_to_hub["eta"] + hub_to_drop_eta,
                            metadata={
                                "expected_value": expected_sum,
                                "batch_weight": total_w,
                                "eta_to_hub": route_to_hub["eta"],
                                "battery_est": route_to_hub["energy_est"],
                                "nfz_hit": route_to_hub["nfz_hit"] or drop_nfz_hit,
                            },
                        )
                    )

            # Charging proposals when battery is low or battery blocks tasks.
            if ratio < cfg.charge_threshold or battery_blocked:
                options: list[dict[str, Any]] = []
                for hub in hubs:
                    hub_id = hub["id"]
                    hx, hy = float(hub["x"]), float(hub["y"])
                    hdist = distance(dx, dy, hx, hy)
                    try:
                        heta = int(
                            eta_ticks(
                                drone,
                                hx,
                                hy,
                                wind=predictor.wind_at(tick),
                                storms=storms,
                                no_fly_zones=active_nfzs,
                            )
                        )
                    except Exception:
                        heta = max(1, int(hdist / 20.0))
                    power_at_arrival = predictor.hub_power_at(
                        hub_id, tick + heta
                    )["power_status"]
                    hub_route = self._route_estimate(
                        drone,
                        hx,
                        hy,
                        tick,
                        predictor,
                        payload_weight=payload_weight,
                    )
                    at_this_hub = docked is not None and docked["id"] == hub_id
                    reachable = at_this_hub or (
                        battery
                        >= hub_route["energy_est"] + cfg.safety_battery_margin
                    )
                    options.append(
                        {
                            "hub": hub,
                            "eta": heta,
                            "dist": hdist,
                            "energy": hub_route["energy_est"],
                            "reachable": reachable,
                            "power_at_arrival": power_at_arrival,
                        }
                    )
                if options:
                    def _hub_charge_key(opt: dict[str, Any]) -> tuple[float, float, str]:
                        hub_obj = opt["hub"]
                        hub_in_hazard = any(
                            distance(
                                float(hub_obj["x"]),
                                float(hub_obj["y"]),
                                float(z["x"]),
                                float(z["y"]),
                            )
                            <= float(z["radius"])
                            for z in visible_nfzs
                        )
                        penalty = 0.0
                        if opt["power_at_arrival"] == "OUTAGE":
                            penalty += 150.0
                        if hub_in_hazard:
                            penalty += 200.0
                        return (
                            opt["dist"] + penalty,
                            opt["energy"],
                            opt["hub"]["id"],
                        )

                    # Stable nearest-hub choice (prevents hub flip-flopping);
                    # prefer reachable hubs when their adjusted distance ties.
                    best_opt = min(
                        options,
                        key=lambda o: (
                            0 if o["reachable"] else 1,
                            _hub_charge_key(o),
                        ),
                    )
                    # If the nearest reachable hub is stable, use it; but when
                    # no hub is reachable prefer the least-bad adjusted option.
                    best_hub = best_opt["hub"]
                    best_hub_eta = best_opt["eta"]
                    best_hub_dist = best_opt["dist"]
                    need = max(0.0, cfg.charge_threshold - ratio)
                    score = need * cfg.charge_score_scale
                    if ratio < cfg.critical_battery_ratio:
                        score += cfg.critical_charge_bonus
                    if battery_blocked:
                        score += cfg.stranded_charge_bonus
                    score -= cfg.distance_penalty * best_hub_dist
                    proposals.append(
                        _Proposal(
                            drone_id=did,
                            kind="charge",
                            hub_id=best_hub["id"],
                            point=(float(best_hub["x"]), float(best_hub["y"])),
                            score=score,
                            eta_ticks=best_hub_eta,
                            metadata={
                                "battery_ratio": ratio,
                                "critical": ratio < cfg.critical_battery_ratio,
                                "battery_blocked": battery_blocked,
                                "reachable": best_opt["reachable"],
                            },
                        )
                    )

            # Recon scan proposals.
            for zone in state.get("recon_zones", []):
                zx, zy = float(zone["x"]), float(zone["y"])
                route = self._route_estimate(drone, zx, zy, tick, predictor)
                active = int(zone.get("active_tick", 0))
                expire = int(zone.get("expire_tick", active + 1))
                remaining = max(0, expire - (tick + route["eta"]))
                window = max(1, expire - active)
                time_factor = clamp01(remaining / window)
                hidden_count = float(zone.get("hidden_order_count", 0))
                expected = (
                    hidden_count
                    * cfg.recon_order_value
                    * time_factor
                    * max(0.0, 1.0 - cfg.recon_discount_per_tick * route["eta"])
                )
                if expected <= 0.0:
                    continue
                if (
                    battery
                    < route["energy_est"] + cfg.safety_battery_margin
                    and distance(dx, dy, zx, zy) > HUB_DOCK_RADIUS
                ):
                    continue
                score = expected - route["penalty"]
                proposals.append(
                    _Proposal(
                        drone_id=did,
                        kind="scan",
                        point=(zx, zy),
                        score=score,
                        eta_ticks=route["eta"],
                        metadata={
                            "zone_id": zone["id"],
                            "hidden_order_count": hidden_count,
                            "expected_value": expected,
                            "battery_est": route["energy_est"],
                        },
                    )
                )

            # Simple relay unload when low battery with a stronger drone nearby.
            if cfg.enable_relay and docked is not None and drone.get("cargo"):
                if ratio < 0.32:
                    has_helper = any(
                        other["id"] != did
                        and not other.get("crashed")
                        and find_dock_hub(
                            float(other["x"]), float(other["y"]), [docked]
                        )
                        is not None
                        and float(other["battery"])
                        / max(1e-9, float(other.get("max_battery", 1.0)))
                        > ratio + 0.25
                        for other in state.get("drones", [])
                    )
                    if has_helper:
                        proposals.append(
                            _Proposal(
                                drone_id=did,
                                kind="unload",
                                order_ids=list(drone["cargo"]),
                                hub_id=docked["id"],
                                point=(float(docked["x"]), float(docked["y"])),
                                score=0.35,
                                eta_ticks=0,
                                metadata={"relay": True, "battery_ratio": ratio},
                            )
                        )

            # Staging/reposition to a safe reachable hub.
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
                        h["id"],
                    ),
                )
                chosen_reposition = None
                for target_hub in ordered_hubs:
                    if docked is not None and docked["id"] == target_hub["id"]:
                        chosen_reposition = None
                        break
                    hx, hy = float(target_hub["x"]), float(target_hub["y"])
                    route = self._route_estimate(drone, hx, hy, tick, predictor)
                    if battery > route["energy_est"] + cfg.safety_battery_margin:
                        chosen_reposition = (target_hub, hx, hy, route)
                        break
                if chosen_reposition is not None:
                    target_hub, hx, hy, route = chosen_reposition
                    score = max(
                        cfg.reposition_score - route["penalty"], 0.01
                    )
                    proposals.append(
                        _Proposal(
                            drone_id=did,
                            kind="reposition",
                            hub_id=target_hub["id"],
                            point=(hx, hy),
                            score=score,
                            eta_ticks=route["eta"],
                            metadata={"battery_est": route["energy_est"]},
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

        # Local improvement: try to improve each drone's task without
        # conflicting with resources used by other drones.
        by_drone: dict[str, list[_Proposal]] = {}
        for p in ordered:
            by_drone.setdefault(p.drone_id, []).append(p)
        for _ in range(max(0, cfg.max_local_improvement_passes)):
            changed = False
            for did in drones_in_order:
                current = assigned.get(did)
                # Recompute resources used by other drones.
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
        drone_order = [
            d["id"] for d in state.get("drones", []) if not d.get("crashed")
        ]
        hub_caps = {
            h["id"]: int(h.get("charge_pads", 0)) for h in state.get("hubs", [])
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
                "tasks": {
                    t.drone_id: t.kind for t in ordered_tasks
                },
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
        if candidate.kind != task.kind:
            return False
        if task.kind == "deliver":
            return bool(set(candidate.target_order_ids) & set(task.order_ids))
        if task.kind in ("load", "pickup"):
            if task.hub_id is not None and candidate.target_hub_id != task.hub_id:
                return False
            if task.order_ids and candidate.target_order_ids:
                return bool(
                    set(candidate.target_order_ids) & set(task.order_ids)
                )
            return True
        if task.kind == "charge":
            return candidate.target_hub_id == task.hub_id
        if task.kind == "scan":
            return (
                candidate.metadata.get("zone_id")
                == task.metadata.get("zone_id")
            )
        if task.kind in ("unload", "reposition"):
            return candidate.target_hub_id == task.hub_id or task.hub_id is None
        if task.kind == "evade":
            return candidate.kind == "evade"
        return candidate.kind == "idle"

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
