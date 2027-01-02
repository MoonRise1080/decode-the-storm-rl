"""Candidate macro-action generation and shared action masking.

Candidates are generated from the online `state` plus the analytic
`WorldPredictor`. Each candidate has a valid one-tick action expanded from its
macro intent (full route/detour refinement is handled by `rl/motion_planner.py`).

Masking semantics:
- `ReservationState` tracks shared order claims, recon-zone claims, and
  charging-pad requests across drones for the current tick.
- `valid_mask(candidates, reservations, state)` excludes invalid/unsafe
  candidates and conflicts. If every candidate is masked out, an `idle`
  fallback is left valid so every non-crashed drone always has an action.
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
    in_nfz,
    in_storm,
)

from .forward_model import WorldPredictor, freshness_at
from .types import Candidate
from .utils import (
    clamp,
    find_dock_hub,
    make_charge_action,
    make_deliver_action,
    make_idle_action,
    make_load_action,
    make_move_action,
    make_unload_action,
    validate_action_dict,
)

PRIORITY_RANK = {"CRITICAL": 3, "URGENT": 2, "STANDARD": 1}
PRIORITY_WEIGHT = {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}


@dataclass
class CandidateConfig:
    """Safety margins and candidate generation parameters."""

    battery_margin: float = 1.0
    dock_battery_margin: float = 0.3
    evade_distance: float = 140.0
    max_deliver_batches_per_hub: int = 1
    include_charge_candidates: bool = True
    include_reposition: bool = True


@dataclass
class ReservationState:
    """Shared per-tick reservations across sequential drone decisions."""

    claimed_orders: set[str] = field(default_factory=set)
    claimed_recon_zones: set[str] = field(default_factory=set)
    charge_requests: dict[str, int] = field(default_factory=dict)

    def clone(self) -> "ReservationState":
        return ReservationState(
            claimed_orders=set(self.claimed_orders),
            claimed_recon_zones=set(self.claimed_recon_zones),
            charge_requests=dict(self.charge_requests),
        )

    def can_claim_orders(self, order_ids: Sequence[str]) -> bool:
        return not any(oid in self.claimed_orders for oid in order_ids)

    def claim_orders(self, order_ids: Sequence[str]) -> None:
        self.claimed_orders.update(order_ids)

    def pads_remaining(self, hub_id: str, state: dict[str, Any]) -> int:
        for hub in state.get("hubs", []):
            if hub.get("id") == hub_id:
                return max(
                    0,
                    int(hub.get("charge_pads", 0))
                    - int(self.charge_requests.get(hub_id, 0)),
                )
        return 0


def _hub_map(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {h["id"]: h for h in state.get("hubs", [])}


def _move_safety(
    pred: dict[str, Any],
    config: CandidateConfig,
) -> bool:
    if pred["crashed"] or pred["nfz_hit"]:
        return False
    if pred.get("at_hub", False):
        return pred["battery"] + 1e-9 >= config.dock_battery_margin
    return pred["battery"] + 1e-9 >= config.battery_margin


def _estimate_eta(
    drone: dict[str, Any],
    target_x: float,
    target_y: float,
    predictor: WorldPredictor,
    tick: int,
) -> int:
    try:
        return int(
            eta_ticks(
                drone,
                target_x,
                target_y,
                wind=predictor.wind_at(tick),
                storms=predictor.storms_at(tick),
                no_fly_zones=predictor.active_nfzs_at(tick),
            )
        )
    except Exception:
        d = distance(drone["x"], drone["y"], target_x, target_y)
        return max(1, int(d / max(1.0, float(drone.get("max_speed", 20.0)))))


def _order_urgency_score(order: dict[str, Any], tick: int) -> float:
    pw = PRIORITY_WEIGHT.get(order.get("priority", "STANDARD"), 1.0)
    base = float(order.get("base_reward", 0.0))
    fresh = freshness_at(order, tick) if order.get("perishable") else 1.0
    deadline = int(order.get("deadline_tick", tick + 1))
    slack = max(0, deadline - tick)
    return pw * base * fresh / (1.0 + slack * 0.05)


class CandidateGenerator:
    """Generate feasible candidate macro-actions for a drone."""

    def __init__(self, config: CandidateConfig | None = None) -> None:
        self.config = config or CandidateConfig()

    def _validate_action(
        self,
        action: dict[str, Any],
        state: dict[str, Any],
    ) -> bool:
        drone_ids = {d["id"] for d in state.get("drones", [])}
        hub_ids = {h["id"] for h in state.get("hubs", [])}
        order_ids = {o["id"] for o in state.get("orders", [])}
        return validate_action_dict(
            action,
            drone_ids,
            hub_ids,
            order_ids,
            map_size=float(state.get("map_size", 1000.0)),
        ).ok

    def _add(
        self,
        candidates_out: list[Candidate],
        *,
        state: dict[str, Any],
        drone: dict[str, Any],
        kind: str,
        action: dict[str, Any],
        target_order_ids: Sequence[str] = (),
        target_hub_id: str | None = None,
        target_point: tuple[float, float] | None = None,
        valid: bool,
        estimated_value: float = 0.0,
        eta: int | None = None,
        metadata: dict[str, Any] | None = None,
        debug_label: str | None = None,
    ) -> None:
        if not self._validate_action(action, state):
            return
        label = debug_label or kind
        if debug_label is None:
            action = dict(action)
            action["debug_label"] = label[:32]
        candidate_id = (
            f"{drone['id']}:{kind}:"
            f"{','.join(target_order_ids) if target_order_ids else (target_hub_id or '')}"
        )
        candidates_out.append(
            Candidate(
                candidate_id=candidate_id,
                drone_id=drone["id"],
                kind=kind,
                action=action,
                target_order_ids=list(target_order_ids),
                target_hub_id=target_hub_id,
                target_point=target_point,
                score=0.0,
                valid=bool(valid),
                eta_ticks=eta,
                estimated_value=float(estimated_value),
                metadata=dict(metadata or {}),
                debug_label=label[:32],
            )
        )

    def generate(
        self,
        state: dict[str, Any],
        drone: dict[str, Any],
        predictor: WorldPredictor,
        reservations: ReservationState | None = None,
    ) -> list[Candidate]:
        """Generate candidate macro-actions for one drone at the current tick."""
        reservations = reservations or ReservationState()
        config = self.config
        if drone.get("crashed", False):
            return []

        tick = int(state.get("tick", 0))
        did = drone["id"]
        dx = float(drone["x"])
        dy = float(drone["y"])
        hubs = state.get("hubs", [])
        hub_by_id = _hub_map(state)
        drones_map = {d["id"]: d for d in state.get("drones", [])}
        orders = state.get("orders", [])
        orders_by_id = {o["id"]: o for o in orders}
        docked_hub = find_dock_hub(dx, dy, hubs)
        at_hub = docked_hub is not None
        map_size = float(state.get("map_size", 1000.0))
        max_payload = float(drone.get("max_payload", 0.0))
        payload_weight = float(drone.get("payload_weight", 0.0))
        remaining_capacity = max(0.0, max_payload - payload_weight)

        candidates: list[Candidate] = []

        # ---------------- idle fallback ----------------
        idle_action = make_idle_action(did, "idle")
        idle_pred = predictor.predict_idle(drone, tick)
        idle_valid = not idle_pred["crashed"] and not idle_pred["nfz_hit"]
        self._add(
            candidates,
            state=state,
            drone=drone,
            kind="idle",
            action=idle_action,
            valid=idle_valid,
            metadata={
                "at_hub": at_hub,
                "predicted_drain": idle_pred["drain"],
                "predicted_battery": idle_pred["battery"],
                "nfz_hit": idle_pred["nfz_hit"],
                "crashed": idle_pred["crashed"],
            },
            debug_label="idle",
        )

        # ---------------- deliver cargo ----------------
        for oid in list(drone.get("cargo", [])):
            order = orders_by_id.get(oid)
            if order is None:
                continue
            ox, oy = float(order["x"]), float(order["y"])
            dist = distance(dx, dy, ox, oy)
            pw = PRIORITY_WEIGHT.get(order.get("priority", "STANDARD"), 1.0)
            fresh = freshness_at(order, tick)
            value = pw * float(order.get("base_reward", 0.0)) * fresh / 1000.0
            eta = _estimate_eta(drone, ox, oy, predictor, tick)
            if dist <= DELIVERY_RADIUS:
                action = make_deliver_action(did, oid, "deliver")
                pred = predictor.predict_deliver(drone, order, tick)
                valid = (
                    bool(pred["delivered"])
                    and not pred["crashed"]
                    and not pred["nfz_hit"]
                )
                metadata = {
                    "dist": dist,
                    "at_hub": at_hub,
                    "predicted_drain": pred["drain"],
                    "predicted_battery": pred["battery"],
                    "nfz_hit": pred["nfz_hit"],
                    "crashed": pred["crashed"],
                    "freshness": pred["freshness"],
                    "in_range": True,
                }
            else:
                action = make_move_action(did, ox, oy, "to_deliver")
                pred = predictor.predict_move(drone, ox, oy, tick)
                valid = _move_safety(pred, config)
                metadata = {
                    "dist": dist,
                    "at_hub": at_hub,
                    "predicted_drain": pred["drain"],
                    "predicted_battery": pred["battery"],
                    "nfz_hit": pred["nfz_hit"],
                    "storm_hit": pred["storm_hit"],
                    "crashed": pred["crashed"],
                    "freshness": fresh,
                    "in_range": False,
                }
            self._add(
                candidates,
                state=state,
                drone=drone,
                kind="deliver",
                action=action,
                target_order_ids=[oid],
                target_point=(ox, oy),
                valid=valid,
                estimated_value=value,
                eta=eta,
                metadata=metadata,
                debug_label="deliver",
            )

        # ---------------- load / pickup from hubs ----------------
        available_by_hub: dict[str, list[dict[str, Any]]] = {}
        for order in orders:
            if order.get("status") != "AVAILABLE":
                continue
            if order["id"] in reservations.claimed_orders:
                continue
            if float(order.get("weight", 0.0)) > remaining_capacity + 1e-6:
                continue
            hid = order.get("hub_id")
            if hid in hub_by_id:
                available_by_hub.setdefault(hid, []).append(order)

        if remaining_capacity > 1e-6 and not drone.get("cargo"):
            for hub_id in sorted(available_by_hub.keys()):
                hub = hub_by_id[hub_id]
                pool = list(available_by_hub[hub_id])
                pool.sort(
                    key=lambda o: (
                        -_order_urgency_score(o, tick),
                        -PRIORITY_RANK.get(o.get("priority", "STANDARD"), 1),
                        -float(o.get("base_reward", 0.0)),
                        int(o.get("deadline_tick", 10**9)),
                        o["id"],
                    )
                )
                batch: list[dict[str, Any]] = []
                total_w = 0.0
                for order in pool:
                    w = float(order.get("weight", 0.0))
                    if total_w + w <= remaining_capacity + 1e-6:
                        batch.append(order)
                        total_w += w
                if not batch:
                    continue
                batch_ids = [o["id"] for o in batch]
                batch_value = sum(
                    PRIORITY_WEIGHT.get(o.get("priority", "STANDARD"), 1.0)
                    * float(o.get("base_reward", 0.0))
                    * (freshness_at(o, tick) if o.get("perishable") else 1.0)
                    / 1000.0
                    for o in batch
                )
                hx, hy = float(hub["x"]), float(hub["y"])
                if at_hub and docked_hub is not None and docked_hub["id"] == hub_id:
                    action = make_load_action(did, hub_id, batch_ids, "load")
                    pred = predictor.predict_idle(drone, tick)
                    valid = True
                    kind = "load"
                    metadata = {
                        "dist": distance(dx, dy, hx, hy),
                        "at_hub": True,
                        "batch_size": len(batch_ids),
                        "batch_weight": total_w,
                        "predicted_drain": 0.0,
                        "predicted_battery": float(drone["battery"]),
                        "nfz_hit": False,
                        "crashed": False,
                    }
                else:
                    action = make_move_action(did, hx, hy, "pickup")
                    pred = predictor.predict_move(drone, hx, hy, tick)
                    valid = _move_safety(pred, config)
                    kind = "pickup"
                    metadata = {
                        "dist": distance(dx, dy, hx, hy),
                        "at_hub": False,
                        "batch_size": len(batch_ids),
                        "batch_weight": total_w,
                        "predicted_drain": pred["drain"],
                        "predicted_battery": pred["battery"],
                        "nfz_hit": pred["nfz_hit"],
                        "storm_hit": pred["storm_hit"],
                        "crashed": pred["crashed"],
                    }
                self._add(
                    candidates,
                    state=state,
                    drone=drone,
                    kind=kind,
                    action=action,
                    target_order_ids=batch_ids,
                    target_hub_id=hub_id,
                    target_point=(hx, hy),
                    valid=valid,
                    estimated_value=batch_value,
                    eta=_estimate_eta(drone, hx, hy, predictor, tick),
                    metadata=metadata,
                    debug_label=kind,
                )

        # ---------------- relay unload ----------------
        if at_hub and docked_hub is not None and drone.get("cargo"):
            cargo_ids = list(drone["cargo"])
            action = make_unload_action(did, docked_hub["id"], cargo_ids, "unload")
            self._add(
                candidates,
                state=state,
                drone=drone,
                kind="unload",
                action=action,
                target_order_ids=cargo_ids,
                target_hub_id=docked_hub["id"],
                target_point=(float(docked_hub["x"]), float(docked_hub["y"])),
                valid=True,
                estimated_value=0.0,
                metadata={
                    "at_hub": True,
                    "cargo_count": len(cargo_ids),
                },
                debug_label="unload",
            )

        # ---------------- charge ----------------
        if config.include_charge_candidates:
            for hub in hubs:
                hub_id = hub["id"]
                hx, hy = float(hub["x"]), float(hub["y"])
                power = hub.get("power_status", "ONLINE")
                if at_hub and docked_hub is not None and docked_hub["id"] == hub_id:
                    action = make_charge_action(did, hub_id, "charge")
                    valid = power != "OUTAGE"
                    metadata = {
                        "dist": distance(dx, dy, hx, hy),
                        "at_hub": True,
                        "power_status": power,
                        "battery_ratio": float(drone["battery"])
                        / max(1e-9, float(drone.get("max_battery", 1.0))),
                        "predicted_drain": 0.0,
                        "predicted_battery": float(drone["battery"]),
                        "nfz_hit": False,
                        "crashed": False,
                    }
                else:
                    # Moving to an outage hub can still be safe (dock and wait
                    # for restoration); only immediate CHARGE requires power.
                    action = make_move_action(did, hx, hy, "charge")
                    pred = predictor.predict_move(drone, hx, hy, tick)
                    valid = _move_safety(pred, config)
                    metadata = {
                        "dist": distance(dx, dy, hx, hy),
                        "at_hub": False,
                        "power_status": power,
                        "battery_ratio": float(drone["battery"])
                        / max(1e-9, float(drone.get("max_battery", 1.0))),
                        "predicted_drain": pred["drain"],
                        "predicted_battery": pred["battery"],
                        "nfz_hit": pred["nfz_hit"],
                        "storm_hit": pred["storm_hit"],
                        "crashed": pred["crashed"],
                    }
                self._add(
                    candidates,
                    state=state,
                    drone=drone,
                    kind="charge",
                    action=action,
                    target_hub_id=hub_id,
                    target_point=(hx, hy),
                    valid=valid,
                    eta=_estimate_eta(drone, hx, hy, predictor, tick),
                    metadata=metadata,
                    debug_label="charge",
                )

        # ---------------- recon scan ----------------
        for zone in state.get("recon_zones", []):
            zid = zone["id"]
            if zid in reservations.claimed_recon_zones:
                continue
            zx, zy = float(zone["x"]), float(zone["y"])
            action = make_move_action(did, zx, zy, "scan")
            pred = predictor.predict_move(drone, zx, zy, tick)
            valid = _move_safety(pred, config)
            sensor_r = float(
                drone.get(
                    "sensor_radius",
                    DRONE_SPECS[drone["drone_class"]]["sensor_radius"],
                )
            )
            self._add(
                candidates,
                state=state,
                drone=drone,
                kind="scan",
                action=action,
                target_point=(zx, zy),
                valid=valid,
                eta=_estimate_eta(drone, zx, zy, predictor, tick),
                metadata={
                    "zone_id": zid,
                    "dist": distance(dx, dy, zx, zy),
                    "sensor_radius": sensor_r,
                    "hidden_order_count": zone.get("hidden_order_count", 0),
                    "expire_tick": zone.get("expire_tick"),
                    "predicted_drain": pred["drain"],
                    "predicted_battery": pred["battery"],
                    "nfz_hit": pred["nfz_hit"],
                    "storm_hit": pred["storm_hit"],
                    "crashed": pred["crashed"],
                },
                debug_label="scan",
            )

        # ---------------- evade visible NFZ zones (airborne only) ----------------
        visible_nfzs_now = predictor.visible_nfzs_at(tick)
        containing_zones = [
            z
            for z in visible_nfzs_now
            if (not at_hub)
            and distance(dx, dy, float(z["x"]), float(z["y"])) <= float(z["radius"])
        ]
        if containing_zones:
            # Escape the nearest containing zone center.
            zone = min(
                containing_zones,
                key=lambda z: (
                    distance(dx, dy, float(z["x"]), float(z["y"])),
                    z["id"],
                ),
            )
            cx, cy = float(zone["x"]), float(zone["y"])
            hkind = str(zone.get("status", "ACTIVE")).lower()
            ang = math.atan2(dy - cy, dx - cx)
            directions = [
                ang,
                ang + math.pi / 4,
                ang - math.pi / 4,
                ang + math.pi / 2,
                ang - math.pi / 2,
                ang + 3 * math.pi / 4,
                ang - 3 * math.pi / 4,
                ang + math.pi,
            ]
            best_move: dict[str, Any] | None = None
            for a in directions:
                tx = clamp(dx + math.cos(a) * config.evade_distance, 0.0, map_size)
                ty = clamp(dy + math.sin(a) * config.evade_distance, 0.0, map_size)
                pred = predictor.predict_move(drone, tx, ty, tick)
                if pred["crashed"]:
                    continue
                if pred["battery"] + 1e-9 < (
                    config.dock_battery_margin
                    if pred.get("at_hub", False)
                    else config.battery_margin
                ):
                    continue
                if (
                    distance(pred["x"], pred["y"], cx, cy)
                    <= distance(dx, dy, cx, cy) + 0.1
                ):
                    continue
                best_move = {"tx": tx, "ty": ty, "pred": pred}
                break
            if best_move is not None:
                action = make_move_action(
                    did, best_move["tx"], best_move["ty"], "evade"
                )
                pred = best_move["pred"]
                self._add(
                    candidates,
                    state=state,
                    drone=drone,
                    kind="evade",
                    action=action,
                    target_point=(best_move["tx"], best_move["ty"]),
                    valid=True,
                    metadata={
                        "hazard_kind": hkind,
                        "hazard_x": cx,
                        "hazard_y": cy,
                        "predicted_drain": pred["drain"],
                        "predicted_battery": pred["battery"],
                        "nfz_hit": pred["nfz_hit"],
                        "storm_hit": pred["storm_hit"],
                        "crashed": pred["crashed"],
                    },
                    debug_label="evade",
                )

        # ---------------- reposition / staging ----------------
        if config.include_reposition and hubs:
            # Stage toward nearest hub with waiting orders (or nearest hub).
            target_hub = min(
                hubs,
                key=lambda h: (
                    0 if int(h.get("waiting_orders", 0)) > 0 else 1,
                    distance(dx, dy, float(h["x"]), float(h["y"])),
                    h["id"],
                ),
            )
            hx, hy = float(target_hub["x"]), float(target_hub["y"])
            if not (at_hub and docked_hub and docked_hub["id"] == target_hub["id"]):
                action = make_move_action(did, hx, hy, "reposition")
                pred = predictor.predict_move(drone, hx, hy, tick)
                self._add(
                    candidates,
                    state=state,
                    drone=drone,
                    kind="reposition",
                    action=action,
                    target_hub_id=target_hub["id"],
                    target_point=(hx, hy),
                    valid=_move_safety(pred, config),
                    eta=_estimate_eta(drone, hx, hy, predictor, tick),
                    metadata={
                        "dist": distance(dx, dy, hx, hy),
                        "predicted_drain": pred["drain"],
                        "predicted_battery": pred["battery"],
                        "nfz_hit": pred["nfz_hit"],
                        "storm_hit": pred["storm_hit"],
                        "crashed": pred["crashed"],
                    },
                    debug_label="reposition",
                )

        return candidates


def candidate_conflicts(
    candidate: Candidate,
    reservations: ReservationState,
    state: dict[str, Any],
) -> bool:
    """Return True if candidate conflicts with current shared reservations."""
    if not candidate.valid:
        return True
    if candidate.kind in ("load", "pickup") and candidate.target_order_ids:
        if any(
            oid in reservations.claimed_orders
            for oid in candidate.target_order_ids
        ):
            return True
    if candidate.kind == "scan":
        zid = candidate.metadata.get("zone_id")
        if zid is not None and zid in reservations.claimed_recon_zones:
            return True
    if candidate.kind == "charge":
        hub_id = candidate.target_hub_id
        if hub_id is None:
            return True
        hub = _hub_map(state).get(hub_id)
        if hub is None:
            return True
        if candidate.metadata.get("at_hub", False):
            if hub.get("power_status", "ONLINE") == "OUTAGE":
                return True
            if reservations.pads_remaining(hub_id, state) <= 0:
                return True
    return False


def valid_mask(
    candidates: Sequence[Candidate],
    reservations: ReservationState,
    state: dict[str, Any],
    *,
    fallback: bool = True,
) -> list[bool]:
    """Boolean mask over candidates: True means selectable/valid."""
    mask = [
        not candidate_conflicts(c, reservations, state) for c in candidates
    ]
    if fallback and mask and not any(mask):
        for idx, c in enumerate(candidates):
            if c.kind == "idle":
                mask[idx] = True
                break
    return mask


def commit_candidate(
    candidate: Candidate,
    reservations: ReservationState,
    state: dict[str, Any],
) -> None:
    """Apply a selected candidate's claims to shared reservations."""
    if candidate.kind in ("load", "pickup"):
        reservations.claim_orders(candidate.target_order_ids)
    elif candidate.kind == "scan":
        zid = candidate.metadata.get("zone_id")
        if zid is not None:
            reservations.claimed_recon_zones.add(zid)
    elif candidate.kind == "charge" and candidate.metadata.get("at_hub", False):
        hub_id = candidate.target_hub_id
        if hub_id is not None:
            reservations.charge_requests[hub_id] = (
                reservations.charge_requests.get(hub_id, 0) + 1
            )
