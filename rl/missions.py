"""Mission-chain evaluation for scheduler v2 (WP-21).

Evaluates conservative mission chains of the form
``current -> pickup hub -> deliver order(s) -> safe pad`` using the analytic
`WorldPredictor` and the WP-20 `MotionPlanner` route simulator.

Two-tier design:
- Fast tier (`evaluate_*_fast`) uses conservative per-leg direct-route estimates
  (predicted wind/storm drift/surge, NFZ detour energy) and the aligned
  controller reserve guard: `energy * 1.25 + margin`, with
  `margin = min(20, max(6, 0.20 * max_battery))`, to a safe non-NFZ pad.
  Powered / storm-free pads are preferred; storm-covered / outage pads remain
  valid dock fallbacks.
- Full tier (`evaluate_*_full` / `validate_*_full`) replays the route with
  `MotionPlanner.evaluate_route` using the same reserve guard and per-tick
  simulated wind/storm/surge/NFZ physics. It is called for the top-K chains per
  drone and cached per tick/state signature.

Runtime dependencies: Python stdlib + `skyfleet.helpers` (+ local runtime
modules `forward_model` and `motion_planner`). Never reads scenario JSON files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from skyfleet.helpers import (
    DELIVERY_RADIUS,
    HUB_DOCK_RADIUS,
    distance,
    in_storm,
)

from .forward_model import WorldPredictor, freshness_at


_PRIORITY_WEIGHTS = {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}
# `estimate_direct_route` already applies a small 1.05 internal safety factor.
# Mission guard math divides it out so the explicit 1.25 controller guard
# factor is applied to route energy once (aligning with controller guard).
_ROUTE_ESTIMATE_INTERNAL_FACTOR = 1.05


def _priority_weight(order: dict[str, Any]) -> float:
    return _PRIORITY_WEIGHTS.get(str(order.get("priority", "STANDARD")), 1.0)


def _max_battery(drone: dict[str, Any]) -> float:
    return max(1e-9, float(drone.get("max_battery", 1.0)))


def _drone_class(drone: dict[str, Any]) -> str:
    return str(drone.get("drone_class", "SCOUT")).upper()


def _point_in_visible_nfz(
    x: float, y: float, predictor: WorldPredictor, tick: int
) -> bool:
    try:
        zones = predictor.visible_nfzs_at(tick)
    except Exception:
        zones = []
    return any(
        distance(x, y, float(z.get("x", 0.0)), float(z.get("y", 0.0)))
        <= max(0.0, float(z.get("radius", 0.0)))
        for z in zones
    )


def order_expected_value(
    order: dict[str, Any],
    delivery_tick: int,
    freshness: float,
) -> float:
    """Normalized expected official-score value for one order delivery."""
    deadline = int(order.get("deadline_tick", delivery_tick + 100))
    expire = int(order.get("expire_tick", deadline + 30))
    if delivery_tick > expire:
        return 0.0
    fresh = max(0.0, min(1.0, float(freshness)))
    val = _priority_weight(order) * float(order.get("base_reward", 0.0)) / 1000.0
    val *= fresh
    if delivery_tick <= deadline:
        span = max(1, deadline - int(order.get("spawn_tick") or 0))
        slack = max(0.0, min(1.0, (deadline - delivery_tick) / span))
        early_factor = (
            0.06 * slack
            if order.get("priority") in ("CRITICAL", "URGENT")
            else 0.0
        )
        return val * (0.70 + early_factor)
    return val * 0.225


def delivery_sequence(
    orders: Sequence[dict[str, Any]],
    start_x: float,
    start_y: float,
) -> list[dict[str, Any]]:
    """Deterministic delivery order for a cargo batch."""
    return sorted(
        list(orders),
        key=lambda o: (
            int(o.get("deadline_tick", 10**9)),
            -_priority_weight(o),
            distance(
                start_x,
                start_y,
                float(o.get("x", 0.0)),
                float(o.get("y", 0.0)),
            ),
            str(o.get("id", "")),
        ),
    )


@dataclass
class MissionOrderOutcome:
    order_id: str
    delivery_tick: int | None = None
    load_tick: int | None = None
    freshness: float = 1.0
    ontime: bool = False
    expired: bool = False
    expected_value: float = 0.0


@dataclass
class MissionResult:
    feasible: bool = False
    orders: list[MissionOrderOutcome] = field(default_factory=list)
    start_tick: int = 0
    end_tick: int = 0
    total_ticks: int = 0
    total_distance: float = 0.0
    total_energy: float = 0.0
    storm_exposure: float = 0.0
    nfz_blocked: bool = False
    safe_pad_id: str | None = None
    reserve_margin: float | None = None
    final_battery: float | None = None
    failure_reason: str | None = None
    validated_full: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class MissionEvaluator:
    """Two-tier mission-chain evaluator with per-tick caches."""

    def __init__(self) -> None:
        self._leg_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._pad_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._full_cache: dict[tuple[Any, ...], MissionResult] = {}
        self._cache_tick: int | None = None

    def reset(self) -> None:
        self._leg_cache.clear()
        self._pad_cache.clear()
        self._full_cache.clear()
        self._cache_tick = None

    def begin_tick(self, tick: int) -> None:
        if self._cache_tick != int(tick):
            self._leg_cache.clear()
            self._pad_cache.clear()
            self._cache_tick = int(tick)
        if len(self._full_cache) > 512:
            self._full_cache.clear()

    # ------------------------------------------------------------------ config helpers
    @staticmethod
    def reserve_margin(drone: dict[str, Any], cfg: Any) -> float:
        max_batt = _max_battery(drone)
        margin_min = float(getattr(cfg, "mission_margin_min", 6.0))
        margin_max = float(getattr(cfg, "mission_margin_max", 20.0))
        frac = float(getattr(cfg, "mission_margin_battery_frac", 0.20))
        return min(margin_max, max(margin_min, frac * max_batt))

    @staticmethod
    def safety_factor(cfg: Any) -> float:
        return max(1.0, float(getattr(cfg, "mission_safety_factor", 1.25)))

    # ------------------------------------------------------------------ fast route estimates
    def _leg_estimate(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        tick: int,
        predictor: WorldPredictor,
        payload_weight: float,
        cfg: Any,
    ) -> dict[str, Any]:
        sample_count = int(getattr(cfg, "mission_reserve_sample_count", 5))
        sample_count = max(3, sample_count)
        key = (
            _drone_class(drone),
            round(float(drone.get("max_speed", 0.0)), 3),
            round(float(drone.get("base_drain", 0.0)), 3),
            round(float(drone.get("x", 0.0)), 2),
            round(float(drone.get("y", 0.0)), 2),
            round(float(target_x), 2),
            round(float(target_y), 2),
            int(tick),
            round(float(payload_weight), 3),
            sample_count,
        )
        cached = self._leg_cache.get(key)
        if cached is not None:
            return cached
        est = predictor.estimate_direct_route(
            drone,
            float(target_x),
            float(target_y),
            tick=int(tick),
            payload_weight=float(payload_weight),
            sample_count=sample_count,
        )
        out = {
            "distance": float(est.get("distance", 0.0)),
            "eta": max(0, int(est.get("eta", 0))),
            "energy": max(0.0, float(est.get("energy", 0.0))),
            "storm_exposure_frac": max(
                0.0, min(1.0, float(est.get("storm_exposure_frac", 0.0)))
            ),
            "nfz_blocked": bool(est.get("nfz_blocked", False)),
        }
        self._leg_cache[key] = out
        return out

    # ------------------------------------------------------------------ safe pads
    def safe_pad_report(
        self,
        drone: dict[str, Any],
        tick: int,
        predictor: WorldPredictor,
        payload_weight: float | None = None,
        cfg: Any = None,
    ) -> dict[str, Any]:
        """Evaluate safe pads with the aligned conservative reserve guard."""
        t = int(tick)
        max_ticks = max(1, int(predictor.max_ticks))
        t = max(0, min(t, max_ticks - 1))
        payload = (
            float(drone.get("payload_weight", 0.0))
            if payload_weight is None
            else float(payload_weight)
        )
        key = (
            t,
            _drone_class(drone),
            round(float(drone.get("max_speed", 0.0)), 3),
            round(float(drone.get("base_drain", 0.0)), 3),
            round(float(drone.get("x", 0.0)), 2),
            round(float(drone.get("y", 0.0)), 2),
            round(float(drone.get("battery", 0.0)), 3),
            round(payload, 3),
        )
        cached = self._pad_cache.get(key)
        if cached is not None:
            return cached
        factor = self.safety_factor(cfg)
        margin = self.reserve_margin(drone, cfg)
        battery = float(drone.get("battery", 0.0))
        x = float(drone.get("x", 0.0))
        y = float(drone.get("y", 0.0))
        options: list[dict[str, Any]] = []
        for hub in predictor.hubs:
            hub_id = str(hub.get("id", ""))
            hx = float(hub["x"])
            hy = float(hub["y"])
            dist = distance(x, y, hx, hy)
            if dist <= HUB_DOCK_RADIUS:
                estimate = {
                    "distance": 0.0,
                    "eta": 0,
                    "energy": 0.0,
                    "storm_exposure_frac": 0.0,
                    "nfz_blocked": False,
                }
            else:
                estimate = self._leg_estimate(
                    drone, hx, hy, t, predictor, payload, cfg
                )
            eta = int(estimate["eta"])
            arrival_tick = min(max_ticks - 1, t + eta)
            hub_nfz = _point_in_visible_nfz(
                hx, hy, predictor, t
            ) or _point_in_visible_nfz(hx, hy, predictor, arrival_tick)
            energy = float(estimate["energy"])
            guard_energy = energy / _ROUTE_ESTIMATE_INTERNAL_FACTOR
            required_energy = guard_energy * factor
            required_total = required_energy + margin
            reachable = bool(
                not hub_nfz
                and t + eta <= max_ticks
                and battery + 1e-9 >= required_total
            )
            power = predictor.hub_power_at(hub_id, arrival_tick)
            power_status = str(power.get("power_status", "ONLINE"))
            powered = power_status != "OUTAGE"
            storm_covered = in_storm(
                hx, hy, predictor.storms_at(arrival_tick)
            )
            options.append(
                {
                    "hub_id": hub_id,
                    "x": hx,
                    "y": hy,
                    "distance": dist,
                    "eta": eta,
                    "energy": energy,
                    "guard_energy": guard_energy,
                    "required_energy": required_energy,
                    "required_total": required_total,
                    "reachable": reachable,
                    "powered": powered,
                    "power_status_at_arrival": power_status,
                    "storm_covered": bool(storm_covered),
                    "storm_exposure_frac": float(
                        estimate["storm_exposure_frac"]
                    ),
                    "nfz_blocked": bool(estimate["nfz_blocked"]),
                    "hub_nfz": bool(hub_nfz),
                    "reserve_margin": float(battery - required_total),
                    "margin": margin,
                    "safety_factor": factor,
                }
            )
        safe_options = [opt for opt in options if not opt["hub_nfz"]]
        reachable = [opt for opt in safe_options if opt["reachable"]]
        if reachable:
            reachable.sort(
                key=lambda opt: (
                    0
                    if (opt["powered"] and not opt["storm_covered"])
                    else 1,
                    0 if not opt["storm_covered"] else 1,
                    0 if opt["powered"] else 1,
                    0 if not opt["nfz_blocked"] else 1,
                    round(float(opt["required_total"]), 6),
                    int(opt["eta"]),
                    str(opt["hub_id"]),
                )
            )
        all_sorted = sorted(
            options,
            key=lambda opt: (
                0 if not opt["hub_nfz"] else 1,
                0 if opt["reachable"] else 1,
                0 if not opt["storm_covered"] else 1,
                0 if opt["powered"] else 1,
                round(float(opt["required_total"]), 6),
                int(opt["eta"]),
                str(opt["hub_id"]),
            ),
        )
        min_option = None
        if safe_options:
            min_option = min(
                safe_options,
                key=lambda opt: (
                    round(float(opt["required_total"]), 6),
                    int(opt["eta"]),
                    str(opt["hub_id"]),
                ),
            )
        report = {
            "tick": t,
            "options": options,
            "safe_options": safe_options,
            "reachable": reachable,
            "best": reachable[0] if reachable else None,
            "any_best": all_sorted[0] if all_sorted else None,
            "min_option": min_option,
            "min_required_total": (
                float(min_option["required_total"])
                if min_option is not None
                else None
            ),
            "min_energy": (
                float(min_option["guard_energy"])
                if min_option is not None
                else None
            ),
            "reserve_feasible": bool(reachable),
            "margin": margin,
            "safety_factor": factor,
        }
        self._pad_cache[key] = report
        return report

    def _check_leg_guard(
        self,
        drone: dict[str, Any],
        *,
        target_x: float,
        target_y: float,
        tick: int,
        arrival_tick: int,
        leg_energy: float,
        payload_after_leg: float,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        margin = self.reserve_margin(drone, cfg)
        factor = self.safety_factor(cfg)
        battery_before = float(drone.get("battery", 0.0))
        if battery_before + 1e-9 < float(leg_energy):
            return False, None, "battery_insufficient"
        leg_guard_energy = float(leg_energy) / _ROUTE_ESTIMATE_INTERNAL_FACTOR
        sim = dict(drone)
        sim["x"] = float(target_x)
        sim["y"] = float(target_y)
        sim["battery"] = max(0.0, battery_before - float(leg_energy))
        sim["payload_weight"] = float(payload_after_leg)
        report = self.safe_pad_report(
            sim,
            min(int(arrival_tick), max(1, int(predictor.max_ticks)) - 1),
            predictor,
            payload_weight=payload_after_leg,
            cfg=cfg,
        )
        min_energy = report.get("min_energy")
        if min_energy is None:
            return False, None, "no_safe_pad"
        if float(min_energy) <= 1e-9:
            # Landing directly on a safe pad: also apply the reserve safety
            # factor to the incoming leg energy (matches controller guard).
            required_before = leg_guard_energy * factor + margin
        else:
            # Endpoint reserve: post-leg battery must cover return energy
            # with the aligned safety factor plus margin.
            required_before = (
                leg_guard_energy + float(min_energy) * factor + margin
            )
        tolerance = max(0.0, float(getattr(cfg, "mission_reserve_tolerance", 0.0)))
        if battery_before + tolerance + 1e-9 < required_before:
            return False, report, "reserve_failed"
        best = report.get("best")
        if best is None and report.get("min_option") is not None:
            # Allow a tiny approximation tolerance in the fast tier; top-K
            # candidates are still validated by full route simulation.
            min_opt = report["min_option"]
            if (
                float(sim["battery"]) + tolerance + 1e-9
                >= float(min_opt["required_total"])
            ):
                best = min_opt
        return bool(best is not None), report, None

    # ------------------------------------------------------------------ order helpers
    @staticmethod
    def _order_copy(order: dict[str, Any], load_tick: int | None) -> dict[str, Any]:
        copy = dict(order)
        if copy.get("first_loaded_tick") is None and load_tick is not None:
            copy["first_loaded_tick"] = int(load_tick)
        return copy

    @staticmethod
    def _order_freshness(order: dict[str, Any], delivery_tick: int) -> float:
        if not order.get("perishable", False):
            return 1.0
        return float(freshness_at(order, delivery_tick))

    # ------------------------------------------------------------------ fast chains
    def evaluate_delivery_fast(
        self,
        drone: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        ordered = delivery_sequence(
            orders,
            float(drone.get("x", 0.0)),
            float(drone.get("y", 0.0)),
        )
        copies = [
            self._order_copy(order, start_tick) for order in ordered
        ]
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        return self._walk_delivery_fast(
            sim, copies, start_tick, predictor, cfg
        )

    def evaluate_pickup_fast(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        hx = float(hub["x"])
        hy = float(hub["y"])
        t = start_tick
        total_distance = 0.0
        total_energy = 0.0
        storm_weighted = 0.0
        leg_ticks = 0
        nfz_blocked = False
        margin = self.reserve_margin(sim, cfg)

        if _point_in_visible_nfz(hx, hy, predictor, t):
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                failure_reason="hub_in_nfz",
            )
        if distance(sim["x"], sim["y"], hx, hy) > HUB_DOCK_RADIUS:
            leg = self._leg_estimate(
                sim, hx, hy, t, predictor, sim["payload_weight"], cfg
            )
            eta = int(leg["eta"])
            arrival = t + eta
            if arrival > int(predictor.max_ticks):
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t,
                    failure_reason="horizon",
                )
            if _point_in_visible_nfz(
                hx, hy, predictor, min(arrival, int(predictor.max_ticks) - 1)
            ):
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t,
                    failure_reason="hub_in_nfz",
                )
            # Landing directly at the (validated safe) target hub only needs
            # the incoming leg energy covered with safety factor + margin.
            margin_hub = self.reserve_margin(sim, cfg)
            factor_hub = self.safety_factor(cfg)
            leg_guard = float(leg["energy"]) / _ROUTE_ESTIMATE_INTERNAL_FACTOR
            tolerance_hub = max(
                0.0, float(getattr(cfg, "mission_reserve_tolerance", 0.0))
            )
            if (
                sim["battery"] + tolerance_hub + 1e-9
                < leg_guard * factor_hub + margin_hub
            ):
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t,
                    failure_reason="reserve_failed",
                )
            sim["battery"] = max(0.0, sim["battery"] - float(leg["energy"]))
            sim["x"] = hx
            sim["y"] = hy
            t = arrival
            total_distance += float(leg["distance"])
            total_energy += float(leg["energy"])
            storm_weighted += float(leg["storm_exposure_frac"]) * max(1, eta)
            leg_ticks += max(1, eta)
            nfz_blocked = nfz_blocked or bool(leg["nfz_blocked"])
            if margin > 0 and sim["battery"] + 1e-9 < margin:
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    failure_reason="reserve_failed",
                )
        load_tick = t
        batch_weight = sum(float(o.get("weight", 0.0)) for o in orders)
        payload_after_load = float(sim["payload_weight"]) + batch_weight
        max_payload = float(sim.get("max_payload", 0.0))
        if payload_after_load > max_payload + 1e-6:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                total_distance=total_distance,
                total_energy=total_energy,
                failure_reason="payload_limit",
            )
        t += 1  # LOAD tick
        sim["payload_weight"] = payload_after_load
        copies = [
            self._order_copy(order, load_tick)
            for order in delivery_sequence(orders, hx, hy)
        ]
        # Reserve check after loading at the validated safe hub itself.
        if sim["battery"] + 1e-9 < margin:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                total_distance=total_distance,
                total_energy=total_energy,
                failure_reason="reserve_failed",
            )
        result = self._walk_delivery_fast(
            sim,
            copies,
            t,
            predictor,
            cfg,
            start_tick=start_tick,
            total_distance=total_distance,
            total_energy=total_energy,
            storm_weighted=storm_weighted,
            leg_ticks=leg_ticks,
            nfz_blocked=nfz_blocked,
        )
        result.metadata["load_tick"] = load_tick
        result.metadata["hub_id"] = str(hub.get("id", ""))
        return result

    def _walk_delivery_fast(
        self,
        sim: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
        *,
        start_tick: int | None = None,
        total_distance: float = 0.0,
        total_energy: float = 0.0,
        storm_weighted: float = 0.0,
        leg_ticks: int = 0,
        nfz_blocked: bool = False,
    ) -> MissionResult:
        t = int(tick)
        init_tick = int(tick) if start_tick is None else int(start_tick)
        outcomes: list[MissionOrderOutcome] = []
        min_margin: float | None = None
        max_ticks = max(1, int(predictor.max_ticks))
        last_best: dict[str, Any] | None = None
        for order in orders:
            ox = float(order.get("x", 0.0))
            oy = float(order.get("y", 0.0))
            leg = self._leg_estimate(
                sim, ox, oy, t, predictor, sim["payload_weight"], cfg
            )
            eta = int(leg["eta"])
            arrival = t + eta
            delivery_tick = arrival
            if delivery_tick > max_ticks:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="horizon",
                )
            ok, pad_info, reason = self._check_leg_guard(
                sim,
                target_x=ox,
                target_y=oy,
                tick=t,
                arrival_tick=arrival,
                leg_energy=float(leg["energy"]),
                payload_after_leg=max(
                    0.0,
                    float(sim["payload_weight"])
                    - float(order.get("weight", 0.0)),
                ),
                predictor=predictor,
                cfg=cfg,
            )
            if not ok:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason=reason or "reserve_failed",
                    safe_pad_id=(
                        pad_info.get("best", {}).get("hub_id")
                        if pad_info and pad_info.get("best")
                        else None
                    ),
                )
            sim["battery"] = max(0.0, sim["battery"] - float(leg["energy"]))
            sim["x"] = ox
            sim["y"] = oy
            t = arrival
            total_distance += float(leg["distance"])
            total_energy += float(leg["energy"])
            storm_weighted += float(leg["storm_exposure_frac"]) * max(1, eta)
            leg_ticks += max(1, eta)
            nfz_blocked = nfz_blocked or bool(leg["nfz_blocked"])
            if distance(sim["x"], sim["y"], ox, oy) > DELIVERY_RADIUS:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="delivery_range",
                )
            freshness = self._order_freshness(order, delivery_tick)
            pred = predictor.predict_deliver(
                sim,
                order,
                tick=delivery_tick,
            )
            if (
                not pred.get("delivered", False)
                or pred.get("crashed", False)
                or pred.get("nfz_hit", False)
            ):
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason=(
                        "delivery_nfz"
                        if pred.get("nfz_hit", False)
                        else "delivery_failed"
                    ),
                )
            expired = delivery_tick > int(order.get("expire_tick", 10**9))
            if expired:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="order_expired",
                )
            expected = order_expected_value(order, delivery_tick, freshness)
            load_tick = order.get("first_loaded_tick")
            outcomes.append(
                MissionOrderOutcome(
                    order_id=str(order.get("id", "")),
                    delivery_tick=int(delivery_tick),
                    load_tick=(
                        int(load_tick) if load_tick is not None else None
                    ),
                    freshness=float(freshness),
                    ontime=delivery_tick
                    <= int(order.get("deadline_tick", 10**9)),
                    expired=False,
                    expected_value=float(expected),
                )
            )
            total_energy += float(pred.get("drain", 0.0))
            sim["battery"] = float(pred.get("battery", sim["battery"]))
            sim["payload_weight"] = max(
                0.0, float(sim["payload_weight"]) - float(order.get("weight", 0.0))
            )
            t = delivery_tick + 1
            prior_best = (
                pad_info.get("best") if pad_info is not None else None
            )
            best: dict[str, Any] | None = None
            if (
                prior_best is not None
                and float(prior_best.get("reserve_margin", 0.0)) >= 4.0
            ):
                # Comfortable reserve margin: delivery drain/tick shift is
                # small; full validation still checks post-delivery reserves.
                best = dict(prior_best)
            else:
                pad_after = self.safe_pad_report(
                    sim,
                    min(t, max_ticks - 1),
                    predictor,
                    payload_weight=sim["payload_weight"],
                    cfg=cfg,
                )
                best = pad_after.get("best")
                tolerance = max(
                    0.0, float(getattr(cfg, "mission_reserve_tolerance", 0.0))
                )
                if best is None:
                    min_opt = pad_after.get("min_option")
                    if (
                        min_opt is not None
                        and float(sim["battery"]) + tolerance + 1e-9
                        >= float(min_opt["required_total"])
                    ):
                        best = min_opt
            if best is None:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=max(0, t - init_tick),
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_weighted / leg_ticks if leg_ticks else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="reserve_failed_after_delivery",
                )
            last_best = best
            margin_now = float(best.get("reserve_margin", 0.0))
            if min_margin is None or margin_now < min_margin:
                min_margin = margin_now
        # Use the last post-delivery safe-pad check (same state/tick).
        best = last_best
        if best is None:
            pad_final = self.safe_pad_report(
                sim,
                min(t, max_ticks - 1),
                predictor,
                payload_weight=sim["payload_weight"],
                cfg=cfg,
            )
            best = pad_final.get("best")
        if best is None:
            return MissionResult(
                feasible=False,
                orders=outcomes,
                start_tick=init_tick,
                end_tick=t,
                total_ticks=max(0, t - init_tick),
                total_distance=total_distance,
                total_energy=total_energy,
                storm_exposure=(
                    storm_weighted / leg_ticks if leg_ticks else 0.0
                ),
                nfz_blocked=nfz_blocked,
                failure_reason="reserve_failed_final",
            )
        margin_now = float(best.get("reserve_margin", 0.0))
        if min_margin is None or margin_now < min_margin:
            min_margin = margin_now
        return MissionResult(
            feasible=True,
            orders=outcomes,
            start_tick=init_tick,
            end_tick=t,
            total_ticks=max(0, t - init_tick),
            total_distance=float(total_distance),
            total_energy=float(total_energy),
            storm_exposure=(
                storm_weighted / leg_ticks if leg_ticks else 0.0
            ),
            nfz_blocked=bool(nfz_blocked),
            safe_pad_id=str(best.get("hub_id", "")),
            reserve_margin=(
                float(min_margin) if min_margin is not None else None
            ),
            final_battery=float(sim.get("battery", 0.0)),
            metadata={"safe_pad": dict(best)},
        )

    def evaluate_scan_fast(
        self,
        drone: dict[str, Any],
        point: tuple[float, float],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        tx, ty = float(point[0]), float(point[1])
        leg = self._leg_estimate(
            sim, tx, ty, start_tick, predictor, sim["payload_weight"], cfg
        )
        eta = int(leg["eta"])
        arrival = start_tick + eta
        if arrival > int(predictor.max_ticks):
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=start_tick,
                failure_reason="horizon",
            )
        ok, pad_info, reason = self._check_leg_guard(
            sim,
            target_x=tx,
            target_y=ty,
            tick=start_tick,
            arrival_tick=arrival,
            leg_energy=float(leg["energy"]),
            payload_after_leg=float(sim["payload_weight"]),
            predictor=predictor,
            cfg=cfg,
        )
        if not ok:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=start_tick,
                failure_reason=reason or "reserve_failed",
            )
        sim["battery"] = max(0.0, sim["battery"] - float(leg["energy"]))
        sim["x"] = tx
        sim["y"] = ty
        pad_final = self.safe_pad_report(
            sim,
            min(arrival, max(1, int(predictor.max_ticks)) - 1),
            predictor,
            payload_weight=sim["payload_weight"],
            cfg=cfg,
        )
        best = pad_final.get("best")
        if best is None:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=arrival,
                failure_reason="reserve_failed",
            )
        return MissionResult(
            feasible=True,
            start_tick=start_tick,
            end_tick=arrival,
            total_ticks=eta,
            total_distance=float(leg["distance"]),
            total_energy=float(leg["energy"]),
            storm_exposure=float(leg["storm_exposure_frac"]),
            nfz_blocked=bool(leg["nfz_blocked"]),
            safe_pad_id=str(best.get("hub_id", "")),
            reserve_margin=float(best.get("reserve_margin", 0.0)),
            final_battery=float(sim.get("battery", 0.0)),
            metadata={"safe_pad": dict(best)},
        )

    def evaluate_move_point_fast(
        self,
        drone: dict[str, Any],
        point: tuple[float, float],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> MissionResult:
        """Fast move-to-point chain with conservative safe-pad reserve."""
        return self.evaluate_scan_fast(drone, point, tick, predictor, cfg)

    def evaluate_charge_options(
        self,
        drone: dict[str, Any],
        tick: int,
        predictor: WorldPredictor,
        cfg: Any,
    ) -> list[dict[str, Any]]:
        """Rank charging hubs (storms allowed; powered preferred over outage)."""
        t = int(tick)
        max_ticks = max(1, int(predictor.max_ticks))
        factor = self.safety_factor(cfg)
        margin = self.reserve_margin(drone, cfg)
        battery = float(drone.get("battery", 0.0))
        payload = float(drone.get("payload_weight", 0.0))
        x = float(drone.get("x", 0.0))
        y = float(drone.get("y", 0.0))
        options: list[dict[str, Any]] = []
        for hub in predictor.hubs:
            hub_id = str(hub.get("id", ""))
            hx = float(hub["x"])
            hy = float(hub["y"])
            dist = distance(x, y, hx, hy)
            is_docked_here = dist <= HUB_DOCK_RADIUS
            if is_docked_here:
                estimate = {
                    "distance": 0.0,
                    "eta": 0,
                    "energy": 0.0,
                    "storm_exposure_frac": 0.0,
                    "nfz_blocked": False,
                }
            else:
                estimate = self._leg_estimate(
                    drone, hx, hy, t, predictor, payload, cfg
                )
            eta = int(estimate["eta"])
            arrival = min(max_ticks - 1, t + eta)
            power = predictor.hub_power_at(hub_id, arrival)
            power_status = str(power.get("power_status", "ONLINE"))
            powered = power_status != "OUTAGE"
            storm_covered = in_storm(hx, hy, predictor.storms_at(arrival))
            hub_nfz = _point_in_visible_nfz(hx, hy, predictor, t) or (
                _point_in_visible_nfz(hx, hy, predictor, arrival)
            )
            energy = float(estimate["energy"])
            guard_energy = energy / _ROUTE_ESTIMATE_INTERNAL_FACTOR
            required_total = guard_energy * factor + margin
            reachable = bool(
                not hub_nfz
                and (
                    is_docked_here
                    or (
                        t + eta <= max_ticks
                        and battery + 1e-9 >= required_total
                    )
                )
            )
            options.append(
                {
                    "hub_id": hub_id,
                    "x": hx,
                    "y": hy,
                    "distance": dist,
                    "eta": eta,
                    "energy": energy,
                    "guard_energy": guard_energy,
                    "required_total": required_total,
                    "reachable": reachable,
                    "powered": powered,
                    "power_status_at_arrival": power_status,
                    "storm_covered": bool(storm_covered),
                    "storm_exposure_frac": float(
                        estimate["storm_exposure_frac"]
                    ),
                    "nfz_blocked": bool(estimate["nfz_blocked"]),
                    "hub_nfz": bool(hub_nfz),
                }
            )
        reachable_opts = [opt for opt in options if opt["reachable"]]
        pool = reachable_opts if reachable_opts else [opt for opt in options if not opt["hub_nfz"]]
        if not pool:
            pool = list(options)
        pool.sort(
            key=lambda opt: (
                0 if opt["reachable"] else 1,
                0 if opt["powered"] else 1,
                0 if not opt["storm_covered"] else 1,
                0 if not opt["nfz_blocked"] else 1,
                round(float(opt["distance"]), 6),
                int(opt["eta"]),
                str(opt["hub_id"]),
            )
        )
        return pool

    # ------------------------------------------------------------------ full chains
    @staticmethod
    def _path_distance(
        start_x: float,
        start_y: float,
        path: Sequence[dict[str, Any]],
    ) -> float:
        total = 0.0
        px, py = float(start_x), float(start_y)
        for point in path:
            nx = float(point.get("x", px))
            ny = float(point.get("y", py))
            total += distance(px, py, nx, ny)
            px, py = nx, ny
        return total

    def _full_move_leg(
        self,
        drone: dict[str, Any],
        *,
        target_x: float,
        target_y: float,
        tick: int,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: Any,
        cfg: Any,
    ) -> dict[str, Any]:
        # Route feasibility uses the WP-20 planner per-tick reserve guard;
        # aligned 1.25x+margin mission reserve is enforced by the fast chain
        # guard and by the post-leg/post-delivery safe-pad checks below.
        result = planner.evaluate_route(
            drone,
            float(target_x),
            float(target_y),
            state=state,
            predictor=predictor,
            start_tick=int(tick),
            stop_radius=8.0,
            reserve_margin=1.0,
            reserve_energy_factor=1.0,
        )
        ok = bool(
            result.get("feasible", False)
            and result.get("reached", False)
            and not result.get("crashed", False)
            and int(result.get("nfz_hits", 0)) == 0
            and not result.get("reserve_failed", False)
        )
        path = result.get("path") or []
        return {
            "ok": ok,
            "ticks": int(result.get("ticks", 0)),
            "x": float(result.get("x", drone.get("x", 0.0))),
            "y": float(result.get("y", drone.get("y", 0.0))),
            "battery": float(result.get("final_battery", drone.get("battery", 0.0))),
            "battery_used": float(result.get("battery_used", 0.0)),
            "distance": self._path_distance(
                float(drone.get("x", 0.0)), float(drone.get("y", 0.0)), path
            ),
            "storm_ticks": int(result.get("storm_ticks", 0)),
            "nfz_detour": bool(
                result.get("nfz_detour_active", False)
                or str(result.get("route_name", "")) == "nfz_detour"
            ),
            "result": result,
        }

    def evaluate_delivery_full(
        self,
        drone: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: Any,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        ordered = delivery_sequence(
            orders,
            float(drone.get("x", 0.0)),
            float(drone.get("y", 0.0)),
        )
        copies = [self._order_copy(order, start_tick) for order in ordered]
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        result = self._walk_delivery_full(
            sim, copies, start_tick, state, predictor, planner, cfg
        )
        result.validated_full = True
        return result

    def evaluate_pickup_full(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: Any,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        max_ticks = max(1, int(predictor.max_ticks))
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        hx = float(hub["x"])
        hy = float(hub["y"])
        t = start_tick
        if _point_in_visible_nfz(hx, hy, predictor, t):
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                failure_reason="hub_in_nfz",
                validated_full=True,
            )
        total_distance = 0.0
        total_energy = 0.0
        storm_ticks_total = 0
        leg_ticks_total = 0
        nfz_blocked = False
        if distance(sim["x"], sim["y"], hx, hy) > HUB_DOCK_RADIUS:
            leg = self._full_move_leg(
                sim,
                target_x=hx,
                target_y=hy,
                tick=t,
                state=state,
                predictor=predictor,
                planner=planner,
                cfg=cfg,
            )
            if not leg["ok"]:
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t + int(leg["ticks"]),
                    total_ticks=int(leg["ticks"]),
                    failure_reason="route_infeasible",
                    validated_full=True,
                )
            sim["x"] = float(leg["x"])
            sim["y"] = float(leg["y"])
            sim["battery"] = float(leg["battery"])
            t += int(leg["ticks"])
            total_distance += float(leg["distance"])
            total_energy += float(leg["battery_used"])
            storm_ticks_total += int(leg["storm_ticks"])
            leg_ticks_total += max(1, int(leg["ticks"]))
            nfz_blocked = nfz_blocked or bool(leg["nfz_detour"])
            if distance(sim["x"], sim["y"], hx, hy) > HUB_DOCK_RADIUS:
                return MissionResult(
                    feasible=False,
                    start_tick=start_tick,
                    end_tick=t,
                    total_ticks=t - start_tick,
                    failure_reason="hub_range",
                    validated_full=True,
                )
        load_tick = t
        batch_weight = sum(float(o.get("weight", 0.0)) for o in orders)
        payload_after = float(sim["payload_weight"]) + batch_weight
        if payload_after > float(sim.get("max_payload", 0.0)) + 1e-6:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                total_ticks=t - start_tick,
                failure_reason="payload_limit",
                validated_full=True,
            )
        t += 1
        sim["payload_weight"] = payload_after
        sim["x"] = hx
        sim["y"] = hy
        # Hub itself is the safe pad after loading; verify guard with new payload.
        pad_after_load = self.safe_pad_report(
            sim,
            min(t, max_ticks - 1),
            predictor,
            payload_weight=payload_after,
            cfg=cfg,
        )
        if not pad_after_load.get("reserve_feasible", False):
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=t,
                total_ticks=t - start_tick,
                failure_reason="reserve_failed_after_load",
                validated_full=True,
            )
        copies = [
            self._order_copy(order, load_tick)
            for order in delivery_sequence(orders, hx, hy)
        ]
        result = self._walk_delivery_full(
            sim,
            copies,
            t,
            state,
            predictor,
            planner,
            cfg,
            start_tick=start_tick,
            total_distance=total_distance,
            total_energy=total_energy,
            storm_ticks_total=storm_ticks_total,
            leg_ticks_total=leg_ticks_total,
            nfz_blocked=nfz_blocked,
        )
        result.validated_full = True
        result.metadata["load_tick"] = load_tick
        result.metadata["hub_id"] = str(hub.get("id", ""))
        return result

    def _walk_delivery_full(
        self,
        sim: dict[str, Any],
        orders: Sequence[dict[str, Any]],
        tick: int,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: Any,
        cfg: Any,
        *,
        start_tick: int | None = None,
        total_distance: float = 0.0,
        total_energy: float = 0.0,
        storm_ticks_total: int = 0,
        leg_ticks_total: int = 0,
        nfz_blocked: bool = False,
    ) -> MissionResult:
        t = int(tick)
        init_tick = int(tick) if start_tick is None else int(start_tick)
        max_ticks = max(1, int(predictor.max_ticks))
        outcomes: list[MissionOrderOutcome] = []
        min_margin: float | None = None
        for order in orders:
            ox = float(order.get("x", 0.0))
            oy = float(order.get("y", 0.0))
            leg = self._full_move_leg(
                sim,
                target_x=ox,
                target_y=oy,
                tick=t,
                state=state,
                predictor=predictor,
                planner=planner,
                cfg=cfg,
            )
            if not leg["ok"]:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t + int(leg["ticks"]),
                    total_ticks=(t - init_tick) + int(leg["ticks"]),
                    total_distance=total_distance,
                    total_energy=total_energy + float(leg["battery_used"]),
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked or bool(leg["nfz_detour"]),
                    failure_reason="route_infeasible",
                    validated_full=True,
                )
            sim["x"] = float(leg["x"])
            sim["y"] = float(leg["y"])
            sim["battery"] = float(leg["battery"])
            t += int(leg["ticks"])
            total_distance += float(leg["distance"])
            total_energy += float(leg["battery_used"])
            storm_ticks_total += int(leg["storm_ticks"])
            leg_ticks_total += max(1, int(leg["ticks"]))
            nfz_blocked = nfz_blocked or bool(leg["nfz_detour"])
            if distance(sim["x"], sim["y"], ox, oy) > DELIVERY_RADIUS:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=t - init_tick,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="delivery_range",
                    validated_full=True,
                )
            delivery_tick = t
            if delivery_tick > max_ticks:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=t - init_tick,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="horizon",
                    validated_full=True,
                )
            freshness = self._order_freshness(order, delivery_tick)
            pred = predictor.predict_deliver(
                sim,
                order,
                tick=delivery_tick,
            )
            if (
                not pred.get("delivered", False)
                or pred.get("crashed", False)
                or pred.get("nfz_hit", False)
            ):
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=t - init_tick,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason=(
                        "delivery_nfz"
                        if pred.get("nfz_hit", False)
                        else "delivery_failed"
                    ),
                    validated_full=True,
                )
            expired = delivery_tick > int(order.get("expire_tick", 10**9))
            if expired:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=t - init_tick,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="order_expired",
                    validated_full=True,
                )
            expected = order_expected_value(order, delivery_tick, freshness)
            load_tick = order.get("first_loaded_tick")
            outcomes.append(
                MissionOrderOutcome(
                    order_id=str(order.get("id", "")),
                    delivery_tick=int(delivery_tick),
                    load_tick=(
                        int(load_tick) if load_tick is not None else None
                    ),
                    freshness=float(freshness),
                    ontime=delivery_tick
                    <= int(order.get("deadline_tick", 10**9)),
                    expired=False,
                    expected_value=float(expected),
                )
            )
            total_energy += float(pred.get("drain", 0.0))
            sim["battery"] = float(pred.get("battery", sim["battery"]))
            sim["payload_weight"] = max(
                0.0, float(sim["payload_weight"]) - float(order.get("weight", 0.0))
            )
            t = delivery_tick + 1
            pad_after = self.safe_pad_report(
                sim,
                min(t, max_ticks - 1),
                predictor,
                payload_weight=sim["payload_weight"],
                cfg=cfg,
            )
            best = pad_after.get("best")
            if best is None:
                return MissionResult(
                    feasible=False,
                    orders=outcomes,
                    start_tick=init_tick,
                    end_tick=t,
                    total_ticks=t - init_tick,
                    total_distance=total_distance,
                    total_energy=total_energy,
                    storm_exposure=(
                        storm_ticks_total / leg_ticks_total
                        if leg_ticks_total
                        else 0.0
                    ),
                    nfz_blocked=nfz_blocked,
                    failure_reason="reserve_failed_after_delivery",
                    validated_full=True,
                )
            margin_now = float(best.get("reserve_margin", 0.0))
            if min_margin is None or margin_now < min_margin:
                min_margin = margin_now
        pad_final = self.safe_pad_report(
            sim,
            min(t, max_ticks - 1),
            predictor,
            payload_weight=sim["payload_weight"],
            cfg=cfg,
        )
        best = pad_final.get("best")
        if best is None:
            return MissionResult(
                feasible=False,
                orders=outcomes,
                start_tick=init_tick,
                end_tick=t,
                total_ticks=t - init_tick,
                total_distance=total_distance,
                total_energy=total_energy,
                storm_exposure=(
                    storm_ticks_total / leg_ticks_total
                    if leg_ticks_total
                    else 0.0
                ),
                nfz_blocked=nfz_blocked,
                failure_reason="reserve_failed_final",
                validated_full=True,
            )
        margin_now = float(best.get("reserve_margin", 0.0))
        if min_margin is None or margin_now < min_margin:
            min_margin = margin_now
        return MissionResult(
            feasible=True,
            orders=outcomes,
            start_tick=init_tick,
            end_tick=t,
            total_ticks=t - init_tick,
            total_distance=float(total_distance),
            total_energy=float(total_energy),
            storm_exposure=(
                storm_ticks_total / leg_ticks_total if leg_ticks_total else 0.0
            ),
            nfz_blocked=bool(nfz_blocked),
            safe_pad_id=str(best.get("hub_id", "")),
            reserve_margin=(
                float(min_margin) if min_margin is not None else None
            ),
            final_battery=float(sim.get("battery", 0.0)),
            validated_full=True,
            metadata={"safe_pad": dict(best)},
        )

    def evaluate_scan_full(
        self,
        drone: dict[str, Any],
        point: tuple[float, float],
        tick: int,
        state: dict[str, Any],
        predictor: WorldPredictor,
        planner: Any,
        cfg: Any,
    ) -> MissionResult:
        start_tick = int(tick)
        sim = dict(drone)
        sim["x"] = float(drone.get("x", 0.0))
        sim["y"] = float(drone.get("y", 0.0))
        sim["battery"] = float(drone.get("battery", 0.0))
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        tx, ty = float(point[0]), float(point[1])
        leg = self._full_move_leg(
            sim,
            target_x=tx,
            target_y=ty,
            tick=start_tick,
            state=state,
            predictor=predictor,
            planner=planner,
            cfg=cfg,
        )
        if not leg["ok"]:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=start_tick + int(leg["ticks"]),
                total_ticks=int(leg["ticks"]),
                failure_reason="route_infeasible",
                validated_full=True,
            )
        sim["x"] = float(leg["x"])
        sim["y"] = float(leg["y"])
        sim["battery"] = float(leg["battery"])
        end_tick = start_tick + int(leg["ticks"])
        pad_final = self.safe_pad_report(
            sim,
            min(end_tick, max(1, int(predictor.max_ticks)) - 1),
            predictor,
            payload_weight=sim["payload_weight"],
            cfg=cfg,
        )
        best = pad_final.get("best")
        if best is None:
            return MissionResult(
                feasible=False,
                start_tick=start_tick,
                end_tick=end_tick,
                total_ticks=int(leg["ticks"]),
                total_distance=float(leg["distance"]),
                total_energy=float(leg["battery_used"]),
                failure_reason="reserve_failed",
                validated_full=True,
            )
        return MissionResult(
            feasible=True,
            start_tick=start_tick,
            end_tick=end_tick,
            total_ticks=int(leg["ticks"]),
            total_distance=float(leg["distance"]),
            total_energy=float(leg["battery_used"]),
            storm_exposure=(
                int(leg["storm_ticks"]) / max(1, int(leg["ticks"]))
            ),
            nfz_blocked=bool(leg["nfz_detour"]),
            safe_pad_id=str(best.get("hub_id", "")),
            reserve_margin=float(best.get("reserve_margin", 0.0)),
            final_battery=float(leg["battery"]),
            validated_full=True,
            metadata={"safe_pad": dict(best)},
        )
