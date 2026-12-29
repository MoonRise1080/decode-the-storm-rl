"""Motion planner: wind-compensated, hazard-aware routing and action expansion.

Provides one-tick MOVE planning with:
- wind-compensated aiming
- storm/NFZ detour waypoint candidates
- strict battery/crash feasibility checks with safety margins
- multi-tick route evaluation (`evaluate_route`)
- blackout-aware charging hub selection (`choose_charge_hub`)
- expansion of `rl.candidates.Candidate` macro-actions to valid engine actions
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from skyfleet.helpers import (
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    STORM_SPEED_MULT,
    NFZ_SPEED_MULT,
    WIND_DRIFT_FACTOR,
    distance,
    eta_ticks,
    in_nfz,
    in_storm,
    segment_intersects_circle,
)

from .candidates import ReservationState
from .forward_model import WorldPredictor
from .types import Candidate
from .utils import clamp, find_dock_hub, make_idle_action, make_move_action


@dataclass
class MotionConfig:
    """Widths/margins for motion planning and hazard avoidance."""

    battery_margin: float = 1.0
    dock_battery_margin: float = 0.3
    nfz_padding: float = 18.0
    storm_padding: float = 16.0
    storm_penalty: float = 300.0
    detour_ring_points: int = 16
    max_route_ticks: int = 120


def _effective_speed(
    drone: dict[str, Any],
    tick: int,
    predictor: WorldPredictor,
) -> float:
    speed = float(
        drone.get(
            "max_speed",
            DRONE_SPECS[drone["drone_class"]]["max_speed"],
        )
    )
    storms = predictor.storms_at(tick)
    nfzs = predictor.active_nfzs_at(tick)
    if in_storm(float(drone["x"]), float(drone["y"]), storms):
        speed *= STORM_SPEED_MULT
    if in_nfz(float(drone["x"]), float(drone["y"]), nfzs):
        speed *= NFZ_SPEED_MULT
    return max(4.0, speed)


def _wind_compensated_aim(
    drone: dict[str, Any],
    target_x: float,
    target_y: float,
    tick: int,
    predictor: WorldPredictor,
    map_size: float,
) -> tuple[float, float]:
    """Return a MOVE waypoint that steers toward target compensating crosswind."""
    x = float(drone["x"])
    y = float(drone["y"])
    dx = float(target_x) - x
    dy = float(target_y) - y
    dist = math.hypot(dx, dy)
    if dist <= 1e-9:
        return clamp(float(target_x), 0.0, map_size), clamp(
            float(target_y), 0.0, map_size
        )
    speed = _effective_speed(drone, tick, predictor)
    if dist <= speed * 1.05:
        return clamp(float(target_x), 0.0, map_size), clamp(
            float(target_y), 0.0, map_size
        )
    ex, ey = dx / dist, dy / dist
    wind = predictor.wind_at(tick)
    drx = WIND_DRIFT_FACTOR * float(wind.get("vx", 0.0))
    dry = WIND_DRIFT_FACTOR * float(wind.get("vy", 0.0))
    # Perpendicular basis vector.
    px, py = -ey, ex
    dp = drx * px + dry * py
    if abs(dp) < speed * 0.95:
        up = -dp / speed
        ue = math.sqrt(max(0.0, 1.0 - up * up))
        ux = ex * ue + px * up
        uy = ey * ue + py * up
        step = speed  # waypoint far enough to allow a full engine step
        wx = clamp(x + ux * step, 0.0, map_size)
        wy = clamp(y + uy * step, 0.0, map_size)
        return wx, wy
    return clamp(float(target_x), 0.0, map_size), clamp(
        float(target_y), 0.0, map_size
    )


def _segment_hits_hazard(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    hazard: dict[str, Any],
    padding: float,
) -> bool:
    return segment_intersects_circle(
        x1,
        y1,
        x2,
        y2,
        float(hazard["x"]),
        float(hazard["y"]),
        float(hazard["radius"]) + padding,
    )


def _generate_detour_waypoints(
    drone: dict[str, Any],
    target_x: float,
    target_y: float,
    tick: int,
    predictor: WorldPredictor,
    map_size: float,
    config: MotionConfig,
    *,
    nfzs: Sequence[dict[str, Any]] | None = None,
) -> list[tuple[float, float]]:
    x = float(drone["x"])
    y = float(drone["y"])
    points: list[tuple[float, float]] = []
    storms = predictor.storms_at(tick)
    if nfzs is None:
        nfzs = predictor.active_nfzs_at(tick)

    blockers: list[tuple[dict[str, Any], float]] = []
    for s in storms:
        if _segment_hits_hazard(x, y, target_x, target_y, s, config.storm_padding):
            blockers.append((s, config.storm_padding))
    for z in nfzs:
        if _segment_hits_hazard(x, y, target_x, target_y, z, config.nfz_padding):
            blockers.append((z, config.nfz_padding))
    if not blockers:
        return points

    for hazard, padding in blockers:
        cx = float(hazard["x"])
        cy = float(hazard["y"])
        r = float(hazard["radius"]) + padding + 6.0
        ang_start = math.atan2(y - cy, x - cx)
        ang_goal = math.atan2(target_y - cy, target_x - cx)
        ring = max(8, config.detour_ring_points)
        for i in range(ring):
            ang = ang_start + (2.0 * math.pi * i) / ring
            wx = clamp(cx + math.cos(ang) * r, 0.0, map_size)
            wy = clamp(cy + math.sin(ang) * r, 0.0, map_size)
            points.append((wx, wy))
        # Midpoint perpendicular detours.
        dx = target_x - x
        dy = target_y - y
        dist = math.hypot(dx, dy)
        if dist > 1e-6:
            px, py = -dy / dist, dx / dist
            mx, my = (x + target_x) * 0.5, (y + target_y) * 0.5
            for sign in (1.0, -1.0):
                wx = clamp(mx + sign * px * r * 1.2, 0.0, map_size)
                wy = clamp(my + sign * py * r * 1.2, 0.0, map_size)
                points.append((wx, wy))
        # Also some points biased toward the target side of the ring.
        for delta in (-0.7, 0.7, -1.3, 1.3):
            ang = ang_goal + delta
            wx = clamp(cx + math.cos(ang) * r, 0.0, map_size)
            wy = clamp(cy + math.sin(ang) * r, 0.0, map_size)
            points.append((wx, wy))
    return points


class MotionPlanner:
    """Wind/hazard-aware route planner and candidate action expander."""

    def __init__(self, config: MotionConfig | None = None) -> None:
        self.config = config or MotionConfig()

    # ------------------------------------------------------------------ move selection
    def _evaluate_move(
        self,
        drone: dict[str, Any],
        waypoint_x: float,
        waypoint_y: float,
        target_x: float,
        target_y: float,
        tick: int,
        predictor: WorldPredictor,
    ) -> tuple[bool, float, dict[str, Any]]:
        pred = predictor.predict_move(
            drone, waypoint_x, waypoint_y, tick=tick
        )
        cfg = self.config
        if pred["crashed"]:
            return False, float("inf"), pred
        if pred["nfz_hit"]:
            # If already starting inside an NFZ, allow escaping move but penalize.
            nfzs = predictor.active_nfzs_at(tick)
            if not in_nfz(float(drone["x"]), float(drone["y"]), nfzs):
                return False, float("inf"), pred
            # If still inside after move, reject unless no other option later.
        min_battery = (
            cfg.dock_battery_margin
            if pred.get("at_hub", False)
            else cfg.battery_margin
        )
        if pred["battery"] + 1e-9 < min_battery:
            return False, float("inf"), pred

        dist_after = distance(pred["x"], pred["y"], target_x, target_y)
        score = dist_after
        storms = predictor.storms_at(tick)
        target_in_storm = any(
            distance(target_x, target_y, s["x"], s["y"]) <= float(s["radius"]) + 2.0
            for s in storms
        )
        if pred["storm_hit"] and not target_in_storm:
            score += cfg.storm_penalty
        if pred["nfz_hit"]:
            score += cfg.storm_penalty * 1.5
        score += 0.02 * float(pred["drain"])
        return True, score, pred

    def select_move(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        *,
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int | None = None,
        debug_label: str = "move",
    ) -> dict[str, Any] | None:
        """Choose the best safe one-tick MOVE toward (target_x, target_y)."""
        t = int(state.get("tick", predictor.tick)) if tick is None else int(tick)
        map_size = float(state.get("map_size", predictor.map_size))
        x = float(drone["x"])
        y = float(drone["y"])
        target_x = clamp(float(target_x), 0.0, map_size)
        target_y = clamp(float(target_y), 0.0, map_size)

        visible_nfzs = predictor.visible_nfzs_at(t)
        target_inside_nfz = any(
            distance(target_x, target_y, z["x"], z["y"]) <= float(z["radius"])
            for z in visible_nfzs
        )
        avoid_nfzs = (
            []
            if target_inside_nfz
            else [z for z in visible_nfzs]
        )

        waypoint_specs: list[tuple[float, float]] = []
        aim_direct = _wind_compensated_aim(
            drone, target_x, target_y, t, predictor, map_size
        )
        waypoint_specs.append(aim_direct)
        waypoint_specs.append((target_x, target_y))
        waypoint_specs.extend(
            _generate_detour_waypoints(
                drone,
                target_x,
                target_y,
                t,
                predictor,
                map_size,
                self.config,
                nfzs=avoid_nfzs,
            )
        )

        best: tuple[float, dict[str, Any]] | None = None
        start_x0, start_y0 = float(drone["x"]), float(drone["y"])
        for wx, wy in waypoint_specs:
            ok, score, pred = self._evaluate_move(
                drone, wx, wy, target_x, target_y, t, predictor
            )
            if not ok:
                continue
            end_x1, end_y1 = float(pred["x"]), float(pred["y"])
            # NFZ avoidance rules:
            # - Outside a zone: reject moves that cross/enter it.
            # - Already inside a zone: allow only moves that increase distance
            #   from the center (escaping over multiple ticks) or exit it.
            for z in avoid_nfzs:
                zx, zy, zr = float(z["x"]), float(z["y"]), float(z["radius"])
                start_in = distance(start_x0, start_y0, zx, zy) <= zr
                end_in = distance(end_x1, end_y1, zx, zy) <= zr
                if start_in:
                    start_d = distance(start_x0, start_y0, zx, zy)
                    end_d = distance(end_x1, end_y1, zx, zy)
                    if end_in and end_d <= start_d + 0.1:
                        ok = False
                        break
                elif end_in or segment_intersects_circle(
                    start_x0, start_y0, end_x1, end_y1, zx, zy, zr
                ):
                    ok = False
                    break
            if not ok:
                continue
            if best is None or score < best[0] - 1e-9:
                best = (score, {"x": wx, "y": wy, "pred": pred})
        if best is None:
            return None
        chosen = best[1]
        action = make_move_action(
            drone["id"],
            chosen["x"],
            chosen["y"],
            debug_label=debug_label,
        )
        action["_prediction"] = chosen["pred"]  # internal helper, stripped by callers if needed
        return action

    def plan_move(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        *,
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int | None = None,
        debug_label: str = "move",
    ) -> dict[str, Any] | None:
        """Return a safe engine MOVE action (or None if no safe move exists)."""
        action = self.select_move(
            drone,
            target_x,
            target_y,
            state=state,
            predictor=predictor,
            tick=tick,
            debug_label=debug_label,
        )
        if action is None:
            return None
        clean = {k: v for k, v in action.items() if k != "_prediction"}
        return clean

    # ------------------------------------------------------------------ route evaluation
    def evaluate_route(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        *,
        state: dict[str, Any],
        predictor: WorldPredictor,
        start_tick: int | None = None,
        max_ticks: int | None = None,
        stop_radius: float = 2.0,
    ) -> dict[str, Any]:
        """Simulate a multi-tick route using the planner; check feasibility."""
        t = int(state.get("tick", predictor.tick)) if start_tick is None else int(start_tick)
        max_steps = (
            self.config.max_route_ticks if max_ticks is None else int(max_ticks)
        )
        sim = dict(drone)
        sim["x"] = float(drone["x"])
        sim["y"] = float(drone["y"])
        sim["battery"] = float(drone["battery"])
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
        target_x = clamp(float(target_x), 0.0, float(state.get("map_size", 1000.0)))
        target_y = clamp(float(target_y), 0.0, float(state.get("map_size", 1000.0)))
        map_size = float(state.get("map_size", 1000.0))

        path: list[dict[str, Any]] = []
        total_drain = 0.0
        storm_ticks = 0
        nfz_hits = 0
        crashed = False
        feasible = True
        reached = (
            distance(sim["x"], sim["y"], target_x, target_y) <= stop_radius
        )
        steps = 0
        while not reached and steps < max_steps and not crashed:
            if t >= predictor.max_ticks:
                feasible = False
                break
            action = self.plan_move(
                sim,
                target_x,
                target_y,
                state=state,
                predictor=predictor,
                tick=t,
                debug_label="route",
            )
            if action is None:
                feasible = False
                break
            pred = predictor.predict_move(sim, action["x"], action["y"], t)
            if pred["crashed"] or pred["nfz_hit"]:
                feasible = False
                break
            sim["x"] = pred["x"]
            sim["y"] = pred["y"]
            sim["battery"] = pred["battery"]
            total_drain += float(pred["drain"])
            if pred["storm_hit"]:
                storm_ticks += 1
            if pred["nfz_hit"]:
                nfz_hits += 1
            steps += 1
            t += 1
            path.append(
                {
                    "tick": t,
                    "x": pred["x"],
                    "y": pred["y"],
                    "battery": pred["battery"],
                    "drain": pred["drain"],
                    "storm_hit": pred["storm_hit"],
                    "nfz_hit": pred["nfz_hit"],
                }
            )
            if distance(sim["x"], sim["y"], target_x, target_y) <= stop_radius:
                reached = True
                break
            # If battery fell below margin airborne and no safe route, stop.
            at_hub = (
                find_dock_hub(sim["x"], sim["y"], state.get("hubs", []))
                is not None
            )
            margin = (
                self.config.dock_battery_margin
                if at_hub
                else self.config.battery_margin
            )
            if sim["battery"] + 1e-9 < margin and not reached:
                feasible = False
                break

        if not reached:
            feasible = False
        return {
            "reached": reached,
            "feasible": feasible and not crashed and not nfz_hits,
            "ticks": steps,
            "end_tick": t,
            "x": sim["x"],
            "y": sim["y"],
            "final_battery": sim["battery"],
            "battery_used": total_drain,
            "storm_ticks": storm_ticks,
            "nfz_hits": nfz_hits,
            "crashed": crashed,
            "path": path,
        }

    # ------------------------------------------------------------------ charging/routing helpers
    def choose_charge_hub(
        self,
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        *,
        reservations: ReservationState | None = None,
        tick: int | None = None,
    ) -> dict[str, Any] | None:
        """Pick the nearest charging hub that will have power on arrival."""
        t = int(state.get("tick", predictor.tick)) if tick is None else int(tick)
        map_size_unused = float(state.get("map_size", 1000.0))
        del map_size_unused
        candidates: list[tuple[float, dict[str, Any]]] = []
        for hub in state.get("hubs", []):
            hub_id = hub["id"]
            if reservations is not None:
                if reservations.pads_remaining(hub_id, state) <= 0:
                    continue
            hx, hy = float(hub["x"]), float(hub["y"])
            eta = max(
                1,
                int(
                    eta_ticks(
                        drone,
                        hx,
                        hy,
                        wind=predictor.wind_at(t),
                        storms=predictor.storms_at(t),
                        no_fly_zones=predictor.active_nfzs_at(t),
                    )
                ),
            )
            power = predictor.hub_power_at(hub_id, t + eta)
            if power["power_status"] == "OUTAGE":
                continue
            dist = distance(float(drone["x"]), float(drone["y"]), hx, hy)
            candidates.append(
                (
                    dist,
                    {
                        "hub_id": hub_id,
                        "x": hx,
                        "y": hy,
                        "eta": eta,
                        "distance": dist,
                        "power_status_at_arrival": power["power_status"],
                        "charge_pads": int(hub.get("charge_pads", 0)),
                    },
                )
            )
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]["hub_id"]))
        return candidates[0][1]

    # ------------------------------------------------------------------ candidate expansion
    def expand_candidate(
        self,
        candidate: Candidate,
        state: dict[str, Any],
        predictor: WorldPredictor,
        *,
        reservations: ReservationState | None = None,
    ) -> dict[str, Any]:
        """Expand a candidate macro-action into a valid one-tick engine action."""
        del reservations
        action = dict(candidate.action)
        if action.get("type") != "MOVE":
            action.pop("_prediction", None)
            return action
        drone = next(
            (d for d in state.get("drones", []) if d["id"] == candidate.drone_id),
            None,
        )
        if drone is None or drone.get("crashed", False):
            return make_idle_action(candidate.drone_id, "idle")
        tx = float(action.get("x", drone["x"]))
        ty = float(action.get("y", drone["y"]))
        planned = self.plan_move(
            drone,
            tx,
            ty,
            state=state,
            predictor=predictor,
            tick=int(state.get("tick", predictor.tick)),
            debug_label=candidate.debug_label or candidate.kind,
        )
        if planned is not None:
            return planned
        # If no safe MOVE exists, stay docked or take candidate action only if
        # it is predicted safe; otherwise fall back to IDLE.
        pred = predictor.predict_move(
            drone, tx, ty, tick=int(state.get("tick", predictor.tick))
        )
        if not pred["crashed"] and not pred["nfz_hit"]:
            action.pop("_prediction", None)
            return action
        return make_idle_action(candidate.drone_id, "idle")
