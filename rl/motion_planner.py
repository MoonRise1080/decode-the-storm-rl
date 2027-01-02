"""Motion planner v2: storm-aware routing, forward NFZ avoidance, safe pads.

Key WP-20 behavior:
- Multi-tick route simulation via `rl.forward_model.simulate_route` uses
  predicted wind, storm drift/surge expansion, per-tick speed/drain
  (0.55x speed inside storms, 2.4x storm drain) and strict per-tick safe-pad
  reserve checks.
- Storms are soft hazards: direct crossing routes are evaluated physically and
  allowed when feasible and cheaper than tangent detours/alternate pads; no
  hard storm penalty/blocking.
- Visible NFZs (warning + active) are hard-avoided using a deterministic
  visibility graph (inflated circles, tangent/ring vertices, Dijkstra) with
  persistent per-drone route waypoints/progress and hysteresis. Mid-route NFZ
  warnings/activation replan forward from the current position, never
  backtracking to the origin/pickup.
- `expand_candidate`/fallback helpers divert to the best reachable safe pad
  instead of panicking into IDLE/charge when the intended route is infeasible.
- Candidate route metadata hooks (`route_progress_frac`, `nfz_detour_active`,
  `nfz_tangent_side`, `route_forward_progress_frac`) are populated for the
  WP-19 v2 feature schema.

Runtime dependencies: Python stdlib + NumPy + `skyfleet.helpers`.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Sequence

from skyfleet.helpers import (
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    NFZ_SPEED_MULT,
    STORM_SPEED_MULT,
    WIND_DRIFT_FACTOR,
    distance,
    in_nfz,
    in_storm,
    segment_intersects_circle,
)

from .candidates import ReservationState
from .features import candidate_matches_task
from .forward_model import (
    WorldPredictor,
    estimate_direct_route,
    evaluate_safe_pads,
    simulate_route,
)
from .types import Candidate
from .utils import clamp, find_dock_hub, make_idle_action, make_move_action


@dataclass
class MotionConfig:
    """Widths/margins and route-cost weights for motion planning v2."""

    battery_margin: float = 1.0
    dock_battery_margin: float = 0.3
    nfz_padding: float = 18.0
    storm_padding: float = 16.0
    # Retained for backward compatibility; storms are no longer hard-penalized.
    storm_penalty: float = 0.0
    detour_ring_points: int = 16
    max_route_ticks: int = 120
    route_time_weight: float = 1.0
    route_energy_weight: float = 0.2
    route_reserve_weight: float = 0.25
    route_stop_radius: float = 8.0
    reserve_margin: float = 1.0
    reserve_energy_factor: float = 1.0
    reserve_sample_count: int = 5
    replan_interval_ticks: int = 16
    route_target_tolerance: float = 2.0
    max_route_candidates: int = 4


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
    px, py = -ey, ex
    dp = drx * px + dry * py
    if abs(dp) < speed * 0.95:
        up = -dp / speed
        ue = math.sqrt(max(0.0, 1.0 - up * up))
        ux = ex * ue + px * up
        uy = ey * ue + py * up
        step = speed
        wx = clamp(x + ux * step, 0.0, map_size)
        wy = clamp(y + uy * step, 0.0, map_size)
        return wx, wy
    return clamp(float(target_x), 0.0, map_size), clamp(
        float(target_y), 0.0, map_size
    )


def _circle_obstacle(
    zone: dict[str, Any],
    padding: float,
    kind: str,
) -> dict[str, Any]:
    return {
        "id": f"{kind}:{zone.get('id', '')}",
        "x": float(zone.get("x", 0.0)),
        "y": float(zone.get("y", 0.0)),
        "radius": max(0.0, float(zone.get("radius", 0.0))),
        "padding": max(0.0, float(padding)),
    }


def _storm_obstacles(
    storms: Sequence[dict[str, Any]], padding: float
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for storm in storms:
        radius = max(
            max(0.0, float(storm.get("radius", 0.0))),
            max(
                0.0,
                float(
                    storm.get(
                        "target_radius",
                        storm.get("base_radius", storm.get("radius", 0.0)),
                    )
                ),
            ),
        )
        out.append(
            {
                "id": f"storm:{storm.get('id', '')}",
                "x": float(storm.get("x", 0.0)),
                "y": float(storm.get("y", 0.0)),
                "radius": radius,
                "padding": max(0.0, float(padding)),
            }
        )
    return out


def _segment_clear_of_obstacles(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    obstacles: Sequence[dict[str, Any]],
    *,
    endpoint_indices: tuple[int, int] | None = None,
) -> bool:
    for obstacle in obstacles:
        cx = float(obstacle["x"])
        cy = float(obstacle["y"])
        radius = float(obstacle["radius"])
        padded = radius + float(obstacle["padding"])
        if segment_intersects_circle(x1, y1, x2, y2, cx, cy, padded):
            # Start/goal lying inside the padded ring may connect out if the
            # segment still stays outside the actual hazard radius.
            if endpoint_indices is not None and (
                0 in endpoint_indices or 1 in endpoint_indices
            ):
                if not segment_intersects_circle(
                    x1, y1, x2, y2, cx, cy, radius + 0.5
                ):
                    continue
            return False
    return True


def _visibility_graph_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: Sequence[dict[str, Any]],
    map_size: float,
    ring_vertices: int,
    *,
    direct_ok: bool | None = None,
) -> list[tuple[float, float]] | None:
    """Deterministic shortest NFZ-obstacle path with inflated-circle vertices."""
    if distance(start[0], start[1], goal[0], goal[1]) <= 1e-9:
        return []
    if not obstacles:
        return [goal]
    if direct_ok is None:
        direct_ok = _segment_clear_of_obstacles(
            start[0], start[1], goal[0], goal[1], obstacles
        )
    if direct_ok:
        return [goal]

    n_ring = max(8, int(ring_vertices))
    cos_half = math.cos(math.pi / float(n_ring))
    nodes: list[tuple[float, float]] = [start, goal]
    ordered_obstacles = sorted(
        obstacles,
        key=lambda o: (
            str(o.get("id", "")),
            float(o["x"]),
            float(o["y"]),
            float(o["radius"]),
        ),
    )
    for obstacle in ordered_obstacles:
        cx = float(obstacle["x"])
        cy = float(obstacle["y"])
        r_collision = float(obstacle["radius"]) + float(obstacle["padding"])
        if r_collision <= 1e-9:
            continue
        # Ring radius chosen so adjacent ring chords stay outside the padded
        # collision circle (polygon circumscribes the inflated circle).
        r_ring = r_collision / max(1e-6, cos_half) + 1.5
        for idx in range(n_ring):
            ang = (2.0 * math.pi * idx) / float(n_ring)
            px = clamp(cx + math.cos(ang) * r_ring, 0.5, map_size - 0.5)
            py = clamp(cy + math.sin(ang) * r_ring, 0.5, map_size - 0.5)
            nodes.append((px, py))

    node_count = len(nodes)
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(node_count)]
    for i in range(node_count):
        for j in range(i + 1, node_count):
            p = nodes[i]
            q = nodes[j]
            if not _segment_clear_of_obstacles(
                p[0],
                p[1],
                q[0],
                q[1],
                obstacles,
                endpoint_indices=(i, j),
            ):
                continue
            length = distance(p[0], p[1], q[0], q[1])
            adjacency[i].append((j, length))
            adjacency[j].append((i, length))

    best_dist = [float("inf")] * node_count
    prev: list[int | None] = [None] * node_count
    best_dist[0] = 0.0
    heap: list[tuple[float, int]] = [(0.0, 0)]
    visited = [False] * node_count
    while heap:
        cur_dist, idx = heapq.heappop(heap)
        if visited[idx]:
            continue
        visited[idx] = True
        if idx == 1:
            break
        for nxt, edge_len in adjacency[idx]:
            if visited[nxt]:
                continue
            cand = cur_dist + edge_len
            if cand < best_dist[nxt] - 1e-12:
                best_dist[nxt] = cand
                prev[nxt] = idx
                heapq.heappush(heap, (cand, nxt))
    if not math.isfinite(best_dist[1]):
        return None
    path_indices: list[int] = []
    cur: int | None = 1
    while cur is not None and cur != 0:
        path_indices.append(cur)
        cur = prev[cur]
    if cur != 0:
        return None
    path_indices.reverse()
    return [nodes[idx] for idx in path_indices]


def _wind_mag(predictor: WorldPredictor, tick: int) -> float:
    wind = predictor.wind_at(tick)
    return math.hypot(
        float(wind.get("vx", 0.0)), float(wind.get("vy", 0.0))
    )


class MotionPlanner:
    """Storm-aware, NFZ-forward route planner and candidate action expander."""

    def __init__(self, config: MotionConfig | None = None) -> None:
        self.config = config or MotionConfig()
        self._routes: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ route cache
    def reset(self, drone_id: str | None = None) -> None:
        """Clear persistent route state (all drones or one drone)."""
        if drone_id is None:
            self._routes.clear()
        else:
            self._routes.pop(drone_id, None)

    def _hazard_signature(
        self, predictor: WorldPredictor, tick: int
    ) -> tuple[Any, ...]:
        nfzs = tuple(
            sorted(
                (
                    str(z.get("id", "")),
                    round(float(z.get("x", 0.0)), 3),
                    round(float(z.get("y", 0.0)), 3),
                    round(float(z.get("radius", 0.0)), 3),
                    int(z.get("start_tick", 0)),
                    int(z.get("end_tick", 0)),
                    str(z.get("status", "")),
                )
                for z in predictor.visible_nfzs_at(tick)
            )
        )
        storms = tuple(
            sorted(
                (
                    str(s.get("id", "")),
                    str(s.get("surge_status", "")),
                    round(float(s.get("radius", 0.0)), 2),
                    round(float(s.get("target_radius", 0.0)), 2),
                )
                for s in predictor.storms_at(tick)
            )
        )
        return (nfzs, storms)

    # ------------------------------------------------------------------ route construction
    def _candidate_cost(
        self, result: dict[str, Any], max_battery: float
    ) -> float:
        cfg = self.config
        max_batt = max(1e-9, float(max_battery))
        reserve_ratio = clamp(float(result.get("final_battery", 0.0)) / max_batt, 0.0, 1.0)
        reserve_risk = max(0.0, 1.0 - reserve_ratio)
        return (
            float(result.get("ticks", 0)) * float(cfg.route_time_weight)
            + float(result.get("battery_used", 0.0))
            * float(cfg.route_energy_weight)
            + reserve_risk * float(cfg.route_reserve_weight)
        )

    def _simulate_path(
        self,
        drone: dict[str, Any],
        waypoints: Sequence[tuple[float, float]],
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        max_ticks: int | None,
        stop_radius: float,
        reserve_margin: float,
        reserve_energy_factor: float | None = None,
    ) -> dict[str, Any]:
        available_ticks = max(1, int(predictor.max_ticks) - int(tick))
        route_max = (
            available_ticks
            if max_ticks is None
            else max(1, min(int(max_ticks), available_ticks))
        )
        cap = min(route_max, int(self.config.max_route_ticks))
        energy_factor = (
            float(self.config.reserve_energy_factor)
            if reserve_energy_factor is None
            else float(reserve_energy_factor)
        )
        return simulate_route(
            drone,
            waypoints,
            predictor=predictor,
            start_tick=tick,
            max_ticks=max(1, cap),
            stop_radius=float(stop_radius),
            waypoint_tolerance=max(float(stop_radius), 8.0),
            payload_weight=None,
            require_reserve=True,
            reserve_margin=float(reserve_margin),
            reserve_energy_factor=energy_factor,
            reserve_every_tick=True,
            reserve_sample_count=int(self.config.reserve_sample_count),
        )

    def _build_plan(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        max_ticks: int | None = None,
        stop_radius: float | None = None,
        reserve_margin: float | None = None,
        reserve_energy_factor: float | None = None,
    ) -> dict[str, Any] | None:
        cfg = self.config
        map_size = float(state.get("map_size", predictor.map_size))
        start = (float(drone["x"]), float(drone["y"]))
        goal = (
            clamp(float(target_x), 0.0, map_size),
            clamp(float(target_y), 0.0, map_size),
        )
        stop_r = float(cfg.route_stop_radius if stop_radius is None else stop_radius)
        margin = float(cfg.reserve_margin if reserve_margin is None else reserve_margin)
        energy_factor = float(
            cfg.reserve_energy_factor
            if reserve_energy_factor is None
            else reserve_energy_factor
        )
        max_batt = max(
            1e-9,
            float(
                drone.get(
                    "max_battery",
                    DRONE_SPECS[drone["drone_class"]]["max_battery"],
                )
            ),
        )
        hard_zones = predictor.visible_nfzs_at(tick)
        hard_obstacles = [
            _circle_obstacle(zone, cfg.nfz_padding, "nfz")
            for zone in hard_zones
        ]
        storm_list = predictor.storms_at(tick)
        ring_vertices = max(8, int(cfg.detour_ring_points))

        candidate_specs: list[dict[str, Any]] = []
        if hard_obstacles:
            direct_clear = _segment_clear_of_obstacles(
                start[0],
                start[1],
                goal[0],
                goal[1],
                hard_obstacles,
            )
        else:
            direct_clear = True
        if direct_clear:
            candidate_specs.append(
                {
                    "name": "direct",
                    "waypoints": [goal],
                    "nfz_detour": False,
                }
            )
        elif hard_obstacles:
            path = _visibility_graph_path(
                start,
                goal,
                hard_obstacles,
                map_size,
                ring_vertices,
                direct_ok=False,
            )
            if path:
                candidate_specs.append(
                    {
                        "name": "nfz_detour",
                        "waypoints": path,
                        "nfz_detour": True,
                    }
                )
        if not candidate_specs:
            # Start may be inside an inflated NFZ padding ring; add escape path.
            candidate_specs.append(
                {
                    "name": "direct",
                    "waypoints": [goal],
                    "nfz_detour": False,
                }
            )

        evaluated: list[dict[str, Any]] = []

        def _evaluate_spec(
            spec: dict[str, Any], max_candidates: int
        ) -> dict[str, Any] | None:
            if len(evaluated) >= max_candidates:
                return None
            waypoints = list(spec["waypoints"])
            result = self._simulate_path(
                drone,
                waypoints,
                state,
                predictor,
                tick,
                max_ticks=max_ticks,
                stop_radius=stop_r,
                reserve_margin=margin,
                reserve_energy_factor=energy_factor,
            )
            cost = self._candidate_cost(result, max_batt)
            spec_out = {
                **spec,
                "waypoints": waypoints,
                "result": result,
                "cost": float(cost),
            }
            evaluated.append(spec_out)
            return spec_out

        base_specs = list(candidate_specs)
        for spec in base_specs:
            _evaluate_spec(spec, int(cfg.max_route_candidates))
        feasible = [item for item in evaluated if item["result"]["feasible"]]
        if feasible:
            feasible.sort(
                key=lambda item: (
                    round(float(item["cost"]), 9),
                    int(item["result"]["ticks"]),
                    round(float(item["result"]["battery_used"]), 9),
                    str(item["name"]),
                    tuple(
                        (round(wp[0], 3), round(wp[1], 3))
                        for wp in item["waypoints"]
                    ),
                )
            )
            best_so_far = feasible[0]
            needs_storm_detour = (
                int(best_so_far["result"].get("storm_ticks", 0)) > 0
            )
        else:
            needs_storm_detour = True

        if storm_list and needs_storm_detour and len(evaluated) < int(cfg.max_route_candidates):
            storm_obstacles = _storm_obstacles(storm_list, cfg.storm_padding)
            combined = list(hard_obstacles) + storm_obstacles
            detour_path = _visibility_graph_path(
                start,
                goal,
                combined,
                map_size,
                ring_vertices,
                direct_ok=False,
            )
            if detour_path:
                duplicate = any(
                    len(item["waypoints"]) == len(detour_path)
                    and all(
                        distance(a[0], a[1], b[0], b[1]) <= 1e-6
                        for a, b in zip(item["waypoints"], detour_path)
                    )
                    for item in evaluated
                )
                if not duplicate:
                    _evaluate_spec(
                        {
                            "name": "storm_detour",
                            "waypoints": detour_path,
                            "nfz_detour": bool(
                                hard_obstacles
                                and not direct_clear
                                and any(
                                    segment_intersects_circle(
                                        start[0],
                                        start[1],
                                        goal[0],
                                        goal[1],
                                        float(obs["x"]),
                                        float(obs["y"]),
                                        float(obs["radius"])
                                        + float(obs["padding"]),
                                    )
                                    for obs in hard_obstacles
                                )
                            ),
                        },
                        int(cfg.max_route_candidates),
                    )
        feasible = [item for item in evaluated if item["result"]["feasible"]]
        if not feasible:
            return None
        feasible.sort(
            key=lambda item: (
                round(float(item["cost"]), 9),
                int(item["result"]["ticks"]),
                round(float(item["result"]["battery_used"]), 9),
                str(item["name"]),
                tuple(
                    (round(wp[0], 3), round(wp[1], 3))
                    for wp in item["waypoints"]
                ),
            )
        )
        chosen = feasible[0]
        waypoints = list(chosen["waypoints"])
        total_path_length = distance(start[0], start[1], waypoints[0][0], waypoints[0][1])
        for idx in range(len(waypoints) - 1):
            total_path_length += distance(
                waypoints[idx][0],
                waypoints[idx][1],
                waypoints[idx + 1][0],
                waypoints[idx + 1][1],
            )
        tangent_side = 0.0
        if chosen.get("nfz_detour") and waypoints:
            dx = goal[0] - start[0]
            dy = goal[1] - start[1]
            vx = waypoints[0][0] - start[0]
            vy = waypoints[0][1] - start[1]
            cross = dx * vy - dy * vx
            if abs(cross) > 1e-6:
                tangent_side = 1.0 if cross > 0.0 else -1.0
        return {
            "waypoints": waypoints,
            "route_name": str(chosen["name"]),
            "cost": float(chosen["cost"]),
            "nfz_detour_active": bool(chosen.get("nfz_detour", False)),
            "nfz_tangent_side": float(tangent_side),
            "start": start,
            "target": goal,
            "planned_tick": int(tick),
            "stop_radius": stop_r,
            "reserve_margin": margin,
            "total_path_length": float(max(1e-9, total_path_length)),
            "waypoint_index": 0,
            "route_progress_frac": 0.0,
            "route_forward_progress_frac": 0.0,
            "result": chosen["result"],
            "result_summary": {
                k: chosen["result"][k]
                for k in (
                    "feasible",
                    "reached",
                    "ticks",
                    "battery_used",
                    "final_battery",
                    "storm_ticks",
                    "nfz_hits",
                    "crashed",
                    "reserve_failed",
                    "reserve_failed_tick",
                    "safe_pad_reachable",
                    "safe_pad_id",
                    "alternate_pad_reachable",
                    "reachable_safe_pads",
                    "min_reserve_margin",
                    "min_reachable_pad_count",
                )
                if k in chosen["result"]
            },
        }

    def _get_route(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        use_cache: bool = True,
        force_replan: bool = False,
        max_ticks: int | None = None,
        stop_radius: float | None = None,
        reserve_margin: float | None = None,
    ) -> dict[str, Any] | None:
        cfg = self.config
        map_size = float(state.get("map_size", predictor.map_size))
        target = (
            clamp(float(target_x), 0.0, map_size),
            clamp(float(target_y), 0.0, map_size),
        )
        drone_id = str(drone.get("id", "drone"))
        signature = self._hazard_signature(predictor, tick)
        stop_r = float(cfg.route_stop_radius if stop_radius is None else stop_radius)
        cached = self._routes.get(drone_id)
        if (
            use_cache
            and not force_replan
            and cached is not None
            and distance(
                target[0], target[1], cached["target"][0], cached["target"][1]
            )
            <= float(cfg.route_target_tolerance)
            and cached.get("hazard_signature") == signature
            and int(tick) - int(cached.get("planned_tick", 0))
            < int(cfg.replan_interval_ticks)
            and abs(float(cached.get("stop_radius", stop_r)) - stop_r) <= 1e-6
        ):
            self._update_route_progress(cached, drone)
            return cached
        plan = self._build_plan(
            drone,
            target[0],
            target[1],
            state,
            predictor,
            tick,
            max_ticks=max_ticks,
            stop_radius=stop_r,
            reserve_margin=reserve_margin,
        )
        if plan is None:
            if drone_id in self._routes:
                self._routes.pop(drone_id, None)
            return None
        plan["drone_id"] = drone_id
        plan["target"] = target
        plan["hazard_signature"] = signature
        self._update_route_progress(plan, drone)
        if use_cache:
            self._routes[drone_id] = plan
        return plan

    def _update_route_progress(
        self, route: dict[str, Any], drone: dict[str, Any]
    ) -> None:
        waypoints = route.get("waypoints") or []
        if not waypoints:
            route["route_progress_frac"] = 1.0
            route["route_forward_progress_frac"] = 1.0
            return
        idx = int(route.get("waypoint_index", 0))
        tol = max(float(route.get("stop_radius", 8.0)), 8.0)
        x = float(drone["x"])
        y = float(drone["y"])
        while idx < len(waypoints) - 1 and distance(
            x, y, waypoints[idx][0], waypoints[idx][1]
        ) <= tol:
            idx += 1
        route["waypoint_index"] = idx
        remaining = distance(
            x, y, waypoints[idx][0], waypoints[idx][1]
        )
        for pos in range(idx, len(waypoints) - 1):
            remaining += distance(
                waypoints[pos][0],
                waypoints[pos][1],
                waypoints[pos + 1][0],
                waypoints[pos + 1][1],
            )
        total = max(1e-9, float(route.get("total_path_length", 1.0)))
        route["route_progress_frac"] = clamp(1.0 - remaining / total, 0.0, 1.0)
        sx, sy = route.get("start", (x, y))
        tx, ty = route.get("target", (x, y))
        dx = tx - sx
        dy = ty - sy
        denom = dx * dx + dy * dy
        if denom <= 1e-9:
            forward = 1.0
        else:
            forward = ((x - sx) * dx + (y - sy) * dy) / denom
        route["route_forward_progress_frac"] = clamp(forward, 0.0, 1.0)

    def _current_waypoint(
        self, route: dict[str, Any], drone: dict[str, Any]
    ) -> tuple[float, float] | None:
        waypoints = route.get("waypoints") or []
        if not waypoints:
            return None
        self._update_route_progress(route, drone)
        idx = int(route.get("waypoint_index", 0))
        if idx >= len(waypoints):
            return None
        wx, wy = waypoints[idx]
        if idx == len(waypoints) - 1 and distance(
            float(drone["x"]),
            float(drone["y"]),
            float(wx),
            float(wy),
        ) <= float(route.get("stop_radius", 8.0)):
            return None
        return float(wx), float(wy)

    # ------------------------------------------------------------------ local one-step planning
    def _one_step_toward(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        debug_label: str = "move",
    ) -> dict[str, Any] | None:
        cfg = self.config
        map_size = float(state.get("map_size", predictor.map_size))
        x = float(drone["x"])
        y = float(drone["y"])
        wind = predictor.wind_at(tick)
        drift_x = WIND_DRIFT_FACTOR * float(wind.get("vx", 0.0))
        drift_y = WIND_DRIFT_FACTOR * float(wind.get("vy", 0.0))
        aim_direct = _wind_compensated_aim(
            drone, target_x, target_y, tick, predictor, map_size
        )
        specs: list[tuple[float, float]] = [
            aim_direct,
            (
                clamp(float(target_x), 0.0, map_size),
                clamp(float(target_y), 0.0, map_size),
            ),
            (
                clamp(float(target_x) - drift_x, 0.0, map_size),
                clamp(float(target_y) - drift_y, 0.0, map_size),
            ),
        ]
        visible_nfzs = predictor.visible_nfzs_at(tick)
        best: tuple[float, int, dict[str, Any], dict[str, Any]] | None = None
        for cand_idx, (wx, wy) in enumerate(specs):
            pred = predictor.predict_move(drone, wx, wy, tick=tick)
            if pred["crashed"]:
                continue
            min_battery = (
                cfg.dock_battery_margin
                if pred.get("at_hub", False)
                else cfg.battery_margin
            )
            if pred["battery"] + 1e-9 < min_battery:
                continue
            end_x = float(pred["x"])
            end_y = float(pred["y"])
            nfz_ok = True
            for zone in visible_nfzs:
                zx = float(zone["x"])
                zy = float(zone["y"])
                zr = max(0.0, float(zone["radius"]))
                start_dist = distance(x, y, zx, zy)
                end_dist = distance(end_x, end_y, zx, zy)
                start_in = start_dist <= zr
                end_in = end_dist <= zr
                if start_in:
                    if end_in and end_dist <= start_dist + 0.1:
                        nfz_ok = False
                        break
                else:
                    if end_in or segment_intersects_circle(
                        x, y, end_x, end_y, zx, zy, zr
                    ):
                        nfz_ok = False
                        break
            if not nfz_ok:
                continue
            dist_after = distance(end_x, end_y, target_x, target_y)
            storm_soft = 0.0
            score = dist_after + 0.01 * float(pred["drain"]) + storm_soft
            key = (score, cand_idx)
            if best is None or key < (best[0], best[1]):
                best = (score, cand_idx, {"x": wx, "y": wy, "pred": pred}, pred)
        if best is None:
            return None
        chosen = best[2]
        action = make_move_action(
            drone["id"],
            chosen["x"],
            chosen["y"],
            debug_label=debug_label,
        )
        action["_prediction"] = chosen["pred"]
        return action

    # ------------------------------------------------------------------ safe-pad fallback
    def _emergency_safe_pad_move(
        self,
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        debug_label: str = "divert_safe_pad",
    ) -> dict[str, Any] | None:
        cfg = self.config
        map_size = float(state.get("map_size", predictor.map_size))
        hubs = predictor.hubs
        if not hubs:
            return None
        x = float(drone["x"])
        y = float(drone["y"])
        best: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        wind = predictor.wind_at(tick)
        drift_x = WIND_DRIFT_FACTOR * float(wind.get("vx", 0.0))
        drift_y = WIND_DRIFT_FACTOR * float(wind.get("vy", 0.0))
        visible_zones = predictor.visible_nfzs_at(tick)
        for hub in sorted(hubs, key=lambda h: (str(h.get("id", "")),)):
            hx = float(hub["x"])
            hy = float(hub["y"])
            covering_zones = [
                z
                for z in visible_zones
                if distance(hx, hy, float(z["x"]), float(z["y"]))
                <= max(0.0, float(z["radius"]))
            ]
            warning_emergency = False
            if covering_zones:
                # Normally visible NFZ pads (warning + active) are hard-avoided.
                # Emergency exception: if no safe pad is reachable, the only way
                # to avoid a crash is to dock at a hub in a WARNING zone before
                # the zone becomes active; being docked is NFZ-safe in engine.
                if any(
                    str(z.get("status", "ACTIVE")).upper() != "WARNING"
                    for z in covering_zones
                ):
                    continue
                earliest_start = min(
                    int(z.get("start_tick", tick + 1))
                    for z in covering_zones
                )
                est = estimate_direct_route(
                    drone,
                    hx,
                    hy,
                    tick=tick,
                    predictor=predictor,
                )
                if int(est["end_tick"]) >= earliest_start:
                    continue
                if (
                    float(est["energy"]) + cfg.dock_battery_margin
                    > float(drone.get("battery", 0.0)) + 1e-9
                ):
                    continue
                warning_emergency = True
            aims = [
                (hx, hy),
                _wind_compensated_aim(drone, hx, hy, tick, predictor, map_size),
                (
                    clamp(hx - drift_x, 0.0, map_size),
                    clamp(hy - drift_y, 0.0, map_size),
                ),
            ]
            for wx, wy in aims:
                pred = predictor.predict_move(drone, wx, wy, tick=tick)
                if pred["crashed"]:
                    continue
                min_battery = (
                    cfg.dock_battery_margin
                    if pred.get("at_hub", False)
                    else cfg.battery_margin
                )
                if pred["battery"] + 1e-9 < min_battery:
                    continue
                if pred.get("nfz_hit", False):
                    # Allow only outward escape if already inside active NFZ.
                    if not in_nfz(
                        x, y, predictor.active_nfzs_at(tick)
                    ):
                        continue
                sim_after = dict(drone)
                sim_after["x"] = float(pred["x"])
                sim_after["y"] = float(pred["y"])
                sim_after["battery"] = float(pred["battery"])
                pads = evaluate_safe_pads(
                    sim_after,
                    tick=min(int(tick) + 1, max(1, predictor.max_ticks) - 1),
                    predictor=predictor,
                    reserve_margin=cfg.reserve_margin,
                    sample_count=cfg.reserve_sample_count,
                )
                best_pad = pads.get("best")
                reserve_margin = (
                    float(best_pad["reserve_margin"])
                    if best_pad is not None
                    else -1e9
                )
                dist_hub = distance(
                    float(pred["x"]), float(pred["y"]), hx, hy
                )
                if warning_emergency:
                    reserve_stage = 1
                else:
                    reserve_stage = (
                        0 if pads.get("reserve_feasible", False) else 2
                    )
                key = (
                    reserve_stage,
                    -reserve_margin,
                    dist_hub,
                    str(hub.get("id", "")),
                )
                if best is None or key < best[0]:
                    action = make_move_action(
                        drone["id"],
                        wx,
                        wy,
                        debug_label=debug_label,
                    )
                    action["_prediction"] = pred
                    best = (key, action)
        return best[1] if best is not None else None

    def _fallback_safe_pad(
        self,
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        debug_label: str = "divert_safe_pad",
        reserve_margin: float | None = None,
    ) -> dict[str, Any] | None:
        if drone.get("crashed", False):
            return None
        pads = evaluate_safe_pads(
            drone,
            tick=tick,
            predictor=predictor,
            reserve_margin=(
                self.config.reserve_margin
                if reserve_margin is None
                else reserve_margin
            ),
            sample_count=self.config.reserve_sample_count,
        )
        # If already safely docked at a viable pad, stay docked instead of
        # burning battery chasing another pad.
        docked = find_dock_hub(
            float(drone["x"]), float(drone["y"]), predictor.hubs
        )
        if docked is not None:
            docked_id = str(docked.get("id", ""))
            if any(
                opt.get("hub_id") == docked_id and opt.get("reachable", False)
                for opt in pads.get("options", [])
            ):
                return None
        reachable_ids = set(pads.get("reachable_ids", []))
        hubs = list(predictor.hubs)
        hubs.sort(
            key=lambda h: (
                0 if str(h.get("id", "")) in reachable_ids else 1,
                distance(
                    float(drone["x"]),
                    float(drone["y"]),
                    float(h["x"]),
                    float(h["y"]),
                ),
                str(h.get("id", "")),
            )
        )
        # Prefer a fully feasible route to the best safe pad; then emergency
        # one-step continuation toward the best remaining pad.
        for hub in hubs:
            plan = self._build_plan(
                drone,
                float(hub["x"]),
                float(hub["y"]),
                state,
                predictor,
                tick,
                stop_radius=self.config.route_stop_radius,
                reserve_margin=reserve_margin,
            )
            if plan is None:
                continue
            plan["drone_id"] = str(drone.get("id", "drone"))
            plan["hazard_signature"] = self._hazard_signature(
                predictor, tick
            )
            self._update_route_progress(plan, drone)
            waypoint = self._current_waypoint(plan, drone)
            if waypoint is None:
                continue
            action = self._one_step_toward(
                drone,
                waypoint[0],
                waypoint[1],
                state,
                predictor,
                tick,
                debug_label=debug_label,
            )
            if action is not None:
                plan["waypoint_index"] = plan.get("waypoint_index", 0)
                self._routes[str(drone.get("id", "drone"))] = plan
                return action
        return self._emergency_safe_pad_move(
            drone,
            state,
            predictor,
            tick,
            debug_label=debug_label,
        )

    def _fallback_safe_pad_waypoints(
        self,
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        tick: int,
        *,
        reserve_margin: float | None = None,
    ) -> list[tuple[float, float]] | None:
        pad_routes: list[dict[str, Any]] = []
        for hub in sorted(
            predictor.hubs, key=lambda h: (str(h.get("id", "")),)
        ):
            plan = self._build_plan(
                drone,
                float(hub["x"]),
                float(hub["y"]),
                state,
                predictor,
                tick,
                stop_radius=self.config.route_stop_radius,
                reserve_margin=reserve_margin,
            )
            if plan is not None:
                pad_routes.append(plan)
        if not pad_routes:
            return None
        pad_routes.sort(
            key=lambda p: (
                round(float(p["cost"]), 9),
                str(p["target"]),
                tuple(
                    (round(w[0], 3), round(w[1], 3))
                    for w in p["waypoints"]
                ),
            )
        )
        return list(pad_routes[0]["waypoints"])

    # ------------------------------------------------------------------ public move selection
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
        """Choose the next safe one-tick MOVE along the planned v2 route."""
        t = int(state.get("tick", predictor.tick)) if tick is None else int(tick)
        map_size = float(state.get("map_size", predictor.map_size))
        target_x = clamp(float(target_x), 0.0, map_size)
        target_y = clamp(float(target_y), 0.0, map_size)
        if drone.get("crashed", False):
            return None
        route = self._get_route(
            drone,
            target_x,
            target_y,
            state,
            predictor,
            t,
            use_cache=True,
        )
        if route is None:
            return self._fallback_safe_pad(
                drone,
                state,
                predictor,
                t,
                debug_label="divert_safe_pad",
            )
        waypoint = self._current_waypoint(route, drone)
        if waypoint is None:
            return None
        action = self._one_step_toward(
            drone,
            waypoint[0],
            waypoint[1],
            state,
            predictor,
            t,
            debug_label=debug_label,
        )
        if action is not None:
            return action
        # Route waypoint might be blocked locally; force one forward replan
        # from the current position before falling back to a safe pad.
        route2 = self._get_route(
            drone,
            target_x,
            target_y,
            state,
            predictor,
            t,
            use_cache=True,
            force_replan=True,
        )
        if route2 is not None:
            waypoint = self._current_waypoint(route2, drone)
            if waypoint is not None:
                action = self._one_step_toward(
                    drone,
                    waypoint[0],
                    waypoint[1],
                    state,
                    predictor,
                    t,
                    debug_label=debug_label,
                )
                if action is not None:
                    return action
        return self._fallback_safe_pad(
            drone,
            state,
            predictor,
            t,
            debug_label="divert_safe_pad",
        )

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

    # ------------------------------------------------------------------ public route evaluation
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
        reserve_margin: float | None = None,
        reserve_energy_factor: float | None = None,
    ) -> dict[str, Any]:
        """Simulate a mission-aware multi-tick route and report feasibility."""
        t = (
            int(state.get("tick", predictor.tick))
            if start_tick is None
            else int(start_tick)
        )
        margin = float(
            self.config.reserve_margin
            if reserve_margin is None
            else reserve_margin
        )
        energy_factor = float(
            self.config.reserve_energy_factor
            if reserve_energy_factor is None
            else reserve_energy_factor
        )
        plan = self._build_plan(
            drone,
            target_x,
            target_y,
            state,
            predictor,
            t,
            max_ticks=max_ticks,
            stop_radius=stop_radius,
            reserve_margin=margin,
            reserve_energy_factor=energy_factor,
        )
        if plan is not None:
            waypoints = list(plan["waypoints"])
            route_name = str(plan["route_name"])
            nfz_detour_active = bool(plan["nfz_detour_active"])
            nfz_tangent_side = float(plan["nfz_tangent_side"])
            cost = float(plan["cost"])
            planned_result = plan.get("result")
        else:
            waypoints = [
                (
                    clamp(float(target_x), 0.0, float(state.get("map_size", 1000.0))),
                    clamp(float(target_y), 0.0, float(state.get("map_size", 1000.0))),
                )
            ]
            route_name = "infeasible_direct"
            nfz_detour_active = False
            nfz_tangent_side = 0.0
            cost = float("inf")
            planned_result = None
        if isinstance(planned_result, dict):
            result = dict(planned_result)
        else:
            result = self._simulate_path(
                drone,
                waypoints,
                state,
                predictor,
                t,
                max_ticks=max_ticks,
                stop_radius=float(stop_radius),
                reserve_margin=margin,
                reserve_energy_factor=energy_factor,
            )
        result["route_name"] = route_name
        result["route_cost"] = cost
        result["nfz_detour_active"] = nfz_detour_active
        result["nfz_tangent_side"] = nfz_tangent_side
        return result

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
        """Pick the best charging hub, preferring safe/reachable powered pads."""
        t = int(state.get("tick", predictor.tick)) if tick is None else int(tick)
        options: list[dict[str, Any]] = []
        for hub in predictor.hubs:
            hub_id = str(hub["id"])
            if reservations is not None:
                if reservations.pads_remaining(hub_id, state) <= 0:
                    continue
            hx = float(hub["x"])
            hy = float(hub["y"])
            dist = distance(float(drone["x"]), float(drone["y"]), hx, hy)
            if dist <= HUB_DOCK_RADIUS:
                estimate = {
                    "eta": 0,
                    "energy": 0.0,
                    "storm_exposure_frac": 0.0,
                    "nfz_blocked": False,
                }
            else:
                estimate = estimate_direct_route(
                    drone,
                    hx,
                    hy,
                    tick=t,
                    predictor=predictor,
                    sample_count=self.config.reserve_sample_count,
                )
            eta = max(1, int(estimate["eta"])) if dist > HUB_DOCK_RADIUS else 0
            arrival_tick = min(
                max(1, int(predictor.max_ticks)) - 1, t + eta
            )
            power = predictor.hub_power_at(hub_id, arrival_tick)
            storm_covered = in_storm(
                hx, hy, predictor.storms_at(arrival_tick)
            )
            nfz_blocked = bool(estimate.get("nfz_blocked", False))
            reserve_feasible = (
                float(drone.get("battery", 0.0))
                >= float(estimate["energy"]) + self.config.reserve_margin
            )
            options.append(
                {
                    "hub_id": hub_id,
                    "x": hx,
                    "y": hy,
                    "eta": eta,
                    "distance": dist,
                    "power_status_at_arrival": str(
                        power.get("power_status", "ONLINE")
                    ),
                    "charge_pads": int(hub.get("charge_pads", 0)),
                    "storm_covered": bool(storm_covered),
                    "nfz_blocked": nfz_blocked,
                    "reserve_feasible": bool(reserve_feasible),
                    "energy": float(estimate["energy"]),
                }
            )
        if not options:
            return None
        powered = [
            opt
            for opt in options
            if opt["power_status_at_arrival"] != "OUTAGE"
        ]
        pool = powered if powered else options
        pool.sort(
            key=lambda opt: (
                0 if opt["reserve_feasible"] else 1,
                0 if not opt["nfz_blocked"] else 1,
                0 if not opt["storm_covered"] else 1,
                round(float(opt["distance"]), 6),
                str(opt["hub_id"]),
            )
        )
        return pool[0]

    # ------------------------------------------------------------------ WP-19 metadata hooks
    def route_metadata(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        state: dict[str, Any],
        predictor: WorldPredictor,
        *,
        tick: int | None = None,
        allow_plan: bool = False,
    ) -> dict[str, float]:
        """Return WP-19 route-metadata hooks for a candidate target."""
        t = int(state.get("tick", predictor.tick)) if tick is None else int(tick)
        drone_id = str(drone.get("id", "drone"))
        cached = self._routes.get(drone_id)
        if cached is not None and distance(
            float(target_x),
            float(target_y),
            cached["target"][0],
            cached["target"][1],
        ) <= float(self.config.route_target_tolerance):
            self._update_route_progress(cached, drone)
            return {
                "route_progress_frac": float(
                    cached.get("route_progress_frac", 0.0)
                ),
                "nfz_detour_active": 1.0
                if cached.get("nfz_detour_active", False)
                else 0.0,
                "nfz_tangent_side": float(
                    cached.get("nfz_tangent_side", 0.0)
                ),
                "route_forward_progress_frac": float(
                    cached.get("route_forward_progress_frac", 0.0)
                ),
            }
        if allow_plan:
            plan = self._get_route(
                drone,
                target_x,
                target_y,
                state,
                predictor,
                t,
                use_cache=True,
            )
            if plan is not None:
                return {
                    "route_progress_frac": float(
                        plan.get("route_progress_frac", 0.0)
                    ),
                    "nfz_detour_active": 1.0
                    if plan.get("nfz_detour_active", False)
                    else 0.0,
                    "nfz_tangent_side": float(
                        plan.get("nfz_tangent_side", 0.0)
                    ),
                    "route_forward_progress_frac": float(
                        plan.get("route_forward_progress_frac", 0.0)
                    ),
                }
        # Lightweight direct-segment NFZ context before planning.
        map_size = float(state.get("map_size", predictor.map_size))
        sx = float(drone["x"])
        sy = float(drone["y"])
        tx = clamp(float(target_x), 0.0, map_size)
        ty = clamp(float(target_y), 0.0, map_size)
        dx = tx - sx
        dy = ty - sy
        detour_active = 0.0
        side = 0.0
        blocking_side: float | None = None
        for zone in predictor.visible_nfzs_at(t):
            zx = float(zone["x"])
            zy = float(zone["y"])
            zr = max(0.0, float(zone["radius"]))
            if segment_intersects_circle(sx, sy, tx, ty, zx, zy, zr):
                detour_active = 1.0
                cross = dx * (zy - sy) - dy * (zx - sx)
                zone_side = 1.0 if cross >= 0.0 else -1.0
                if blocking_side is None:
                    blocking_side = zone_side
                else:
                    blocking_side = blocking_side + zone_side
        if blocking_side is not None and abs(blocking_side) > 1e-9:
            side = 1.0 if blocking_side > 0.0 else -1.0
        return {
            "route_progress_frac": 0.0,
            "nfz_detour_active": detour_active,
            "nfz_tangent_side": side,
            "route_forward_progress_frac": 0.0,
        }

    def annotate_candidate_metadata(
        self,
        candidates: Sequence[Candidate],
        drone: dict[str, Any],
        state: dict[str, Any],
        predictor: WorldPredictor,
        task: Any | None = None,
    ) -> None:
        """Populate route metadata hooks on MOVE candidate metadata."""
        if not candidates:
            return
        t = int(state.get("tick", predictor.tick))
        planning_done = False
        for candidate in candidates:
            action = candidate.action if isinstance(candidate.action, dict) else {}
            if str(action.get("type", "")).upper() != "MOVE":
                continue
            point = candidate.target_point
            if point is not None:
                tx, ty = float(point[0]), float(point[1])
            else:
                tx = float(action.get("x", drone.get("x", 0.0)))
                ty = float(action.get("y", drone.get("y", 0.0)))
            allow_plan = False
            if (
                task is not None
                and not planning_done
                and candidate_matches_task(candidate, task)
            ):
                allow_plan = True
                planning_done = True
            meta = self.route_metadata(
                drone,
                tx,
                ty,
                state,
                predictor,
                tick=t,
                allow_plan=allow_plan,
            )
            if isinstance(candidate.metadata, dict):
                candidate.metadata.update(meta)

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
        # Intended route infeasible: plan_move already attempted the best safe
        # reachable pad continuation/divert. Never emit the raw unsafe MOVE
        # toward an infeasible target; stay safe (docked/IDLE) as last resort.
        return make_idle_action(candidate.drone_id, "fallback")
