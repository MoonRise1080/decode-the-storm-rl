"""Deterministic feature extraction for the NumPy policy/value network.

Architecture role:
- `extract_global_features(state)` -> fixed-size global state vector.
- `extract_drone_features(state, drone)` -> fixed-size per-drone vector.
- `extract_candidate_features(state, drone, candidate, task)` -> fixed-size
  per-candidate vector (includes optional scheduler task context).
- `extract_decision_features(...)` bundles global, drone, variable-count
  candidate matrix, and boolean mask into `DecisionFeatures`.

Schema v2 (`FEATURE_VERSION = 3`) appends V2 feature blocks after the v1 layout:
- Storm/surge expected route exposure, storm-over-hub/pad coverage, surge
  growth, and clearance from hubs/drones/routes.
- Safe/alternate-pad reachability and conservative reserve margins from
  state-only direct-route energy estimates.
- NFZ route blocking (active vs warning), warning activation timing, forward
  progress/detour metadata hooks (`route_progress_frac`, `nfz_detour_active`,
  `nfz_tangent_side`, `route_forward_progress_frac`).
- Recon post-scan pickup feasibility/payload-fit context and heavy order/role
  payload-fit signals.
All new values are bounded and deterministic; metadata hooks default to zero
until planner/scheduler v2 (WP-20/21) populates them. All normalization uses
fixed scales (map size, max ticks, fleet/hub/order caps) or bounded ratios, so
feature dimensions and scales do not depend on map size or order counts.
Runtime dependencies: Python stdlib + NumPy + `skyfleet.helpers`.
Never reads scenario JSON files; uses only `config`/`state` derived objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from skyfleet.helpers import (
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    distance,
    segment_intersects_circle,
)

from .forward_model import freshness_at
from .types import Candidate, TaskAssignment
from .utils import clamp, clamp01, find_dock_hub

FEATURE_VERSION = 3
FEATURE_SCHEMA = "v2"

DRONE_CLASSES = ("SCOUT", "RUNNER", "HEAVY")
PRIORITY_WEIGHTS = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}
CANDIDATE_KINDS = (
    "deliver",
    "load",
    "pickup",
    "unload",
    "charge",
    "scan",
    "evade",
    "reposition",
    "idle",
)
ACTION_TYPES = ("MOVE", "LOAD", "UNLOAD", "DELIVER", "CHARGE", "IDLE")

# Fixed normalization constants (independent of map scale / order counts).
FLEET_COUNT_NORM = 14.0
HUB_COUNT_NORM = 4.0
STORM_COUNT_NORM = 4.0
NFZ_COUNT_NORM = 4.0
RECON_COUNT_NORM = 4.0
ORDER_COUNT_NORM = 200.0
PRIORITY_ORDER_NORM = 50.0
RECON_HIDDEN_NORM = 30.0
HUB_WAITING_NORM = 50.0
HUB_MAX_WAITING_NORM = 25.0
WIND_COMPONENT_NORM = 20.0
WIND_SPEED_NORM = 25.0
FORECAST_COUNT_NORM = 6.0
BLACKOUT_WARNING_NORM = 15.0
MAX_SPEED_NORM = 50.0
MAX_PAYLOAD_NORM = 16.0
MAX_BATTERY_NORM = 155.0
SENSOR_RADIUS_NORM = 160.0
BASE_DRAIN_NORM = 1.5
BATCH_SIZE_NORM = 8.0
BATCH_WEIGHT_NORM = 16.0
CARGO_COUNT_NORM = 4.0
HIDDEN_ORDER_NORM = 10.0
PENDING_VALUE_SAT = 5.0
NFZ_WARNING_TICKS_NORM = 15.0
HEAVY_ORDER_WEIGHT_THRESHOLD = float(DRONE_SPECS["RUNNER"]["max_payload"])
SCOUT_ORDER_WEIGHT_THRESHOLD = float(DRONE_SPECS["SCOUT"]["max_payload"])
AVAILABLE_HEAVY_WEIGHT_NORM = 100.0
RESERVE_MARGIN_FRACTION = 0.08

GLOBAL_V2_FEATURE_NAMES: tuple[str, ...] = (
    "storm_surge_growth_frac",
    "storm_covering_hub_frac",
    "storm_surge_covering_hub_frac",
    "storm_min_hub_clearance_frac",
    "storm_surge_min_hub_clearance_frac",
    "storm_max_speed_norm",
    "storm_in_surge_envelope_frac",
    "safe_hub_count_frac",
    "powered_safe_hub_frac",
    "fleet_safe_hub_reachable_frac",
    "fleet_alternate_safe_hub_reachable_frac",
    "fleet_mean_safe_reserve_ratio",
    "fleet_min_safe_reserve_ratio",
    "nfz_min_warning_time_frac",
    "nfz_min_active_end_frac",
    "nfz_min_warning_clearance_frac",
    "nfz_visible_in_frac",
    "available_light_order_frac",
    "available_medium_order_frac",
    "available_heavy_order_frac",
    "available_heavy_weight_frac",
    "available_mean_weight_frac",
    "available_fit_any_drone_frac",
    "recon_zone_min_hub_dist_frac",
    "heavy_fleet_payload_share",
    "heavy_cargo_weight_share",
    "heavy_available_weight_to_capacity_sat",
)

GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "progress_frac",
    "remaining_frac",
    "wind_vx_norm",
    "wind_vy_norm",
    "wind_speed_norm",
    "wind_forecast_dvx_norm",
    "wind_forecast_dvy_norm",
    "wind_forecast_max_speed_norm",
    "wind_forecast_entries_frac",
    "storm_count_frac",
    "storm_warning_frac",
    "storm_surge_frac",
    "storm_max_radius_frac",
    "storm_max_target_radius_frac",
    "storm_area_frac",
    "storm_min_clearance_frac",
    "storm_in_frac",
    "nfz_visible_count_frac",
    "nfz_active_count_frac",
    "nfz_warning_count_frac",
    "nfz_area_frac",
    "nfz_min_active_clearance_frac",
    "nfz_in_frac",
    "outage_hub_frac",
    "warning_hub_frac",
    "blackout_horizon_frac",
    "blackout_end_frac",
    "hub_waiting_orders_frac",
    "hub_max_waiting_orders_frac",
    "pad_occupancy_frac",
    "pads_remaining_frac",
    "active_drones_frac",
    "crashed_drones_frac",
    "mean_battery_ratio",
    "min_battery_ratio",
    "low_battery_drone_frac",
    "mean_payload_ratio",
    "carrying_drone_frac",
    "fleet_centroid_x_frac",
    "fleet_centroid_y_frac",
    "scout_frac",
    "runner_frac",
    "heavy_frac",
    "visible_order_count_frac",
    "available_order_count_frac",
    "available_critical_frac",
    "available_urgent_frac",
    "deadline_soon_frac",
    "expire_soon_frac",
    "mean_visible_freshness",
    "perishable_available_frac",
    "visible_pending_value_sat",
    "recon_zone_count_frac",
    "recon_hidden_orders_frac",
    "recon_min_expiry_frac",
) + GLOBAL_V2_FEATURE_NAMES

DRONE_V2_FEATURE_NAMES: tuple[str, ...] = (
    "in_surge_envelope",
    "nearest_surge_clearance_frac",
    "nearest_safe_hub_dx_frac",
    "nearest_safe_hub_dy_frac",
    "nearest_safe_hub_dist_frac",
    "nearest_powered_safe_hub_dist_frac",
    "safe_hub_count_frac",
    "in_safe_hub",
    "safe_hub_reachable",
    "alternate_safe_hub_reachable",
    "safe_reserve_margin_ratio",
    "remaining_payload_units_frac",
    "fits_heavy_order",
    "available_fit_orders_frac",
    "can_load_available_order",
    "in_warning_nfz",
    "nearest_warning_nfz_clearance_frac",
    "heavy_order_capable",
)

DRONE_FEATURE_NAMES: tuple[str, ...] = (
    "x_frac",
    "y_frac",
    "battery_ratio",
    "payload_ratio",
    "remaining_payload_ratio",
    "cargo_count_frac",
    "class_scout",
    "class_runner",
    "class_heavy",
    "max_speed_frac",
    "max_payload_frac",
    "max_battery_frac",
    "sensor_radius_frac",
    "base_drain_frac",
    "is_crashed",
    "status_docked",
    "status_moving",
    "status_idle_hover",
    "status_servicing",
    "status_charging",
    "status_waiting_pad",
    "status_no_power",
    "at_hub",
    "nearest_hub_dx_frac",
    "nearest_hub_dy_frac",
    "nearest_hub_dist_frac",
    "nearest_powered_hub_dist_frac",
    "nearest_recon_dist_frac",
    "nearest_storm_clearance_frac",
    "nearest_nfz_clearance_frac",
    "in_storm",
    "in_active_nfz",
    "in_visible_nfz",
    "in_recon_sensor_range",
    "docked_hub_pads_remaining_ratio",
    "docked_hub_occupied_ratio",
    "docked_hub_outage",
    "docked_hub_warning",
    "docked_hub_waiting_orders_frac",
) + DRONE_V2_FEATURE_NAMES

CANDIDATE_V2_FEATURE_NAMES: tuple[str, ...] = (
    "route_storm_exposure_frac",
    "route_surge_exposure_frac",
    "route_storm_crossing",
    "route_surge_crossing",
    "route_surge_increment_frac",
    "target_in_storm",
    "target_in_surge_envelope",
    "route_storm_clearance_frac",
    "route_surge_clearance_frac",
    "route_energy_ratio",
    "reserve_margin_ratio",
    "reserve_feasible",
    "safe_hub_reachable",
    "alternate_safe_hub_available",
    "safe_pad_dist_frac",
    "route_nfz_blocked",
    "route_active_nfz_blocked",
    "route_warning_nfz_blocked",
    "route_nfz_clearance_frac",
    "crossed_nfz_time_to_activation_frac",
    "route_progress_frac",
    "nfz_detour_active",
    "nfz_tangent_side",
    "route_forward_progress_frac",
    "batch_feasible_payload",
    "batch_remaining_fill_ratio",
    "batch_is_heavy",
    "heavy_role_match",
    "heavy_delegation_needed",
    "post_scan_pickup_feasible",
    "post_scan_pickup_fit_frac",
)

_BASE_CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    *(f"kind_{kind}" for kind in CANDIDATE_KINDS),
    *(f"action_{atype.lower()}" for atype in ACTION_TYPES),
    "is_valid",
    "has_target_point",
    "target_dx_frac",
    "target_dy_frac",
    "target_dist_frac",
    "estimated_value_sat",
    "eta_known",
    "eta_frac",
    "meta_dist_frac",
    "at_hub",
    "in_range",
    "batch_size_frac",
    "batch_weight_frac",
    "batch_fill_ratio",
    "predicted_drain_frac",
    "predicted_battery_ratio",
    "battery_delta_ratio",
    "freshness",
    "nfz_hit",
    "storm_hit",
    "crash_flag",
    "power_online",
    "power_warning",
    "power_outage",
    "hidden_order_count_frac",
    "zone_expire_frac",
    "scan_in_sensor_range",
    "cargo_count_frac",
    "heuristic_score_sat",
) + CANDIDATE_V2_FEATURE_NAMES

_TASK_FEATURE_NAMES: tuple[str, ...] = (
    "task_present",
    "task_match",
    *(f"task_kind_{kind}" for kind in CANDIDATE_KINDS),
    "task_has_orders",
    "task_has_hub",
    "task_has_point",
    "task_priority_sat",
    "task_eta_frac",
    "task_sequence_frac",
)

CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    _BASE_CANDIDATE_FEATURE_NAMES + _TASK_FEATURE_NAMES
)

GLOBAL_DIM = len(GLOBAL_FEATURE_NAMES)
DRONE_DIM = len(DRONE_FEATURE_NAMES)
CANDIDATE_DIM = len(CANDIDATE_FEATURE_NAMES)


@dataclass
class DecisionFeatures:
    """Feature bundle for one sequential drone decision."""

    global_features: np.ndarray
    drone_features: np.ndarray
    candidate_features: np.ndarray
    mask: np.ndarray


# ---------------------------------------------------------------------- helpers
def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _flag(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def _clip01(value: Any) -> float:
    return clamp01(_f(value))


def _clip_pos_norm(value: Any, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return clamp01(_f(value) / scale)


def _map_size(state: dict[str, Any]) -> float:
    return max(1.0, _f(state.get("map_size", 1000.0), 1000.0))


def _max_ticks(state: dict[str, Any]) -> int:
    return max(1, int(_f(state.get("max_ticks", 240), 240.0)))


def _map_diag(map_size: float) -> float:
    return max(1.0, math.hypot(map_size, map_size))


def _norm_dist(dist: float, map_size: float) -> float:
    return clamp01(_f(dist) / _map_diag(map_size))


def _storm_effective_radius(storm: dict[str, Any]) -> float:
    radius = max(0.0, _f(storm.get("radius", storm.get("base_radius", 0.0))))
    target = max(
        0.0,
        _f(storm.get("target_radius", storm.get("base_radius", radius))),
    )
    return max(radius, target)


def _storm_circles(storms: Sequence[dict[str, Any]], *, surge: bool) -> list[dict[str, float]]:
    circles: list[dict[str, float]] = []
    for storm in storms:
        circles.append(
            {
                "x": _f(storm.get("x", 0.0)),
                "y": _f(storm.get("y", 0.0)),
                "radius": (
                    _storm_effective_radius(storm)
                    if surge
                    else max(0.0, _f(storm.get("radius", storm.get("base_radius", 0.0))))
                ),
            }
        )
    return circles


def _point_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    seg_sq = dx * dx + dy * dy
    if seg_sq <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / seg_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _segment_circle_clearance(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    circles: Sequence[dict[str, float]],
    map_diag: float,
) -> float:
    if not circles:
        return 1.0
    clearance = min(
        max(
            0.0,
            _point_segment_distance(
                _f(c.get("x", 0.0)),
                _f(c.get("y", 0.0)),
                x1,
                y1,
                x2,
                y2,
            )
            - max(0.0, _f(c.get("radius", 0.0))),
        )
        for c in circles
    )
    return clamp01(clearance / map_diag)


def _segment_intersects_circles(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    circles: Sequence[dict[str, float]],
) -> bool:
    return any(
        segment_intersects_circle(
            x1,
            y1,
            x2,
            y2,
            _f(c.get("x", 0.0)),
            _f(c.get("y", 0.0)),
            max(0.0, _f(c.get("radius", 0.0))),
        )
        for c in circles
    )


def _segment_exposure_fraction(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    circles: Sequence[dict[str, float]],
    samples: int = 9,
) -> float:
    if not circles:
        return 0.0
    n = max(2, int(samples))
    hits = 0
    for idx in range(n):
        t = float(idx) / float(n - 1)
        px = x1 + (x2 - x1) * t
        py = y1 + (y2 - y1) * t
        if any(
            math.hypot(px - _f(c.get("x", 0.0)), py - _f(c.get("y", 0.0)))
            <= max(0.0, _f(c.get("radius", 0.0)))
            for c in circles
        ):
            hits += 1
    return clamp01(float(hits) / float(n))


def _drone_spec_number(
    drone: dict[str, Any], key: str, default: float = 0.0
) -> float:
    raw = drone.get(key)
    if raw is not None:
        return _f(raw, default)
    drone_class = str(drone.get("drone_class", "")).upper()
    spec = DRONE_SPECS.get(drone_class, {})
    return _f(spec.get(key, default), default)


def _direct_route_energy(
    drone: dict[str, Any],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    payload_weight: float,
    storms: Sequence[dict[str, Any]],
    active_nfzs: Sequence[dict[str, Any]],
    *,
    steps_hint: float | None = None,
) -> float:
    """Conservative direct-route energy estimate using state-only hazards."""
    dist = distance(x1, y1, x2, y2)
    if dist <= 1e-6:
        return 0.0
    current_storms = _storm_circles(storms, surge=False)
    storm_hit = _segment_intersects_circles(x1, y1, x2, y2, current_storms)
    nfz_hit = any(
        segment_intersects_circle(
            x1,
            y1,
            x2,
            y2,
            _f(z.get("x", 0.0)),
            _f(z.get("y", 0.0)),
            max(0.0, _f(z.get("radius", 0.0))),
        )
        for z in active_nfzs
        if str(z.get("status", "ACTIVE")).upper() == "ACTIVE"
    )
    max_speed = max(1.0, _drone_spec_number(drone, "max_speed", 20.0))
    start_in_storm = any(
        math.hypot(x1 - c["x"], y1 - c["y"]) <= c["radius"]
        for c in current_storms
    )
    speed = max_speed * (STORM_SPEED_MULT if start_in_storm else 1.0)
    steps = (
        float(steps_hint)
        if steps_hint is not None and _f(steps_hint) > 0.0
        else max(1.0, math.ceil(dist / max(1.0, speed)))
    )
    base_drain = _drone_spec_number(drone, "base_drain", 1.0)
    energy = (
        base_drain * max(1.0, steps)
        + DIST_DRAIN_COEFF * dist
        + WEIGHT_DRAIN_COEFF * max(0.0, payload_weight) * max(1.0, steps)
    ) * (STORM_BATTERY_MULT if storm_hit else 1.0)
    if nfz_hit:
        energy += NFZ_EXTRA_DRAIN
    return float(energy)


def _safe_hubs(
    hubs: Sequence[dict[str, Any]],
    storms: Sequence[dict[str, Any]],
    visible_nfzs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Hubs outside current/target storm envelopes and visible NFZs."""
    surge_circles = _storm_circles(storms, surge=True)
    safe: list[dict[str, Any]] = []
    for hub in hubs:
        hx = _f(hub.get("x", 0.0))
        hy = _f(hub.get("y", 0.0))
        if any(
            math.hypot(hx - c["x"], hy - c["y"]) <= c["radius"]
            for c in surge_circles
        ):
            continue
        if any(
            math.hypot(
                hx - _f(z.get("x", 0.0)), hy - _f(z.get("y", 0.0))
            )
            <= max(0.0, _f(z.get("radius", 0.0)))
            for z in visible_nfzs
        ):
            continue
        safe.append(hub)
    return safe


def _hub_route_energy(
    drone: dict[str, Any],
    from_x: float,
    from_y: float,
    payload_weight: float,
    hubs: Sequence[dict[str, Any]],
    storms: Sequence[dict[str, Any]],
    active_nfzs: Sequence[dict[str, Any]],
) -> list[tuple[float, float, dict[str, Any]]]:
    options: list[tuple[float, float, dict[str, Any]]] = []
    for hub in hubs:
        hx = _f(hub.get("x", 0.0))
        hy = _f(hub.get("y", 0.0))
        dist = distance(from_x, from_y, hx, hy)
        if dist <= HUB_DOCK_RADIUS:
            cost = 0.0
        else:
            cost = _direct_route_energy(
                drone,
                from_x,
                from_y,
                hx,
                hy,
                payload_weight,
                storms,
                active_nfzs,
            )
        options.append((cost, dist, hub))
    return options


def _battery_ratio(drone: dict[str, Any]) -> float:
    max_battery = _f(drone.get("max_battery", 0.0))
    if max_battery <= 1e-9:
        return 0.0
    return clamp01(_f(drone.get("battery", 0.0)) / max_battery)


def _payload_ratio(drone: dict[str, Any]) -> float:
    max_payload = _f(drone.get("max_payload", 0.0))
    if max_payload <= 1e-9:
        return 0.0
    return clamp01(_f(drone.get("payload_weight", 0.0)) / max_payload)


def coerce_mask(mask: Sequence[bool] | np.ndarray | None, count: int) -> np.ndarray:
    """Return a boolean mask of length `count` (all True when mask is None)."""
    if count < 0:
        raise ValueError("count must be non-negative.")
    if mask is None:
        return np.ones(int(count), dtype=bool)
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 1 or arr.shape[0] != count:
        raise ValueError(
            f"mask must be 1-D with length {count}; got shape {arr.shape}."
        )
    return arr.copy()


def candidate_matches_task(candidate: Candidate, task: TaskAssignment) -> bool:
    """Return True when a candidate implements a scheduler task assignment."""
    if candidate.kind != task.kind:
        return False
    if task.kind == "deliver":
        return any(oid in task.order_ids for oid in candidate.target_order_ids)
    if task.kind in ("load", "pickup"):
        if task.hub_id is not None and candidate.target_hub_id != task.hub_id:
            return False
        if task.order_ids and candidate.target_order_ids:
            return any(
                oid in task.order_ids for oid in candidate.target_order_ids
            )
        return True
    if task.kind == "charge":
        return candidate.target_hub_id == task.hub_id
    if task.kind == "scan":
        return candidate.metadata.get("zone_id") == task.metadata.get("zone_id")
    if task.kind in ("unload", "reposition"):
        return candidate.target_hub_id == task.hub_id or task.hub_id is None
    if task.kind == "evade":
        return candidate.kind == "evade"
    return candidate.kind == "idle"


# ---------------------------------------------------------------------- global
def extract_global_features(state: dict[str, Any]) -> np.ndarray:
    """Extract the fixed-size global state feature vector from `state`."""
    state = state or {}
    tick = int(_f(state.get("tick", 0)))
    max_ticks = _max_ticks(state)
    map_size = _map_size(state)
    map_diag = _map_diag(map_size)

    drones = list(state.get("drones") or [])
    active_drones = [d for d in drones if not bool(d.get("crashed", False))]
    hubs = list(state.get("hubs") or [])
    orders = list(state.get("orders") or [])
    storms = list(state.get("storms") or [])
    nfzs = list(state.get("no_fly_zones") or [])
    recon = list(state.get("recon_zones") or [])

    progress = clamp01(tick / max_ticks)
    remaining = clamp01((max_ticks - tick) / max_ticks)

    wind = state.get("wind") or {}
    wind_vx = _f(wind.get("vx", 0.0))
    wind_vy = _f(wind.get("vy", 0.0))
    wind_speed = math.hypot(wind_vx, wind_vy)
    forecast = list(state.get("wind_forecast") or [])
    forecast_sorted = sorted(
        forecast, key=lambda e: (_f(e.get("tick", 0.0)), _f(e.get("vx", 0.0)))
    )
    if forecast_sorted:
        first = forecast_sorted[0]
        forecast_dvx = _f(first.get("vx", 0.0)) - wind_vx
        forecast_dvy = _f(first.get("vy", 0.0)) - wind_vy
        forecast_max_speed = max(
            math.hypot(_f(e.get("vx", 0.0)), _f(e.get("vy", 0.0)))
            for e in forecast_sorted
        )
    else:
        forecast_dvx = 0.0
        forecast_dvy = 0.0
        forecast_max_speed = 0.0

    # Storms.
    storm_count = len(storms)
    storm_statuses = [str(s.get("surge_status", "CALM")).upper() for s in storms]
    storm_warning = (
        sum(1 for st in storm_statuses if st == "WARNING") / storm_count
        if storm_count
        else 0.0
    )
    storm_surge = (
        sum(1 for st in storm_statuses if st == "SURGE") / storm_count
        if storm_count
        else 0.0
    )
    storm_max_radius = max(
        (_f(s.get("radius", 0.0)) for s in storms), default=0.0
    )
    storm_max_target = max(
        (
            _f(s.get("target_radius", s.get("radius", 0.0)))
            for s in storms
        ),
        default=0.0,
    )
    storm_area = sum(
        math.pi * max(0.0, _f(s.get("radius", 0.0))) ** 2 for s in storms
    ) / (map_size * map_size)
    if active_drones and storms:
        min_clearance = min(
            max(
                0.0,
                distance(
                    _f(d.get("x", 0.0)),
                    _f(d.get("y", 0.0)),
                    _f(s.get("x", 0.0)),
                    _f(s.get("y", 0.0)),
                )
                - max(0.0, _f(s.get("radius", 0.0))),
            )
            for d in active_drones
            for s in storms
        )
        storm_min_clearance = clamp01(min_clearance / map_diag)
    else:
        storm_min_clearance = 1.0
    if active_drones:
        in_storm_count = 0
        for d in active_drones:
            dx = _f(d.get("x", 0.0))
            dy = _f(d.get("y", 0.0))
            if any(
                distance(dx, dy, _f(s.get("x", 0.0)), _f(s.get("y", 0.0)))
                <= _f(s.get("radius", 0.0))
                for s in storms
            ):
                in_storm_count += 1
        storm_in_frac = in_storm_count / len(active_drones)
    else:
        storm_in_frac = 0.0

    # No-fly zones.
    nfz_active = [
        z
        for z in nfzs
        if str(z.get("status", "ACTIVE")).upper() == "ACTIVE"
    ]
    nfz_warning = [
        z for z in nfzs if str(z.get("status", "ACTIVE")).upper() == "WARNING"
    ]
    nfz_area = sum(
        math.pi * max(0.0, _f(z.get("radius", 0.0))) ** 2 for z in nfzs
    ) / (map_size * map_size)
    if active_drones and nfz_active:
        min_nfz_clearance = min(
            max(
                0.0,
                distance(
                    _f(d.get("x", 0.0)),
                    _f(d.get("y", 0.0)),
                    _f(z.get("x", 0.0)),
                    _f(z.get("y", 0.0)),
                )
                - max(0.0, _f(z.get("radius", 0.0))),
            )
            for d in active_drones
            for z in nfz_active
        )
        nfz_min_active_clearance = clamp01(min_nfz_clearance / map_diag)
    else:
        nfz_min_active_clearance = 1.0
    if active_drones:
        nfz_in_count = 0
        for d in active_drones:
            dx = _f(d.get("x", 0.0))
            dy = _f(d.get("y", 0.0))
            if any(
                distance(dx, dy, _f(z.get("x", 0.0)), _f(z.get("y", 0.0)))
                <= _f(z.get("radius", 0.0))
                for z in nfz_active
            ):
                nfz_in_count += 1
        nfz_in_frac = nfz_in_count / len(active_drones)
    else:
        nfz_in_frac = 0.0

    # Hub power / pads / waiting orders.
    hub_count = len(hubs)
    outage_hubs = [
        h
        for h in hubs
        if str(h.get("power_status", "ONLINE")).upper() == "OUTAGE"
    ]
    warning_hubs = [
        h
        for h in hubs
        if str(h.get("power_status", "ONLINE")).upper() == "WARNING"
    ]
    outage_hub_frac = len(outage_hubs) / hub_count if hub_count else 0.0
    warning_hub_frac = len(warning_hubs) / hub_count if hub_count else 0.0
    blackout_ins = [
        max(0.0, _f(h.get("blackout_in")))
        for h in hubs
        if h.get("blackout_in") is not None
    ]
    blackout_horizon = (
        clamp01(min(blackout_ins) / BLACKOUT_WARNING_NORM)
        if blackout_ins
        else 0.0
    )
    outage_ends = [
        max(0.0, _f(h.get("blackout_end")) - tick)
        for h in outage_hubs
        if h.get("blackout_end") is not None
    ]
    blackout_end = (
        clamp01(min(outage_ends) / max_ticks) if outage_ends else 0.0
    )
    waiting_orders = [max(0.0, _f(h.get("waiting_orders", 0.0))) for h in hubs]
    waiting_sum = sum(waiting_orders)
    waiting_max = max(waiting_orders, default=0.0)
    total_pads = sum(max(0, int(_f(h.get("charge_pads", 0)))) for h in hubs)
    occupied_pads = sum(
        max(0, int(_f(h.get("occupied_pads", 0)))) for h in hubs
    )
    pad_occupancy = (
        clamp01(occupied_pads / max(1, total_pads)) if total_pads > 0 else 0.0
    )
    pads_remaining = (
        clamp01(max(0, total_pads - occupied_pads) / max(1, total_pads))
        if total_pads > 0
        else 0.0
    )

    # Fleet state.
    drone_count = len(drones)
    active_count = len(active_drones)
    crashed_count = sum(
        1 for d in drones if bool(d.get("crashed", False))
    )
    battery_ratios = [_battery_ratio(d) for d in active_drones]
    payload_ratios = [_payload_ratio(d) for d in active_drones]
    mean_battery = (
        sum(battery_ratios) / active_count if active_count else 0.0
    )
    min_battery = min(battery_ratios) if battery_ratios else 0.0
    low_battery_frac = (
        sum(1 for r in battery_ratios if r < 0.25) / active_count
        if active_count
        else 0.0
    )
    mean_payload = (
        sum(payload_ratios) / active_count if active_count else 0.0
    )
    carrying_frac = (
        sum(1 for d in active_drones if d.get("cargo")) / active_count
        if active_count
        else 0.0
    )
    if active_count:
        centroid_x = (
            sum(_f(d.get("x", 0.0)) for d in active_drones) / active_count
        )
        centroid_y = (
            sum(_f(d.get("y", 0.0)) for d in active_drones) / active_count
        )
    else:
        centroid_x = map_size * 0.5
        centroid_y = map_size * 0.5
    scout_frac = (
        sum(
            1
            for d in active_drones
            if str(d.get("drone_class", "")).upper() == "SCOUT"
        )
        / active_count
        if active_count
        else 0.0
    )
    runner_frac = (
        sum(
            1
            for d in active_drones
            if str(d.get("drone_class", "")).upper() == "RUNNER"
        )
        / active_count
        if active_count
        else 0.0
    )
    heavy_frac = (
        sum(
            1
            for d in active_drones
            if str(d.get("drone_class", "")).upper() == "HEAVY"
        )
        / active_count
        if active_count
        else 0.0
    )

    # Visible orders (available + loaded only; hidden orders are excluded).
    available_orders = [
        o
        for o in orders
        if str(o.get("status", "AVAILABLE")).upper() == "AVAILABLE"
    ]
    available_count = len(available_orders)
    available_critical = sum(
        1
        for o in available_orders
        if str(o.get("priority", "STANDARD")).upper() == "CRITICAL"
    )
    available_urgent = sum(
        1
        for o in available_orders
        if str(o.get("priority", "STANDARD")).upper() == "URGENT"
    )
    deadline_soon = sum(
        1
        for o in available_orders
        if int(_f(o.get("deadline_tick", tick))) - tick <= 10
    )
    expire_soon = sum(
        1
        for o in available_orders
        if int(_f(o.get("expire_tick", tick))) - tick <= 10
    )
    fresh_values = [clamp01(freshness_at(o, tick)) for o in orders]
    mean_freshness = sum(fresh_values) / len(fresh_values) if fresh_values else 1.0
    perishable_available = (
        sum(1 for o in available_orders if o.get("perishable", False))
        / available_count
        if available_count
        else 0.0
    )
    pending_value = 0.0
    for o in orders:
        weight = PRIORITY_WEIGHTS.get(
            str(o.get("priority", "STANDARD")).upper(), 1.0
        )
        fresh = clamp01(freshness_at(o, tick))
        pending_value += weight * _f(o.get("base_reward", 0.0)) * fresh / 1000.0
    pending_value_sat = pending_value / (pending_value + PENDING_VALUE_SAT)

    # Recon zones.
    recon_count = len(recon)
    recon_hidden = sum(
        max(0.0, _f(z.get("hidden_order_count", 0.0))) for z in recon
    )
    recon_expiries = [
        max(0.0, _f(z.get("expire_tick", tick)) - tick) for z in recon
    ]
    recon_min_expiry = (
        clamp01(min(recon_expiries) / max_ticks) if recon_expiries else 0.0
    )

    # V2 storm/surge exposure, safe pads, NFZ timing, payload/heavy context.
    storm_surge_circles = _storm_circles(storms, surge=True)
    storm_growth = max(
        (
            max(
                0.0,
                _f(
                    s.get("target_radius", s.get("radius", 0.0)),
                    _f(s.get("radius", 0.0)),
                )
                - _f(s.get("radius", 0.0)),
            )
            / map_size
            for s in storms
        ),
        default=0.0,
    )
    if hubs:
        hub_covered = sum(
            1
            for h in hubs
            if any(
                math.hypot(
                    _f(h.get("x", 0.0)) - _f(s.get("x", 0.0)),
                    _f(h.get("y", 0.0)) - _f(s.get("y", 0.0)),
                )
                <= max(0.0, _f(s.get("radius", s.get("base_radius", 0.0))))
                for s in storms
            )
        )
        hub_surge_covered = sum(
            1
            for h in hubs
            if any(
                math.hypot(
                    _f(h.get("x", 0.0)) - c["x"],
                    _f(h.get("y", 0.0)) - c["y"],
                )
                <= c["radius"]
                for c in storm_surge_circles
            )
        )
        storm_hub_clearance = min(
            (
                max(
                    0.0,
                    math.hypot(
                        _f(h.get("x", 0.0)) - _f(s.get("x", 0.0)),
                        _f(h.get("y", 0.0)) - _f(s.get("y", 0.0)),
                    )
                    - max(0.0, _f(s.get("radius", s.get("base_radius", 0.0)))),
                )
                for h in hubs
                for s in storms
            ),
            default=map_diag,
        )
        storm_surge_hub_clearance = min(
            (
                max(
                    0.0,
                    math.hypot(
                        _f(h.get("x", 0.0)) - c["x"],
                        _f(h.get("y", 0.0)) - c["y"],
                    )
                    - c["radius"],
                )
                for h in hubs
                for c in storm_surge_circles
            ),
            default=map_diag,
        )
        storm_covering_hub_frac = hub_covered / len(hubs)
        storm_surge_covering_hub_frac = hub_surge_covered / len(hubs)
        storm_min_hub_clearance_frac = clamp01(
            storm_hub_clearance / map_diag
        )
        storm_surge_min_hub_clearance_frac = clamp01(
            storm_surge_hub_clearance / map_diag
        )
    else:
        storm_covering_hub_frac = 0.0
        storm_surge_covering_hub_frac = 0.0
        storm_min_hub_clearance_frac = 1.0
        storm_surge_min_hub_clearance_frac = 1.0

    storm_max_speed = 0.0
    for s in storms:
        svx = _f(s.get("vx", 0.0)) + STORM_WIND_COUPLING * wind_vx
        svy = _f(s.get("vy", 0.0)) + STORM_WIND_COUPLING * wind_vy
        storm_max_speed = max(storm_max_speed, math.hypot(svx, svy))

    if active_drones:
        storm_surge_in_count = sum(
            1
            for d in active_drones
            if any(
                math.hypot(
                    _f(d.get("x", 0.0)) - c["x"],
                    _f(d.get("y", 0.0)) - c["y"],
                )
                <= c["radius"]
                for c in storm_surge_circles
            )
        )
        storm_in_surge_envelope_frac = (
            storm_surge_in_count / len(active_drones)
        )
    else:
        storm_in_surge_envelope_frac = 0.0

    safe_hub_list = _safe_hubs(hubs, storms, nfzs)
    safe_hub_count = len(safe_hub_list)
    safe_hub_count_frac = safe_hub_count / hub_count if hub_count else 0.0
    powered_safe_count = sum(
        1
        for h in safe_hub_list
        if str(h.get("power_status", "ONLINE")).upper() != "OUTAGE"
    )
    powered_safe_hub_frac = (
        powered_safe_count / hub_count if hub_count else 0.0
    )
    active_nfzs = nfz_active
    reserve_target_hubs = safe_hub_list if safe_hub_list else hubs
    safe_reachable_count = 0
    alternate_safe_reachable_count = 0
    reserve_margins: list[float] = []
    for d in active_drones:
        dx = _f(d.get("x", 0.0))
        dy = _f(d.get("y", 0.0))
        battery = _f(d.get("battery", 0.0))
        max_batt = max(1e-9, _drone_spec_number(d, "max_battery", 1.0))
        payload = _f(d.get("payload_weight", 0.0))
        safe_options = _hub_route_energy(
            d, dx, dy, payload, safe_hub_list, storms, active_nfzs
        )
        reachable_safe = [
            cost for cost, _dist, _hub in safe_options if cost <= battery + 1e-9
        ]
        if reachable_safe:
            safe_reachable_count += 1
        if len(reachable_safe) >= 2:
            alternate_safe_reachable_count += 1
        fallback_options = (
            safe_options
            if safe_options
            else _hub_route_energy(
                d,
                dx,
                dy,
                payload,
                reserve_target_hubs,
                storms,
                active_nfzs,
            )
        )
        if fallback_options:
            min_cost = min(cost for cost, _dist, _hub in fallback_options)
            reserve_margins.append(
                max(-1.0, min(1.0, (battery - min_cost) / max_batt))
            )
    fleet_safe_hub_reachable_frac = (
        safe_reachable_count / len(active_drones) if active_drones else 0.0
    )
    fleet_alternate_safe_hub_reachable_frac = (
        alternate_safe_reachable_count / len(active_drones)
        if active_drones
        else 0.0
    )
    fleet_mean_safe_reserve_ratio = (
        sum(reserve_margins) / len(reserve_margins)
        if reserve_margins
        else 0.0
    )
    fleet_min_safe_reserve_ratio = (
        min(reserve_margins) if reserve_margins else 0.0
    )

    if nfz_warning:
        warning_times = [
            max(0.0, _f(z.get("start_tick", tick), tick) - tick)
            for z in nfz_warning
        ]
        nfz_min_warning_time_frac = clamp01(
            min(warning_times) / NFZ_WARNING_TICKS_NORM
        )
    else:
        nfz_min_warning_time_frac = 0.0
    if nfz_active:
        active_ends = [
            max(0.0, _f(z.get("end_tick", tick), tick) - tick)
            for z in nfz_active
        ]
        nfz_min_active_end_frac = clamp01(
            min(active_ends) / max(1.0, float(max_ticks))
        )
    else:
        nfz_min_active_end_frac = 0.0
    if active_drones and nfz_warning:
        warning_clearance = min(
            max(
                0.0,
                distance(
                    _f(d.get("x", 0.0)),
                    _f(d.get("y", 0.0)),
                    _f(z.get("x", 0.0)),
                    _f(z.get("y", 0.0)),
                )
                - max(0.0, _f(z.get("radius", 0.0))),
            )
            for d in active_drones
            for z in nfz_warning
        )
        nfz_min_warning_clearance_frac = clamp01(
            warning_clearance / map_diag
        )
    else:
        nfz_min_warning_clearance_frac = 1.0
    if active_drones:
        visible_nfz_in_count = sum(
            1
            for d in active_drones
            if any(
                distance(
                    _f(d.get("x", 0.0)),
                    _f(d.get("y", 0.0)),
                    _f(z.get("x", 0.0)),
                    _f(z.get("y", 0.0)),
                )
                <= max(0.0, _f(z.get("radius", 0.0)))
                for z in nfzs
            )
        )
        nfz_visible_in_frac = visible_nfz_in_count / len(active_drones)
    else:
        nfz_visible_in_frac = 0.0

    if available_count:
        light_avail = sum(
            1
            for o in available_orders
            if _f(o.get("weight", 0.0)) <= SCOUT_ORDER_WEIGHT_THRESHOLD
        )
        heavy_avail = sum(
            1
            for o in available_orders
            if _f(o.get("weight", 0.0)) > HEAVY_ORDER_WEIGHT_THRESHOLD
        )
        medium_avail = available_count - light_avail - heavy_avail
        heavy_available_weight = sum(
            _f(o.get("weight", 0.0))
            for o in available_orders
            if _f(o.get("weight", 0.0)) > HEAVY_ORDER_WEIGHT_THRESHOLD
        )
        available_light_order_frac = light_avail / available_count
        available_medium_order_frac = medium_avail / available_count
        available_heavy_order_frac = heavy_avail / available_count
        available_mean_weight_frac = (
            sum(_f(o.get("weight", 0.0)) for o in available_orders)
            / available_count
            / MAX_PAYLOAD_NORM
        )
    else:
        heavy_available_weight = 0.0
        available_light_order_frac = 0.0
        available_medium_order_frac = 0.0
        available_heavy_order_frac = 0.0
        available_mean_weight_frac = 0.0
    remaining_capacities = [
        max(
            0.0,
            _drone_spec_number(d, "max_payload", 0.0)
            - _f(d.get("payload_weight", 0.0)),
        )
        for d in active_drones
    ]
    if available_count and remaining_capacities:
        fit_count = sum(
            1
            for o in available_orders
            if any(
                cap + 1e-6 >= _f(o.get("weight", 0.0))
                for cap in remaining_capacities
            )
        )
        available_fit_any_drone_frac = fit_count / available_count
    else:
        available_fit_any_drone_frac = 0.0
    if recon and hubs:
        recon_zone_min_hub_dist_frac = min(
            _norm_dist(
                min(
                    distance(
                        _f(z.get("x", 0.0)),
                        _f(z.get("y", 0.0)),
                        _f(h.get("x", 0.0)),
                        _f(h.get("y", 0.0)),
                    )
                    for h in hubs
                ),
                map_size,
            )
            for z in recon
        )
    else:
        recon_zone_min_hub_dist_frac = 1.0

    total_payload_capacity = sum(
        max(0.0, _drone_spec_number(d, "max_payload", 0.0))
        for d in active_drones
    )
    heavy_payload_capacity = sum(
        max(0.0, _drone_spec_number(d, "max_payload", 0.0))
        for d in active_drones
        if str(d.get("drone_class", "")).upper() == "HEAVY"
    )
    heavy_fleet_payload_share = (
        heavy_payload_capacity / total_payload_capacity
        if total_payload_capacity > 0.0
        else 0.0
    )
    orders_by_id = {str(o.get("id", "")): o for o in orders}
    total_cargo_weight = 0.0
    heavy_cargo_weight = 0.0
    for d in active_drones:
        is_heavy = str(d.get("drone_class", "")).upper() == "HEAVY"
        for oid in d.get("cargo") or []:
            order = orders_by_id.get(str(oid))
            weight = _f(order.get("weight", 0.0)) if order else 0.0
            total_cargo_weight += weight
            if is_heavy:
                heavy_cargo_weight += weight
    heavy_cargo_weight_share = (
        heavy_cargo_weight / total_cargo_weight
        if total_cargo_weight > 0.0
        else 0.0
    )
    heavy_remaining_capacity = sum(
        max(
            0.0,
            _drone_spec_number(d, "max_payload", 0.0)
            - _f(d.get("payload_weight", 0.0)),
        )
        for d in active_drones
        if str(d.get("drone_class", "")).upper() == "HEAVY"
    )
    if heavy_available_weight > 0.0 or heavy_remaining_capacity > 0.0:
        heavy_available_weight_to_capacity_sat = clamp01(
            heavy_available_weight
            / (heavy_available_weight + heavy_remaining_capacity)
        )
    else:
        heavy_available_weight_to_capacity_sat = 0.0

    values: dict[str, float] = {
        "progress_frac": progress,
        "remaining_frac": remaining,
        "wind_vx_norm": clamp(
            wind_vx / WIND_COMPONENT_NORM, -1.0, 1.0
        ),
        "wind_vy_norm": clamp(
            wind_vy / WIND_COMPONENT_NORM, -1.0, 1.0
        ),
        "wind_speed_norm": clamp(
            wind_speed / WIND_SPEED_NORM, 0.0, 1.5
        ),
        "wind_forecast_dvx_norm": clamp(
            forecast_dvx / WIND_COMPONENT_NORM, -1.0, 1.0
        ),
        "wind_forecast_dvy_norm": clamp(
            forecast_dvy / WIND_COMPONENT_NORM, -1.0, 1.0
        ),
        "wind_forecast_max_speed_norm": clamp(
            forecast_max_speed / WIND_SPEED_NORM, 0.0, 1.5
        ),
        "wind_forecast_entries_frac": _clip_pos_norm(
            len(forecast_sorted), FORECAST_COUNT_NORM
        ),
        "storm_count_frac": _clip_pos_norm(storm_count, STORM_COUNT_NORM),
        "storm_warning_frac": clamp01(storm_warning),
        "storm_surge_frac": clamp01(storm_surge),
        "storm_max_radius_frac": clamp01(storm_max_radius / map_size),
        "storm_max_target_radius_frac": clamp01(
            storm_max_target / map_size
        ),
        "storm_area_frac": clamp01(storm_area),
        "storm_min_clearance_frac": storm_min_clearance,
        "storm_in_frac": clamp01(storm_in_frac),
        "nfz_visible_count_frac": _clip_pos_norm(
            len(nfzs), NFZ_COUNT_NORM
        ),
        "nfz_active_count_frac": _clip_pos_norm(
            len(nfz_active), NFZ_COUNT_NORM
        ),
        "nfz_warning_count_frac": _clip_pos_norm(
            len(nfz_warning), NFZ_COUNT_NORM
        ),
        "nfz_area_frac": clamp01(nfz_area),
        "nfz_min_active_clearance_frac": nfz_min_active_clearance,
        "nfz_in_frac": clamp01(nfz_in_frac),
        "outage_hub_frac": clamp01(outage_hub_frac),
        "warning_hub_frac": clamp01(warning_hub_frac),
        "blackout_horizon_frac": blackout_horizon,
        "blackout_end_frac": blackout_end,
        "hub_waiting_orders_frac": _clip_pos_norm(
            waiting_sum, HUB_WAITING_NORM
        ),
        "hub_max_waiting_orders_frac": _clip_pos_norm(
            waiting_max, HUB_MAX_WAITING_NORM
        ),
        "pad_occupancy_frac": pad_occupancy,
        "pads_remaining_frac": pads_remaining,
        "active_drones_frac": _clip_pos_norm(active_count, FLEET_COUNT_NORM),
        "crashed_drones_frac": (
            clamp01(crashed_count / drone_count) if drone_count else 0.0
        ),
        "mean_battery_ratio": clamp01(mean_battery),
        "min_battery_ratio": clamp01(min_battery),
        "low_battery_drone_frac": clamp01(low_battery_frac),
        "mean_payload_ratio": clamp01(mean_payload),
        "carrying_drone_frac": clamp01(carrying_frac),
        "fleet_centroid_x_frac": clamp01(centroid_x / map_size),
        "fleet_centroid_y_frac": clamp01(centroid_y / map_size),
        "scout_frac": clamp01(scout_frac),
        "runner_frac": clamp01(runner_frac),
        "heavy_frac": clamp01(heavy_frac),
        "visible_order_count_frac": _clip_pos_norm(
            len(orders), ORDER_COUNT_NORM
        ),
        "available_order_count_frac": _clip_pos_norm(
            available_count, ORDER_COUNT_NORM
        ),
        "available_critical_frac": _clip_pos_norm(
            available_critical, PRIORITY_ORDER_NORM
        ),
        "available_urgent_frac": _clip_pos_norm(
            available_urgent, PRIORITY_ORDER_NORM
        ),
        "deadline_soon_frac": _clip_pos_norm(
            deadline_soon, PRIORITY_ORDER_NORM
        ),
        "expire_soon_frac": _clip_pos_norm(
            expire_soon, PRIORITY_ORDER_NORM
        ),
        "mean_visible_freshness": clamp01(mean_freshness),
        "perishable_available_frac": clamp01(perishable_available),
        "visible_pending_value_sat": clamp01(pending_value_sat),
        "recon_zone_count_frac": _clip_pos_norm(recon_count, RECON_COUNT_NORM),
        "recon_hidden_orders_frac": _clip_pos_norm(
            recon_hidden, RECON_HIDDEN_NORM
        ),
        "recon_min_expiry_frac": recon_min_expiry,
        "storm_surge_growth_frac": clamp01(storm_growth),
        "storm_covering_hub_frac": clamp01(storm_covering_hub_frac),
        "storm_surge_covering_hub_frac": clamp01(
            storm_surge_covering_hub_frac
        ),
        "storm_min_hub_clearance_frac": clamp01(
            storm_min_hub_clearance_frac
        ),
        "storm_surge_min_hub_clearance_frac": clamp01(
            storm_surge_min_hub_clearance_frac
        ),
        "storm_max_speed_norm": clamp(
            storm_max_speed / WIND_SPEED_NORM, 0.0, 1.5
        ),
        "storm_in_surge_envelope_frac": clamp01(
            storm_in_surge_envelope_frac
        ),
        "safe_hub_count_frac": clamp01(safe_hub_count_frac),
        "powered_safe_hub_frac": clamp01(powered_safe_hub_frac),
        "fleet_safe_hub_reachable_frac": clamp01(
            fleet_safe_hub_reachable_frac
        ),
        "fleet_alternate_safe_hub_reachable_frac": clamp01(
            fleet_alternate_safe_hub_reachable_frac
        ),
        "fleet_mean_safe_reserve_ratio": clamp(
            fleet_mean_safe_reserve_ratio, -1.0, 1.0
        ),
        "fleet_min_safe_reserve_ratio": clamp(
            fleet_min_safe_reserve_ratio, -1.0, 1.0
        ),
        "nfz_min_warning_time_frac": clamp01(nfz_min_warning_time_frac),
        "nfz_min_active_end_frac": clamp01(nfz_min_active_end_frac),
        "nfz_min_warning_clearance_frac": clamp01(
            nfz_min_warning_clearance_frac
        ),
        "nfz_visible_in_frac": clamp01(nfz_visible_in_frac),
        "available_light_order_frac": clamp01(available_light_order_frac),
        "available_medium_order_frac": clamp01(available_medium_order_frac),
        "available_heavy_order_frac": clamp01(available_heavy_order_frac),
        "available_heavy_weight_frac": clamp01(
            heavy_available_weight / AVAILABLE_HEAVY_WEIGHT_NORM
        ),
        "available_mean_weight_frac": clamp01(available_mean_weight_frac),
        "available_fit_any_drone_frac": clamp01(
            available_fit_any_drone_frac
        ),
        "recon_zone_min_hub_dist_frac": clamp01(
            recon_zone_min_hub_dist_frac
        ),
        "heavy_fleet_payload_share": clamp01(heavy_fleet_payload_share),
        "heavy_cargo_weight_share": clamp01(heavy_cargo_weight_share),
        "heavy_available_weight_to_capacity_sat": clamp01(
            heavy_available_weight_to_capacity_sat
        ),
    }
    return np.asarray(
        [values[name] for name in GLOBAL_FEATURE_NAMES], dtype=np.float32
    )


# ---------------------------------------------------------------------- drone
def extract_drone_features(
    state: dict[str, Any], drone: dict[str, Any]
) -> np.ndarray:
    """Extract the fixed-size per-drone feature vector."""
    state = state or {}
    drone = drone or {}
    map_size = _map_size(state)
    map_diag = _map_diag(map_size)

    dx = _f(drone.get("x", 0.0))
    dy = _f(drone.get("y", 0.0))
    drone_class = str(drone.get("drone_class", "")).upper()
    spec = DRONE_SPECS.get(drone_class, {})
    max_speed = _f(drone.get("max_speed", spec.get("max_speed", 0.0)))
    max_payload = _f(drone.get("max_payload", spec.get("max_payload", 0.0)))
    max_battery = _f(
        drone.get("max_battery", spec.get("max_battery", 0.0))
    )
    sensor_radius = _f(
        drone.get("sensor_radius", spec.get("sensor_radius", 0.0))
    )
    base_drain = _f(drone.get("base_drain", spec.get("base_drain", 0.0)))
    battery_ratio = _battery_ratio(drone)
    payload_ratio = _payload_ratio(drone)
    cargo = list(drone.get("cargo") or [])
    status = str(drone.get("status", "")).upper()

    hubs = list(state.get("hubs") or [])
    at_hub = find_dock_hub(dx, dy, hubs)
    nearest_hub = None
    if hubs:
        nearest_hub = min(
            hubs,
            key=lambda h: (
                distance(dx, dy, _f(h.get("x", 0.0)), _f(h.get("y", 0.0))),
                str(h.get("id", "")),
            ),
        )
    if nearest_hub is not None:
        nh_x = _f(nearest_hub.get("x", 0.0))
        nh_y = _f(nearest_hub.get("y", 0.0))
        nearest_hub_dx = clamp((nh_x - dx) / map_size, -1.0, 1.0)
        nearest_hub_dy = clamp((nh_y - dy) / map_size, -1.0, 1.0)
        nearest_hub_dist = _norm_dist(
            distance(dx, dy, nh_x, nh_y), map_size
        )
    else:
        nearest_hub_dx = 0.0
        nearest_hub_dy = 0.0
        nearest_hub_dist = 1.0

    powered_hubs = [
        h
        for h in hubs
        if str(h.get("power_status", "ONLINE")).upper() != "OUTAGE"
    ]
    if powered_hubs:
        nearest_powered_dist = min(
            _norm_dist(
                distance(
                    dx,
                    dy,
                    _f(h.get("x", 0.0)),
                    _f(h.get("y", 0.0)),
                ),
                map_size,
            )
            for h in powered_hubs
        )
    else:
        nearest_powered_dist = 1.0

    recon_zones = list(state.get("recon_zones") or [])
    if recon_zones:
        nearest_recon_dist = min(
            _norm_dist(
                distance(
                    dx,
                    dy,
                    _f(z.get("x", 0.0)),
                    _f(z.get("y", 0.0)),
                ),
                map_size,
            )
            for z in recon_zones
        )
        in_recon_range = any(
            distance(
                dx, dy, _f(z.get("x", 0.0)), _f(z.get("y", 0.0))
            )
            <= sensor_radius
            for z in recon_zones
        )
    else:
        nearest_recon_dist = 1.0
        in_recon_range = False

    storms = list(state.get("storms") or [])
    if storms:
        storm_clearance = min(
            max(
                0.0,
                distance(
                    dx, dy, _f(s.get("x", 0.0)), _f(s.get("y", 0.0))
                )
                - max(0.0, _f(s.get("radius", 0.0))),
            )
            for s in storms
        )
        nearest_storm_clearance = clamp01(storm_clearance / map_diag)
        in_storm = any(
            distance(dx, dy, _f(s.get("x", 0.0)), _f(s.get("y", 0.0)))
            <= _f(s.get("radius", 0.0))
            for s in storms
        )
    else:
        nearest_storm_clearance = 1.0
        in_storm = False

    nfzs = list(state.get("no_fly_zones") or [])
    if nfzs:
        nfz_clearance = min(
            max(
                0.0,
                distance(
                    dx, dy, _f(z.get("x", 0.0)), _f(z.get("y", 0.0))
                )
                - max(0.0, _f(z.get("radius", 0.0))),
            )
            for z in nfzs
        )
        nearest_nfz_clearance = clamp01(nfz_clearance / map_diag)
        in_visible_nfz = any(
            distance(dx, dy, _f(z.get("x", 0.0)), _f(z.get("y", 0.0)))
            <= _f(z.get("radius", 0.0))
            for z in nfzs
        )
        in_active_nfz = any(
            str(z.get("status", "ACTIVE")).upper() == "ACTIVE"
            and distance(
                dx, dy, _f(z.get("x", 0.0)), _f(z.get("y", 0.0))
            )
            <= _f(z.get("radius", 0.0))
            for z in nfzs
        )
    else:
        nearest_nfz_clearance = 1.0
        in_visible_nfz = False
        in_active_nfz = False

    # Docked-hub specific context.
    docked_pads_remaining = 0.0
    docked_occupied_ratio = 0.0
    docked_outage = 0.0
    docked_warning = 0.0
    docked_waiting_frac = 0.0
    if at_hub is not None:
        power = str(at_hub.get("power_status", "ONLINE")).upper()
        docked_outage = _flag(power == "OUTAGE")
        docked_warning = _flag(power == "WARNING")
        pads = max(0, int(_f(at_hub.get("charge_pads", 0))))
        occupied = max(0, int(_f(at_hub.get("occupied_pads", 0))))
        if pads > 0:
            docked_pads_remaining = clamp01(
                max(0, pads - occupied) / pads
            )
            docked_occupied_ratio = clamp01(occupied / pads)
        docked_waiting_frac = _clip_pos_norm(
            at_hub.get("waiting_orders", 0), HUB_MAX_WAITING_NORM
        )

    # V2: surge envelope, safe/alternate pads, reserve, payload fit, NFZ.
    surge_circles = _storm_circles(storms, surge=True)
    active_nfz_list = [
        z
        for z in nfzs
        if str(z.get("status", "ACTIVE")).upper() == "ACTIVE"
    ]
    warning_nfz_list = [
        z
        for z in nfzs
        if str(z.get("status", "ACTIVE")).upper() == "WARNING"
    ]
    in_surge_envelope = any(
        distance(dx, dy, c["x"], c["y"]) <= c["radius"]
        for c in surge_circles
    )
    nearest_surge_clearance = clamp01(
        min(
            (
                max(
                    0.0,
                    distance(dx, dy, c["x"], c["y"]) - c["radius"],
                )
                for c in surge_circles
            ),
            default=map_diag,
        )
        / map_diag
    )
    safe_hub_list = _safe_hubs(hubs, storms, nfzs)
    safe_hub_ids = {str(h.get("id", "")) for h in safe_hub_list}
    if safe_hub_list:
        nearest_safe_hub = min(
            safe_hub_list,
            key=lambda h: (
                distance(dx, dy, _f(h.get("x", 0.0)), _f(h.get("y", 0.0))),
                str(h.get("id", "")),
            ),
        )
        safe_hub_dx = clamp(
            (_f(nearest_safe_hub.get("x", 0.0)) - dx) / map_size,
            -1.0,
            1.0,
        )
        safe_hub_dy = clamp(
            (_f(nearest_safe_hub.get("y", 0.0)) - dy) / map_size,
            -1.0,
            1.0,
        )
        nearest_safe_hub_dist = _norm_dist(
            distance(
                dx,
                dy,
                _f(nearest_safe_hub.get("x", 0.0)),
                _f(nearest_safe_hub.get("y", 0.0)),
            ),
            map_size,
        )
    else:
        safe_hub_dx = 0.0
        safe_hub_dy = 0.0
        nearest_safe_hub_dist = 1.0
    powered_safe = [
        h
        for h in safe_hub_list
        if str(h.get("power_status", "ONLINE")).upper() != "OUTAGE"
    ]
    if powered_safe:
        nearest_powered_safe_dist = min(
            _norm_dist(
                distance(
                    dx,
                    dy,
                    _f(h.get("x", 0.0)),
                    _f(h.get("y", 0.0)),
                ),
                map_size,
            )
            for h in powered_safe
        )
    else:
        nearest_powered_safe_dist = 1.0
    safe_hub_count_frac = len(safe_hub_list) / len(hubs) if hubs else 0.0
    in_safe_hub = bool(
        at_hub is not None and str(at_hub.get("id", "")) in safe_hub_ids
    )
    battery = _f(drone.get("battery", 0.0))
    max_battery_value = max(
        1e-9, _drone_spec_number(drone, "max_battery", 1.0)
    )
    payload_weight = _f(drone.get("payload_weight", 0.0))
    payload_capacity = max(0.0, max_payload)
    remaining_capacity = max(0.0, payload_capacity - payload_weight)
    safe_energy_options = _hub_route_energy(
        drone,
        dx,
        dy,
        payload_weight,
        safe_hub_list,
        storms,
        active_nfz_list,
    )
    reachable_safe_costs = [
        cost
        for cost, _dist, _hub in safe_energy_options
        if cost <= battery + 1e-9
    ]
    safe_hub_reachable = bool(reachable_safe_costs)
    alternate_safe_hub_reachable = len(reachable_safe_costs) >= 2
    if safe_energy_options:
        nearest_safe_cost = min(
            cost for cost, _dist, _hub in safe_energy_options
        )
    else:
        fallback_energy_options = _hub_route_energy(
            drone,
            dx,
            dy,
            payload_weight,
            hubs,
            storms,
            active_nfz_list,
        )
        nearest_safe_cost = (
            min(cost for cost, _dist, _hub in fallback_energy_options)
            if fallback_energy_options
            else 0.0
        )
    safe_reserve_margin_ratio = clamp(
        (battery - nearest_safe_cost) / max_battery_value, -1.0, 1.0
    )
    available_orders = [
        o
        for o in list(state.get("orders") or [])
        if str(o.get("status", "AVAILABLE")).upper() == "AVAILABLE"
    ]
    fitting_orders = [
        o
        for o in available_orders
        if _f(o.get("weight", 0.0)) <= remaining_capacity + 1e-6
    ]
    available_fit_orders_frac = (
        len(fitting_orders) / len(available_orders)
        if available_orders
        else 0.0
    )
    in_warning_nfz = any(
        distance(
            dx,
            dy,
            _f(z.get("x", 0.0)),
            _f(z.get("y", 0.0)),
        )
        <= max(0.0, _f(z.get("radius", 0.0)))
        for z in warning_nfz_list
    )
    if warning_nfz_list:
        nearest_warning_nfz_clearance = clamp01(
            min(
                max(
                    0.0,
                    distance(
                        dx,
                        dy,
                        _f(z.get("x", 0.0)),
                        _f(z.get("y", 0.0)),
                    )
                    - max(0.0, _f(z.get("radius", 0.0))),
                )
                for z in warning_nfz_list
            )
            / map_diag
        )
    else:
        nearest_warning_nfz_clearance = 1.0

    values: dict[str, float] = {
        "x_frac": clamp01(dx / map_size),
        "y_frac": clamp01(dy / map_size),
        "battery_ratio": battery_ratio,
        "payload_ratio": payload_ratio,
        "remaining_payload_ratio": clamp01(1.0 - payload_ratio),
        "cargo_count_frac": _clip_pos_norm(len(cargo), CARGO_COUNT_NORM),
        "class_scout": _flag(drone_class == "SCOUT"),
        "class_runner": _flag(drone_class == "RUNNER"),
        "class_heavy": _flag(drone_class == "HEAVY"),
        "max_speed_frac": _clip_pos_norm(max_speed, MAX_SPEED_NORM),
        "max_payload_frac": _clip_pos_norm(max_payload, MAX_PAYLOAD_NORM),
        "max_battery_frac": _clip_pos_norm(max_battery, MAX_BATTERY_NORM),
        "sensor_radius_frac": _clip_pos_norm(
            sensor_radius, SENSOR_RADIUS_NORM
        ),
        "base_drain_frac": _clip_pos_norm(base_drain, BASE_DRAIN_NORM),
        "is_crashed": _flag(
            bool(drone.get("crashed", False)) or status == "CRASHED"
        ),
        "status_docked": _flag(status == "DOCKED"),
        "status_moving": _flag(status == "MOVING"),
        "status_idle_hover": _flag(status in ("IDLE", "HOVER")),
        "status_servicing": _flag(
            status in ("LOADING", "UNLOADING", "DELIVERING")
        ),
        "status_charging": _flag(status == "CHARGING"),
        "status_waiting_pad": _flag(status == "WAITING_PAD"),
        "status_no_power": _flag(status == "NO_POWER"),
        "at_hub": _flag(at_hub is not None),
        "nearest_hub_dx_frac": nearest_hub_dx,
        "nearest_hub_dy_frac": nearest_hub_dy,
        "nearest_hub_dist_frac": nearest_hub_dist,
        "nearest_powered_hub_dist_frac": nearest_powered_dist,
        "nearest_recon_dist_frac": nearest_recon_dist,
        "nearest_storm_clearance_frac": nearest_storm_clearance,
        "nearest_nfz_clearance_frac": nearest_nfz_clearance,
        "in_storm": _flag(in_storm),
        "in_active_nfz": _flag(in_active_nfz),
        "in_visible_nfz": _flag(in_visible_nfz),
        "in_recon_sensor_range": _flag(in_recon_range),
        "docked_hub_pads_remaining_ratio": docked_pads_remaining,
        "docked_hub_occupied_ratio": docked_occupied_ratio,
        "docked_hub_outage": docked_outage,
        "docked_hub_warning": docked_warning,
        "docked_hub_waiting_orders_frac": docked_waiting_frac,
        "in_surge_envelope": _flag(in_surge_envelope),
        "nearest_surge_clearance_frac": nearest_surge_clearance,
        "nearest_safe_hub_dx_frac": safe_hub_dx,
        "nearest_safe_hub_dy_frac": safe_hub_dy,
        "nearest_safe_hub_dist_frac": nearest_safe_hub_dist,
        "nearest_powered_safe_hub_dist_frac": nearest_powered_safe_dist,
        "safe_hub_count_frac": clamp01(safe_hub_count_frac),
        "in_safe_hub": _flag(in_safe_hub),
        "safe_hub_reachable": _flag(safe_hub_reachable),
        "alternate_safe_hub_reachable": _flag(
            alternate_safe_hub_reachable
        ),
        "safe_reserve_margin_ratio": safe_reserve_margin_ratio,
        "remaining_payload_units_frac": clamp01(
            remaining_capacity / MAX_PAYLOAD_NORM
        ),
        "fits_heavy_order": _flag(
            remaining_capacity + 1e-6 >= HEAVY_ORDER_WEIGHT_THRESHOLD
        ),
        "available_fit_orders_frac": clamp01(available_fit_orders_frac),
        "can_load_available_order": _flag(bool(fitting_orders)),
        "in_warning_nfz": _flag(in_warning_nfz),
        "nearest_warning_nfz_clearance_frac": clamp01(
            nearest_warning_nfz_clearance
        ),
        "heavy_order_capable": _flag(
            payload_capacity + 1e-6 >= HEAVY_ORDER_WEIGHT_THRESHOLD
        ),
    }
    return np.asarray(
        [values[name] for name in DRONE_FEATURE_NAMES], dtype=np.float32
    )


# ---------------------------------------------------------------------- candidate
def _metadata_number(meta: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = meta.get(key, default)
    if value is None:
        return default
    return _f(value, default)


def _target_point(
    candidate: Candidate,
) -> tuple[float, float] | None:
    if candidate.target_point is not None:
        px, py = candidate.target_point
        return _f(px), _f(py)
    action = candidate.action if isinstance(candidate.action, dict) else {}
    if action.get("type") == "MOVE":
        if "x" in action and "y" in action:
            return _f(action["x"]), _f(action["y"])
    return None


def extract_candidate_features(
    state: dict[str, Any],
    drone: dict[str, Any],
    candidate: Candidate,
    task: TaskAssignment | None = None,
    *,
    _memo: dict[str, Any] | None = None,
) -> np.ndarray:
    """Extract the fixed-size candidate feature vector (+ optional task features)."""
    state = state or {}
    drone = drone or {}
    memo = _memo if _memo is not None else {}
    map_size = _map_size(state)
    map_diag = _map_diag(map_size)
    max_ticks = _max_ticks(state)
    tick = int(_f(state.get("tick", 0)))

    dx = _f(drone.get("x", 0.0))
    dy = _f(drone.get("y", 0.0))
    max_battery = max(1e-9, _f(drone.get("max_battery", 0.0), 1.0))
    max_payload = max(1e-9, _f(drone.get("max_payload", 0.0), 1.0))
    current_battery_ratio = _battery_ratio(drone)
    meta = candidate.metadata if isinstance(candidate.metadata, dict) else {}
    action = candidate.action if isinstance(candidate.action, dict) else {}

    kind = str(candidate.kind or "")
    action_type = str(action.get("type", "")).upper()

    point = _target_point(candidate)
    if point is None:
        has_target = 0.0
        target_dx = 0.0
        target_dy = 0.0
        target_dist = 0.0
    else:
        tx, ty = point
        has_target = 1.0
        target_dx = clamp((tx - dx) / map_size, -1.0, 1.0)
        target_dy = clamp((ty - dy) / map_size, -1.0, 1.0)
        target_dist = _norm_dist(distance(dx, dy, tx, ty), map_size)

    estimated_value = max(0.0, _f(candidate.estimated_value))
    estimated_value_sat = estimated_value / (estimated_value + 1.0)

    eta = candidate.eta_ticks
    if eta is not None:
        eta_known = 1.0
        eta_frac = clamp01(max(0.0, _f(eta)) / max_ticks)
    else:
        eta_known = 0.0
        eta_frac = 0.0

    if "dist" in meta and meta.get("dist") is not None:
        meta_dist_frac = _norm_dist(_f(meta.get("dist")), map_size)
    else:
        meta_dist_frac = target_dist

    batch_size = max(0.0, _metadata_number(meta, "batch_size"))
    batch_weight = max(0.0, _metadata_number(meta, "batch_weight"))
    batch_size_frac = _clip_pos_norm(batch_size, BATCH_SIZE_NORM)
    batch_weight_frac = _clip_pos_norm(batch_weight, BATCH_WEIGHT_NORM)
    batch_fill_ratio = (
        clamp01(batch_weight / max_payload) if batch_weight > 0.0 else 0.0
    )

    predicted_drain = max(0.0, _metadata_number(meta, "predicted_drain"))
    predicted_drain_frac = clamp01(predicted_drain / max_battery)
    if "predicted_battery" in meta and meta.get("predicted_battery") is not None:
        predicted_battery_ratio = clamp01(
            _f(meta.get("predicted_battery")) / max_battery
        )
    else:
        predicted_battery_ratio = current_battery_ratio
    battery_delta_ratio = clamp(
        predicted_battery_ratio - current_battery_ratio, -1.0, 1.0
    )

    freshness = _clip01(meta.get("freshness", 1.0))

    power_status = str(meta.get("power_status", "")).upper()
    has_power_meta = "power_status" in meta
    power_online = _flag(has_power_meta and power_status == "ONLINE")
    power_warning = _flag(has_power_meta and power_status == "WARNING")
    power_outage = _flag(has_power_meta and power_status == "OUTAGE")

    hidden_count = max(
        0.0, _metadata_number(meta, "hidden_order_count")
    )
    hidden_count_frac = _clip_pos_norm(hidden_count, HIDDEN_ORDER_NORM)
    expire_tick = meta.get("expire_tick")
    if expire_tick is not None:
        zone_expire_frac = clamp01(
            max(0.0, _f(expire_tick) - tick) / max_ticks
        )
    else:
        zone_expire_frac = 0.0

    sensor_radius = _metadata_number(meta, "sensor_radius")
    meta_dist = _metadata_number(meta, "dist", default=-1.0)
    if sensor_radius > 0.0 and meta_dist >= 0.0:
        scan_in_range = _flag(meta_dist <= sensor_radius)
    else:
        scan_in_range = 0.0

    cargo_count = max(0.0, _metadata_number(meta, "cargo_count"))
    cargo_count_frac = _clip_pos_norm(cargo_count, CARGO_COUNT_NORM)
    heuristic_score_sat = math.tanh(_f(candidate.score))

    # V2: storm/surge route exposure, reserve/alternate pads, NFZ route
    # signals, post-recon payload fit, and heavy-role context.
    shared = memo.get("shared")
    if shared is None:
        storms = list(state.get("storms") or [])
        visible_nfzs = list(state.get("no_fly_zones") or [])
        active_nfz_list = [
            z
            for z in visible_nfzs
            if str(z.get("status", "ACTIVE")).upper() == "ACTIVE"
        ]
        warning_nfz_list = [
            z
            for z in visible_nfzs
            if str(z.get("status", "ACTIVE")).upper() == "WARNING"
        ]
        hubs = list(state.get("hubs") or [])
        orders_by_id = {
            str(o.get("id", "")): o for o in list(state.get("orders") or [])
        }
        current_storm_circles = _storm_circles(storms, surge=False)
        surge_circles = _storm_circles(storms, surge=True)
        visible_nfz_circles = [
            {
                "x": _f(z.get("x", 0.0)),
                "y": _f(z.get("y", 0.0)),
                "radius": max(0.0, _f(z.get("radius", 0.0))),
            }
            for z in visible_nfzs
        ]
        active_nfz_circles = [
            {
                "x": _f(z.get("x", 0.0)),
                "y": _f(z.get("y", 0.0)),
                "radius": max(0.0, _f(z.get("radius", 0.0))),
            }
            for z in active_nfz_list
        ]
        warning_nfz_circles = [
            {
                "x": _f(z.get("x", 0.0)),
                "y": _f(z.get("y", 0.0)),
                "radius": max(0.0, _f(z.get("radius", 0.0))),
            }
            for z in warning_nfz_list
        ]
        shared = {
            "storms": storms,
            "visible_nfzs": visible_nfzs,
            "active_nfz_list": active_nfz_list,
            "warning_nfz_list": warning_nfz_list,
            "hubs": hubs,
            "orders_by_id": orders_by_id,
            "current_storm_circles": current_storm_circles,
            "surge_circles": surge_circles,
            "visible_nfz_circles": visible_nfz_circles,
            "active_nfz_circles": active_nfz_circles,
            "warning_nfz_circles": warning_nfz_circles,
            "safe_hub_list": _safe_hubs(hubs, storms, visible_nfzs),
        }
        memo["shared"] = shared
    storms = shared["storms"]
    visible_nfzs = shared["visible_nfzs"]
    active_nfz_list = shared["active_nfz_list"]
    warning_nfz_list = shared["warning_nfz_list"]
    hubs = shared["hubs"]
    orders_by_id = shared["orders_by_id"]
    current_storm_circles = shared["current_storm_circles"]
    surge_circles = shared["surge_circles"]
    visible_nfz_circles = shared["visible_nfz_circles"]
    active_nfz_circles = shared["active_nfz_circles"]
    warning_nfz_circles = shared["warning_nfz_circles"]
    safe_hub_list = shared["safe_hub_list"]
    if point is not None:
        tx, ty = point
    else:
        tx, ty = dx, dy
    route_key = (float(tx), float(ty))
    route_cache = memo.setdefault("route_cache", {})
    route_info = route_cache.get(route_key)
    if route_info is None:
        route_storm_exposure = _segment_exposure_fraction(
            dx, dy, tx, ty, current_storm_circles
        )
        route_surge_exposure = _segment_exposure_fraction(
            dx, dy, tx, ty, surge_circles
        )
        route_storm_crossing = _segment_intersects_circles(
            dx, dy, tx, ty, current_storm_circles
        )
        route_surge_crossing = _segment_intersects_circles(
            dx, dy, tx, ty, surge_circles
        )
        route_surge_increment = max(
            0.0, route_surge_exposure - route_storm_exposure
        )
        target_in_storm = any(
            math.hypot(tx - c["x"], ty - c["y"]) <= c["radius"]
            for c in current_storm_circles
        )
        target_in_surge_envelope = any(
            math.hypot(tx - c["x"], ty - c["y"]) <= c["radius"]
            for c in surge_circles
        )
        route_storm_clearance = _segment_circle_clearance(
            dx, dy, tx, ty, current_storm_circles, map_diag
        )
        route_surge_clearance = _segment_circle_clearance(
            dx, dy, tx, ty, surge_circles, map_diag
        )
        route_nfz_blocked = _segment_intersects_circles(
            dx, dy, tx, ty, visible_nfz_circles
        )
        route_active_nfz_blocked = _segment_intersects_circles(
            dx, dy, tx, ty, active_nfz_circles
        )
        route_warning_nfz_blocked = _segment_intersects_circles(
            dx, dy, tx, ty, warning_nfz_circles
        )
        route_nfz_clearance = _segment_circle_clearance(
            dx, dy, tx, ty, visible_nfz_circles, map_diag
        )
        crossed_warning_times: list[float] = []
        for zone in warning_nfz_list:
            if segment_intersects_circle(
                dx,
                dy,
                tx,
                ty,
                _f(zone.get("x", 0.0)),
                _f(zone.get("y", 0.0)),
                max(0.0, _f(zone.get("radius", 0.0))),
            ):
                start_tick = _f(zone.get("start_tick", tick), float(tick))
                crossed_warning_times.append(
                    clamp01(
                        max(0.0, start_tick - float(tick))
                        / NFZ_WARNING_TICKS_NORM
                    )
                )
        crossed_nfz_time_to_activation = (
            min(crossed_warning_times) if crossed_warning_times else 0.0
        )
        route_info = (
            route_storm_exposure,
            route_surge_exposure,
            route_storm_crossing,
            route_surge_crossing,
            route_surge_increment,
            target_in_storm,
            target_in_surge_envelope,
            route_storm_clearance,
            route_surge_clearance,
            route_nfz_blocked,
            route_active_nfz_blocked,
            route_warning_nfz_blocked,
            route_nfz_clearance,
            crossed_nfz_time_to_activation,
        )
        route_cache[route_key] = route_info
    (
        route_storm_exposure,
        route_surge_exposure,
        route_storm_crossing,
        route_surge_crossing,
        route_surge_increment,
        target_in_storm,
        target_in_surge_envelope,
        route_storm_clearance,
        route_surge_clearance,
        route_nfz_blocked,
        route_active_nfz_blocked,
        route_warning_nfz_blocked,
        route_nfz_clearance,
        crossed_nfz_time_to_activation,
    ) = route_info

    drone_class = str(drone.get("drone_class", "")).upper()
    battery = _f(drone.get("battery", 0.0))
    payload_before = _f(drone.get("payload_weight", 0.0))
    remaining_capacity = max(0.0, max_payload - payload_before)
    target_order_weights = [
        _f(orders_by_id[str(oid)].get("weight", 0.0))
        for oid in candidate.target_order_ids
        if str(oid) in orders_by_id
    ]
    if kind in ("load", "pickup"):
        payload_after = min(
            max_payload, payload_before + max(0.0, batch_weight)
        )
    elif kind == "deliver":
        delivered_weight = sum(target_order_weights)
        payload_after = max(0.0, payload_before - delivered_weight)
    elif kind == "unload":
        unloaded_weight = sum(target_order_weights)
        payload_after = max(0.0, payload_before - unloaded_weight)
    else:
        payload_after = payload_before

    meta_drain = max(0.0, _metadata_number(meta, "predicted_drain"))
    out_cache = memo.setdefault("out_energy_cache", {})
    out_key = (
        kind,
        action_type,
        float(tx),
        float(ty),
        round(payload_before, 4),
        candidate.eta_ticks,
    )
    if out_key in out_cache:
        out_energy = out_cache[out_key]
    else:
        if action_type == "MOVE" and point is not None:
            out_energy = _direct_route_energy(
                drone,
                dx,
                dy,
                tx,
                ty,
                payload_before,
                storms,
                active_nfz_list,
                steps_hint=candidate.eta_ticks,
            )
        else:
            out_energy = max(0.0, meta_drain)
        out_cache[out_key] = out_energy
    battery_after_out = battery - out_energy
    target_safe_hubs = safe_hub_list if safe_hub_list else hubs
    hub_route_cache = memo.setdefault("hub_route_cache", {})
    hub_route_key = (
        float(tx),
        float(ty),
        round(payload_after, 4),
    )
    return_options = hub_route_cache.get(hub_route_key)
    if return_options is None:
        return_options = _hub_route_energy(
            drone,
            tx,
            ty,
            payload_after,
            target_safe_hubs,
            storms,
            active_nfz_list,
        )
        hub_route_cache[hub_route_key] = return_options
    return_energy = (
        min(cost for cost, _dist, _hub in return_options)
        if return_options
        else 0.0
    )
    safe_pad_distance = (
        min(
            _norm_dist(dist, map_size)
            for _cost, dist, _hub in return_options
        )
        if return_options
        else 1.0
    )
    total_route_energy = max(0.0, out_energy) + max(0.0, return_energy)
    route_energy_ratio = clamp01(total_route_energy / max_battery)
    reserve_margin = clamp(
        (battery - total_route_energy) / max_battery, -1.0, 1.0
    )
    reserve_feasible = (
        battery - total_route_energy
        >= RESERVE_MARGIN_FRACTION * max_battery
    )
    safe_hub_reachable = bool(battery_after_out + 1e-9 >= return_energy)
    reachable_safe_count = sum(
        1
        for cost, _dist, _hub in return_options
        if cost <= battery_after_out + 1e-9
    )
    alternate_safe_hub_available = reachable_safe_count >= 2

    route_progress_frac = clamp01(
        _metadata_number(meta, "route_progress_frac", 0.0)
    )
    nfz_detour_active = _flag(
        meta.get("nfz_detour_active", meta.get("detour_active", False))
    )
    nfz_tangent_side = clamp(
        _metadata_number(meta, "nfz_tangent_side", 0.0), -1.0, 1.0
    )
    route_forward_progress = clamp(
        _metadata_number(
            meta,
            "route_forward_progress_frac",
            _metadata_number(meta, "forward_progress_frac", 0.0),
        ),
        -1.0,
        1.0,
    )

    target_weight = max(
        batch_weight,
        max(target_order_weights, default=0.0),
    )
    batch_feasible_payload = (
        kind in ("load", "pickup")
        and batch_weight > 0.0
        and batch_weight <= remaining_capacity + 1e-6
    )
    batch_remaining_fill = (
        clamp01(batch_weight / remaining_capacity)
        if kind in ("load", "pickup") and remaining_capacity > 1e-9
        else 0.0
    )
    batch_is_heavy = target_weight > HEAVY_ORDER_WEIGHT_THRESHOLD
    heavy_role_match = drone_class == "HEAVY" and batch_is_heavy
    heavy_delegation_needed = drone_class != "HEAVY" and batch_is_heavy

    meta_post_scan_feasible = meta.get("post_scan_pickup_feasible")
    meta_post_scan_fit = meta.get("post_scan_pickup_fit_frac")
    if meta_post_scan_feasible is not None:
        post_scan_pickup_feasible = _flag(meta_post_scan_feasible)
    elif kind == "scan" and remaining_capacity > 1e-6:
        if hubs:
            nearest_scan_hub = min(
                hubs,
                key=lambda h: (
                    distance(
                        tx,
                        ty,
                        _f(h.get("x", 0.0)),
                        _f(h.get("y", 0.0)),
                    ),
                    str(h.get("id", "")),
                ),
            )
            pickup_options = _hub_route_energy(
                drone,
                tx,
                ty,
                payload_before,
                [nearest_scan_hub],
                storms,
                active_nfz_list,
            )
            pickup_cost = (
                pickup_options[0][0] if pickup_options else 0.0
            )
            hx = _f(nearest_scan_hub.get("x", 0.0))
            hy = _f(nearest_scan_hub.get("y", 0.0))
            post_pickup_safe_hubs = safe_hub_list or [nearest_scan_hub]
            post_pickup_options = _hub_route_energy(
                drone,
                hx,
                hy,
                payload_before + max(0.0, remaining_capacity),
                post_pickup_safe_hubs,
                storms,
                active_nfz_list,
            )
            post_pickup_cost = (
                min(cost for cost, _dist, _hub in post_pickup_options)
                if post_pickup_options
                else 0.0
            )
            post_scan_pickup_feasible = (
                battery_after_out - pickup_cost - post_pickup_cost
                >= RESERVE_MARGIN_FRACTION * max_battery
            )
        else:
            post_scan_pickup_feasible = False
    else:
        post_scan_pickup_feasible = False
    if meta_post_scan_fit is not None:
        post_scan_pickup_fit = clamp01(_f(meta_post_scan_fit))
    elif kind == "scan":
        available_state_orders = [
            o
            for o in orders_by_id.values()
            if str(o.get("status", "AVAILABLE")).upper() == "AVAILABLE"
        ]
        if available_state_orders:
            avg_weight = sum(
                _f(o.get("weight", 0.0)) for o in available_state_orders
            ) / len(available_state_orders)
        else:
            avg_weight = HEAVY_ORDER_WEIGHT_THRESHOLD
        post_scan_pickup_fit = clamp01(
            remaining_capacity / max(1.0, avg_weight)
        )
    else:
        post_scan_pickup_fit = 0.0

    values: dict[str, float] = {
        **{
            f"kind_{k}": _flag(kind == k) for k in CANDIDATE_KINDS
        },
        **{
            f"action_{atype.lower()}": _flag(action_type == atype)
            for atype in ACTION_TYPES
        },
        "is_valid": _flag(candidate.valid),
        "has_target_point": has_target,
        "target_dx_frac": target_dx,
        "target_dy_frac": target_dy,
        "target_dist_frac": target_dist,
        "estimated_value_sat": clamp01(estimated_value_sat),
        "eta_known": eta_known,
        "eta_frac": eta_frac,
        "meta_dist_frac": meta_dist_frac,
        "at_hub": _flag(meta.get("at_hub", False)),
        "in_range": _flag(meta.get("in_range", False)),
        "batch_size_frac": batch_size_frac,
        "batch_weight_frac": batch_weight_frac,
        "batch_fill_ratio": batch_fill_ratio,
        "predicted_drain_frac": predicted_drain_frac,
        "predicted_battery_ratio": predicted_battery_ratio,
        "battery_delta_ratio": battery_delta_ratio,
        "freshness": freshness,
        "nfz_hit": _flag(meta.get("nfz_hit", False)),
        "storm_hit": _flag(meta.get("storm_hit", False)),
        "crash_flag": _flag(meta.get("crashed", False)),
        "power_online": power_online,
        "power_warning": power_warning,
        "power_outage": power_outage,
        "hidden_order_count_frac": hidden_count_frac,
        "zone_expire_frac": zone_expire_frac,
        "scan_in_sensor_range": scan_in_range,
        "cargo_count_frac": cargo_count_frac,
        "heuristic_score_sat": clamp(heuristic_score_sat, -1.0, 1.0),
        "route_storm_exposure_frac": clamp01(route_storm_exposure),
        "route_surge_exposure_frac": clamp01(route_surge_exposure),
        "route_storm_crossing": _flag(route_storm_crossing),
        "route_surge_crossing": _flag(route_surge_crossing),
        "route_surge_increment_frac": clamp01(route_surge_increment),
        "target_in_storm": _flag(target_in_storm),
        "target_in_surge_envelope": _flag(target_in_surge_envelope),
        "route_storm_clearance_frac": clamp01(route_storm_clearance),
        "route_surge_clearance_frac": clamp01(route_surge_clearance),
        "route_energy_ratio": clamp01(route_energy_ratio),
        "reserve_margin_ratio": clamp(reserve_margin, -1.0, 1.0),
        "reserve_feasible": _flag(reserve_feasible),
        "safe_hub_reachable": _flag(safe_hub_reachable),
        "alternate_safe_hub_available": _flag(
            alternate_safe_hub_available
        ),
        "safe_pad_dist_frac": clamp01(safe_pad_distance),
        "route_nfz_blocked": _flag(route_nfz_blocked),
        "route_active_nfz_blocked": _flag(route_active_nfz_blocked),
        "route_warning_nfz_blocked": _flag(route_warning_nfz_blocked),
        "route_nfz_clearance_frac": clamp01(route_nfz_clearance),
        "crossed_nfz_time_to_activation_frac": clamp01(
            crossed_nfz_time_to_activation
        ),
        "route_progress_frac": route_progress_frac,
        "nfz_detour_active": nfz_detour_active,
        "nfz_tangent_side": nfz_tangent_side,
        "route_forward_progress_frac": route_forward_progress,
        "batch_feasible_payload": _flag(batch_feasible_payload),
        "batch_remaining_fill_ratio": clamp01(batch_remaining_fill),
        "batch_is_heavy": _flag(batch_is_heavy),
        "heavy_role_match": _flag(heavy_role_match),
        "heavy_delegation_needed": _flag(heavy_delegation_needed),
        "post_scan_pickup_feasible": _flag(post_scan_pickup_feasible),
        "post_scan_pickup_fit_frac": clamp01(post_scan_pickup_fit),
    }

    if task is None:
        for name in _TASK_FEATURE_NAMES:
            values[name] = 0.0
    else:
        task_kind = str(task.kind or "")
        task_eta = task.metadata.get("eta_ticks") if isinstance(task.metadata, dict) else None
        values.update(
            {
                "task_present": 1.0,
                "task_match": _flag(candidate_matches_task(candidate, task)),
                **{
                    f"task_kind_{k}": _flag(task_kind == k)
                    for k in CANDIDATE_KINDS
                },
                "task_has_orders": _flag(bool(task.order_ids)),
                "task_has_hub": _flag(task.hub_id is not None),
                "task_has_point": _flag(task.point is not None),
                "task_priority_sat": math.tanh(_f(task.priority)),
                "task_eta_frac": (
                    clamp01(max(0.0, _f(task_eta)) / max_ticks)
                    if task_eta is not None
                    else 0.0
                ),
                "task_sequence_frac": _clip_pos_norm(
                    task.sequence, FLEET_COUNT_NORM
                ),
            }
        )

    return np.asarray(
        [values[name] for name in CANDIDATE_FEATURE_NAMES],
        dtype=np.float32,
    )


def extract_candidate_matrix(
    state: dict[str, Any],
    drone: dict[str, Any],
    candidates: Sequence[Candidate],
    task: TaskAssignment | None = None,
) -> np.ndarray:
    """Extract candidate features as a `(n_candidates, CANDIDATE_DIM)` array."""
    memo: dict[str, Any] = {}
    rows = [
        extract_candidate_features(
            state, drone, candidate, task, _memo=memo
        )
        for candidate in candidates
    ]
    if not rows:
        return np.zeros((0, CANDIDATE_DIM), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def extract_decision_features(
    state: dict[str, Any],
    drone: dict[str, Any],
    candidates: Sequence[Candidate],
    mask: Sequence[bool] | np.ndarray | None = None,
    task: TaskAssignment | None = None,
) -> DecisionFeatures:
    """Bundle global, drone, candidate features and mask for one decision."""
    candidate_list = list(candidates)
    return DecisionFeatures(
        global_features=extract_global_features(state),
        drone_features=extract_drone_features(state, drone),
        candidate_features=extract_candidate_matrix(
            state, drone, candidate_list, task
        ),
        mask=coerce_mask(mask, len(candidate_list)),
    )


__all__ = [
    "FEATURE_VERSION",
    "FEATURE_SCHEMA",
    "DRONE_CLASSES",
    "PRIORITY_WEIGHTS",
    "CANDIDATE_KINDS",
    "ACTION_TYPES",
    "GLOBAL_FEATURE_NAMES",
    "DRONE_FEATURE_NAMES",
    "CANDIDATE_FEATURE_NAMES",
    "GLOBAL_V2_FEATURE_NAMES",
    "DRONE_V2_FEATURE_NAMES",
    "CANDIDATE_V2_FEATURE_NAMES",
    "GLOBAL_DIM",
    "DRONE_DIM",
    "CANDIDATE_DIM",
    "HEAVY_ORDER_WEIGHT_THRESHOLD",
    "DecisionFeatures",
    "coerce_mask",
    "candidate_matches_task",
    "extract_global_features",
    "extract_drone_features",
    "extract_candidate_features",
    "extract_candidate_matrix",
    "extract_decision_features",
]
