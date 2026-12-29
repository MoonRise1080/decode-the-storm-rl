"""Deterministic feature extraction for the NumPy policy/value network.

Architecture role:
- `extract_global_features(state)` -> fixed-size global state vector.
- `extract_drone_features(state, drone)` -> fixed-size per-drone vector.
- `extract_candidate_features(state, drone, candidate, task)` -> fixed-size
  per-candidate vector (includes optional scheduler task context).
- `extract_decision_features(...)` bundles global, drone, variable-count
  candidate matrix, and boolean mask into `DecisionFeatures`.

All normalization uses fixed scales (map size, max ticks, fleet/hub/order caps)
or bounded ratios, so feature dimensions and scales do not depend on map size or
order counts. Runtime dependencies: Python stdlib + NumPy + `skyfleet.helpers`.
Never reads scenario JSON files; uses only `config`/`state` derived objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from skyfleet.helpers import DRONE_SPECS, distance

from .forward_model import freshness_at
from .types import Candidate, TaskAssignment
from .utils import clamp, clamp01, find_dock_hub

FEATURE_VERSION = 2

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
)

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
) -> np.ndarray:
    """Extract the fixed-size candidate feature vector (+ optional task features)."""
    state = state or {}
    drone = drone or {}
    map_size = _map_size(state)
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
    rows = [
        extract_candidate_features(state, drone, candidate, task)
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
    "DRONE_CLASSES",
    "PRIORITY_WEIGHTS",
    "CANDIDATE_KINDS",
    "ACTION_TYPES",
    "GLOBAL_FEATURE_NAMES",
    "DRONE_FEATURE_NAMES",
    "CANDIDATE_FEATURE_NAMES",
    "GLOBAL_DIM",
    "DRONE_DIM",
    "CANDIDATE_DIM",
    "DecisionFeatures",
    "coerce_mask",
    "candidate_matches_task",
    "extract_global_features",
    "extract_drone_features",
    "extract_candidate_features",
    "extract_candidate_matrix",
    "extract_decision_features",
]
