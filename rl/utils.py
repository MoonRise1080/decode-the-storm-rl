"""Shared runtime utilities: geometry, deterministic ordering, and action helpers."""

from __future__ import annotations

import math
import numbers
from typing import Any, Iterable, Sequence

from skyfleet.helpers import (
    DELIVERY_RADIUS,
    HUB_DOCK_RADIUS,
    distance,
    segment_intersects_circle,
)
from skyfleet.validator import MAP_SIZE, VALID_ACTION_TYPES, MAX_DEBUG_LABEL_LEN

from .types import ValidationResult


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a numeric value to [lo, hi]."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def clamp01(value: float) -> float:
    """Clamp a numeric value to [0, 1]."""
    return clamp(value, 0.0, 1.0)


def is_finite_number(value: Any) -> bool:
    """Return True if value is a finite real number (bools excluded)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def deterministic_key_sort(
    items: Iterable[Any],
    key: Any,
) -> list[Any]:
    """Sort items deterministically using a key function."""
    return sorted(items, key=key)


def deterministic_unique(items: Iterable[str]) -> list[str]:
    """Preserve first occurrence order while removing duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def distance_between(x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance between two points."""
    return distance(float(x1), float(y1), float(x2), float(y2))


def point_in_circle(
    x: float,
    y: float,
    cx: float,
    cy: float,
    radius: float,
) -> bool:
    """True if (x, y) lies within `radius` of (cx, cy)."""
    return math.hypot(float(x) - float(cx), float(y) - float(cy)) <= float(radius)


def is_within_hub(
    x: float,
    y: float,
    hub: dict[str, Any],
    radius: float = HUB_DOCK_RADIUS,
) -> bool:
    """True if (x, y) is within hub dock radius."""
    return point_in_circle(x, y, hub["x"], hub["y"], radius)


def find_dock_hub(
    x: float,
    y: float,
    hubs: Sequence[dict[str, Any]],
    hub_id: str | None = None,
    radius: float = HUB_DOCK_RADIUS,
) -> dict[str, Any] | None:
    """Return the docked hub matching hub_id (or first docked hub in hub order)."""
    if hub_id is not None:
        for hub in hubs:
            if hub.get("id") == hub_id:
                return hub if is_within_hub(x, y, hub, radius) else None
        return None
    for hub in hubs:
        if is_within_hub(x, y, hub, radius):
            return hub
    return None


def is_within_delivery_range(
    x: float,
    y: float,
    order: dict[str, Any],
    radius: float = DELIVERY_RADIUS,
) -> bool:
    """True if (x, y) is within delivery radius of order drop point."""
    return point_in_circle(x, y, order["x"], order["y"], radius)


def segment_circle_intersects(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cx: float,
    cy: float,
    radius: float,
) -> bool:
    """Exact segment-circle intersection test (wrapper around skyfleet helper)."""
    return segment_intersects_circle(x1, y1, x2, y2, cx, cy, radius)


def _clean_debug_label(debug_label: str | None) -> str | None:
    if debug_label is None:
        return None
    if not isinstance(debug_label, str):
        return None
    cleaned = debug_label.strip()
    if not cleaned:
        return None
    return cleaned[:MAX_DEBUG_LABEL_LEN]


def _attach_debug(action: dict[str, Any], debug_label: str | None) -> dict[str, Any]:
    cleaned = _clean_debug_label(debug_label)
    if cleaned is not None:
        action["debug_label"] = cleaned
    return action


def make_move_action(
    drone_id: str,
    x: float,
    y: float,
    debug_label: str | None = None,
    map_size: float = MAP_SIZE,
) -> dict[str, Any]:
    """Build a valid MOVE action with coordinates clamped to map bounds."""
    if not is_finite_number(x) or not is_finite_number(y):
        raise ValueError("MOVE coordinates must be finite numbers.")
    action = {
        "type": "MOVE",
        "drone_id": drone_id,
        "x": clamp(float(x), 0.0, map_size),
        "y": clamp(float(y), 0.0, map_size),
    }
    return _attach_debug(action, debug_label)


def make_idle_action(drone_id: str, debug_label: str | None = None) -> dict[str, Any]:
    """Build an IDLE action."""
    action = {"type": "IDLE", "drone_id": drone_id}
    return _attach_debug(action, debug_label)


def make_load_action(
    drone_id: str,
    hub_id: str,
    order_ids: Sequence[str],
    debug_label: str | None = None,
) -> dict[str, Any]:
    """Build a LOAD action."""
    if not order_ids:
        raise ValueError("LOAD requires at least one order id.")
    action = {
        "type": "LOAD",
        "drone_id": drone_id,
        "hub_id": hub_id,
        "order_ids": list(order_ids),
    }
    return _attach_debug(action, debug_label)


def make_unload_action(
    drone_id: str,
    hub_id: str,
    order_ids: Sequence[str],
    debug_label: str | None = None,
) -> dict[str, Any]:
    """Build an UNLOAD action."""
    if not order_ids:
        raise ValueError("UNLOAD requires at least one order id.")
    action = {
        "type": "UNLOAD",
        "drone_id": drone_id,
        "hub_id": hub_id,
        "order_ids": list(order_ids),
    }
    return _attach_debug(action, debug_label)


def make_deliver_action(
    drone_id: str,
    order_id: str,
    debug_label: str | None = None,
) -> dict[str, Any]:
    """Build a DELIVER action."""
    action = {"type": "DELIVER", "drone_id": drone_id, "order_id": order_id}
    return _attach_debug(action, debug_label)


def make_charge_action(
    drone_id: str,
    hub_id: str,
    debug_label: str | None = None,
) -> dict[str, Any]:
    """Build a CHARGE action."""
    action = {"type": "CHARGE", "drone_id": drone_id, "hub_id": hub_id}
    return _attach_debug(action, debug_label)


def validate_action_dict(
    action: Any,
    known_drone_ids: set[str],
    known_hub_ids: set[str],
    visible_order_ids: set[str],
    map_size: float = MAP_SIZE,
) -> ValidationResult:
    """Validate a single action dict against the public engine action schema.

    This is a lightweight pre-check mirroring the engine validator so callers can
    mask invalid candidates before returning actions. It does not check distance-
    based or cargo/payload rules (which require live state).
    """
    if not isinstance(action, dict):
        return ValidationResult(False, ("Action is not a dict.",))

    atype = action.get("type")
    if atype not in VALID_ACTION_TYPES:
        return ValidationResult(False, (f"Invalid action type: {atype!r}",))

    drone_id = action.get("drone_id")
    if not isinstance(drone_id, str) or drone_id not in known_drone_ids:
        return ValidationResult(False, (f"Unknown drone_id: {drone_id!r}",))

    errors: list[str] = []
    if atype == "MOVE":
        x = action.get("x")
        y = action.get("y")
        if not is_finite_number(x) or not is_finite_number(y):
            errors.append("MOVE coordinates must be finite.")
        else:
            fx = float(x)
            fy = float(y)
            if fx < 0.0 or fx > map_size or fy < 0.0 or fy > map_size:
                errors.append("MOVE coordinates out of bounds.")
    elif atype in ("LOAD", "UNLOAD"):
        hub_id = action.get("hub_id")
        if not isinstance(hub_id, str) or hub_id not in known_hub_ids:
            errors.append("Unknown hub_id.")
        order_ids = action.get("order_ids")
        if not isinstance(order_ids, (list, tuple)) or len(order_ids) == 0:
            errors.append("order_ids must be a non-empty list.")
        else:
            for oid in order_ids:
                if not isinstance(oid, str) or oid not in visible_order_ids:
                    errors.append(f"Unknown order id: {oid!r}")
                    break
    elif atype == "DELIVER":
        order_id = action.get("order_id")
        if not isinstance(order_id, str) or order_id not in visible_order_ids:
            errors.append("Unknown order_id.")
    elif atype == "CHARGE":
        hub_id = action.get("hub_id")
        if not isinstance(hub_id, str) or hub_id not in known_hub_ids:
            errors.append("Unknown hub_id.")
    elif atype == "IDLE":
        pass

    if errors:
        return ValidationResult(False, tuple(errors))
    return ValidationResult(True, ())


def validate_action_list(
    actions: Any,
    known_drone_ids: set[str],
    known_hub_ids: set[str],
    visible_order_ids: set[str],
    map_size: float = MAP_SIZE,
) -> ValidationResult:
    """Validate a controller action list (unique drone ids, top-level list)."""
    if not isinstance(actions, list):
        return ValidationResult(False, ("decide() must return a list.",))
    errors: list[str] = []
    seen: set[str] = set()
    for idx, action in enumerate(actions):
        res = validate_action_dict(
            action, known_drone_ids, known_hub_ids, visible_order_ids, map_size
        )
        if not res.ok:
            errors.extend(f"[{idx}] {err}" for err in res.errors)
            continue
        did = action["drone_id"]
        if did in seen:
            errors.append(f"[{idx}] duplicate action for drone {did!r}.")
        seen.add(did)
    if errors:
        return ValidationResult(False, tuple(errors))
    return ValidationResult(True, ())
