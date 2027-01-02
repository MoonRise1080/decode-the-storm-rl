"""Analytic forward model / environment predictor for Decode the Storm.

Predicts wind, storm drift and surges, NFZ and blackout windows, drone motion,
battery consumption, and hazard exposure using only online `config`/`state`
observations. No scenario JSON files are read here.

Key modeling assumptions for information not visible online:
- Wind persists after the last known `wind_forecast` entry.
- A storm surge warning is assumed to last 10 ticks before the surge starts
  (inferred from the tick when WARNING was first observed).
- The surge end time is unknown until observed; predictions hold the surged
  radius once ramped up and ignore the end ramp until state reports CALM.
- Future NFZs/blackouts are unknown until their warning windows appear.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WIND_FORECAST_HORIZON,
    distance,
    in_nfz,
    in_storm,
    intersects_storm,
    segment_intersects_circle,
)
from skyfleet.validator import MAP_SIZE

from .types import PredictedState
from .utils import find_dock_hub

STORM_SURGE_WARNING_TICKS = 10
SURGE_RAMP_TICKS = 5.0


def _drone_base_drain(drone: dict[str, Any]) -> float:
    if "base_drain" in drone:
        return float(drone["base_drain"])
    return float(DRONE_SPECS[drone["drone_class"]]["base_drain"])


def _drone_max_battery(drone: dict[str, Any]) -> float:
    if "max_battery" in drone:
        return float(drone["max_battery"])
    return float(DRONE_SPECS[drone["drone_class"]]["max_battery"])


def _drone_max_speed(drone: dict[str, Any]) -> float:
    if "max_speed" in drone:
        return float(drone["max_speed"])
    return float(DRONE_SPECS[drone["drone_class"]]["max_speed"])


def freshness_at(order: dict[str, Any], tick: int) -> float:
    """Freshness of an order if delivered at `tick` (perishable decays from first load)."""
    if not order.get("perishable", False):
        return 1.0
    decay_rate = float(order.get("decay_rate", 0.0))
    if decay_rate <= 0.0:
        return 1.0
    first_loaded = order.get("first_loaded_tick")
    if first_loaded is None:
        return 1.0
    transit = max(0, int(tick) - int(first_loaded))
    return max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - decay_rate * transit))


def move_drain(
    drone: dict[str, Any],
    actual_dist: float,
    storm_hit: bool,
    nfz_hit: bool,
) -> float:
    """Compute MOVE battery drain matching engine formula."""
    base = _drone_base_drain(drone)
    payload = float(drone.get("payload_weight", 0.0))
    drain = (
        base
        + DIST_DRAIN_COEFF * float(actual_dist)
        + WEIGHT_DRAIN_COEFF * payload
    ) * (STORM_BATTERY_MULT if storm_hit else 1.0)
    if nfz_hit:
        drain += NFZ_EXTRA_DRAIN
    return drain


def hover_drain(in_storm_area: bool, in_active_nfz: bool) -> float:
    """Compute airborne hover drain for IDLE."""
    drain = HOVER_DRAIN * (STORM_BATTERY_MULT if in_storm_area else 1.0)
    if in_active_nfz:
        drain += NFZ_EXTRA_DRAIN
    return drain


def deliver_drain(
    at_hub: bool,
    in_storm_area: bool,
    in_active_nfz: bool,
) -> float:
    """Compute DELIVER action drain matching engine formula."""
    if at_hub:
        return 0.0
    drain = 0.3 * (STORM_BATTERY_MULT if in_storm_area else 1.0)
    if in_active_nfz:
        drain += NFZ_EXTRA_DRAIN
    return drain


def apply_battery_drain(
    battery: float,
    drain: float,
    at_hub_after: bool,
) -> tuple[float, bool]:
    """Apply strict engine battery crash check. Returns (new_battery, crashed)."""
    insufficient = (battery + 1e-6) < drain
    new_battery = max(0.0, battery - drain)
    should_crash = insufficient or (new_battery <= 0.0 and not at_hub_after)
    if should_crash:
        return 0.0, True
    return new_battery, False


def charge_gain(
    battery: float,
    max_battery: float,
    power_status: str = "ONLINE",
) -> float:
    """Battery after one CHARGE tick, assuming a pad is available."""
    if power_status == "OUTAGE":
        return battery
    return min(max_battery, battery + CHARGE_RATE_PER_TICK)


def _active_nfzs_only(zones: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [z for z in zones if z.get("status", "ACTIVE") == "ACTIVE"]


def predict_move(
    drone: dict[str, Any],
    target_x: float,
    target_y: float,
    *,
    wind: dict[str, float],
    storms: Sequence[dict[str, Any]],
    active_nfzs: Sequence[dict[str, Any]],
    hubs: Sequence[dict[str, Any]] = (),
    map_size: float = MAP_SIZE,
) -> dict[str, Any]:
    """Predict one engine MOVE action for `drone` toward (target_x, target_y)."""
    start_x = float(drone["x"])
    start_y = float(drone["y"])
    battery = float(drone["battery"])
    storms_list = list(storms)
    nfzs_list = _active_nfzs_only(list(active_nfzs))

    storm_start = in_storm(start_x, start_y, storms_list)
    nfz_start = in_nfz(start_x, start_y, nfzs_list)
    eff_speed = (
        _drone_max_speed(drone)
        * (STORM_SPEED_MULT if storm_start else 1.0)
        * (NFZ_SPEED_MULT if nfz_start else 1.0)
    )
    dx = float(target_x) - start_x
    dy = float(target_y) - start_y
    dist_to_target = math.hypot(dx, dy)
    wx = float(wind.get("vx", 0.0))
    wy = float(wind.get("vy", 0.0))
    if dist_to_target > 1e-6:
        step_len = min(dist_to_target, eff_speed)
        ux = dx / dist_to_target
        uy = dy / dist_to_target
        move_dx = ux * step_len + WIND_DRIFT_FACTOR * wx
        move_dy = uy * step_len + WIND_DRIFT_FACTOR * wy
    else:
        move_dx = WIND_DRIFT_FACTOR * wx
        move_dy = WIND_DRIFT_FACTOR * wy

    nx = max(0.0, min(map_size, start_x + move_dx))
    ny = max(0.0, min(map_size, start_y + move_dy))
    actual_dist = math.hypot(nx - start_x, ny - start_y)

    storm_hit = bool(intersects_storm(start_x, start_y, nx, ny, storms_list))
    hit_nfz = None
    for zone in nfzs_list:
        if segment_intersects_circle(
            start_x, start_y, nx, ny, zone["x"], zone["y"], zone["radius"]
        ):
            hit_nfz = zone
            break

    drain = move_drain(drone, actual_dist, storm_hit, hit_nfz is not None)
    at_hub_after = find_dock_hub(nx, ny, hubs) is not None
    new_battery, crashed = apply_battery_drain(battery, drain, at_hub_after)

    return {
        "x": nx,
        "y": ny,
        "actual_dist": actual_dist,
        "drain": drain,
        "battery": new_battery,
        "crashed": crashed,
        "storm_hit": storm_hit,
        "nfz_hit": hit_nfz is not None,
        "nfz_id": hit_nfz["id"] if hit_nfz is not None else None,
        "at_hub": at_hub_after,
        "dist_to_target": math.hypot(target_x - nx, target_y - ny),
    }


def predict_idle(
    drone: dict[str, Any],
    *,
    storms: Sequence[dict[str, Any]],
    active_nfzs: Sequence[dict[str, Any]],
    hubs: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Predict one IDLE action (docked: no drain; airborne: hover drain)."""
    x = float(drone["x"])
    y = float(drone["y"])
    battery = float(drone["battery"])
    storms_list = list(storms)
    nfzs_list = _active_nfzs_only(list(active_nfzs))
    at_hub = find_dock_hub(x, y, hubs) is not None
    if at_hub:
        return {
            "drain": 0.0,
            "battery": battery,
            "crashed": False,
            "nfz_hit": False,
            "at_hub": True,
            "status": "DOCKED",
        }
    nfz_hit = in_nfz(x, y, nfzs_list)
    drain = hover_drain(in_storm(x, y, storms_list), nfz_hit)
    new_battery, crashed = apply_battery_drain(battery, drain, False)
    return {
        "drain": drain,
        "battery": new_battery,
        "crashed": crashed,
        "nfz_hit": nfz_hit,
        "at_hub": False,
        "status": "CRASHED" if crashed else "HOVER",
    }


def predict_deliver(
    drone: dict[str, Any],
    order: dict[str, Any],
    *,
    tick: int,
    storms: Sequence[dict[str, Any]],
    active_nfzs: Sequence[dict[str, Any]],
    hubs: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Predict one DELIVER action for `order` from the drone's current position.

    Assumes the caller verified the drone carries the order and is within
    delivery radius. Returns whether the order is delivered before any crash.
    """
    x = float(drone["x"])
    y = float(drone["y"])
    battery = float(drone["battery"])
    storms_list = list(storms)
    nfzs_list = _active_nfzs_only(list(active_nfzs))
    at_hub = find_dock_hub(x, y, hubs) is not None
    nfz_hit = (not at_hub) and in_nfz(x, y, nfzs_list)
    drain = deliver_drain(
        at_hub,
        in_storm(x, y, storms_list) if not at_hub else False,
        nfz_hit,
    )

    if not at_hub and (battery + 1e-6) < drain:
        new_battery, crashed = apply_battery_drain(battery, drain, False)
        return {
            "delivered": False,
            "drain": drain,
            "battery": new_battery,
            "crashed": crashed,
            "nfz_hit": nfz_hit,
            "freshness": freshness_at(order, tick),
        }

    delivered = True
    freshness = freshness_at(order, tick)
    if at_hub:
        return {
            "delivered": delivered,
            "drain": 0.0,
            "battery": battery,
            "crashed": False,
            "nfz_hit": False,
            "freshness": freshness,
        }
    new_battery, crashed = apply_battery_drain(battery, drain, False)
    return {
        "delivered": delivered,
        "drain": drain,
        "battery": new_battery,
        "crashed": crashed,
        "nfz_hit": nfz_hit,
        "freshness": freshness,
    }


class WorldPredictor:
    """Online environment predictor updated from `config` and per-tick `state`."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.tick: int = 0
        self.map_size: float = MAP_SIZE
        self.max_ticks: int = 240

        self._hubs: list[dict[str, Any]] = []
        self._hub_map: dict[str, dict[str, Any]] = {}
        self._wind_schedule: dict[int, tuple[float, float]] = {}
        self._current_wind: dict[str, float] = {"vx": 0.0, "vy": 0.0}

        # id -> storm current state
        self._storms: dict[str, dict[str, Any]] = {}
        # id -> storm surge metadata
        self._surge_meta: dict[str, dict[str, Any]] = {}
        # id -> known NFZ window
        self._nfz_knowledge: dict[str, dict[str, Any]] = {}
        # id -> known blackout window
        self._blackout_knowledge: dict[str, dict[str, Any]] = {}
        self._hub_power_current: dict[str, dict[str, Any]] = {}
        self._recon_zones: list[dict[str, Any]] = []
        self._orders: list[dict[str, Any]] = []
        self._drones: list[dict[str, Any]] = []
        self._state: dict[str, Any] | None = None
        self._storm_cache: dict[int, list[dict[str, Any]]] = {}
        self._storm_now_cache: list[dict[str, Any]] | None = None
        self._wind_at_cache: dict[int, dict[str, float]] = {}

        if config is not None:
            self._load_config(config)
        if state is not None:
            self.update(state)

    # ------------------------------------------------------------------ config/state ingestion
    def _load_config(self, config: dict[str, Any]) -> None:
        self.map_size = float(config.get("map_size", MAP_SIZE))
        self.max_ticks = int(config.get("max_ticks", self.max_ticks))
        self._hubs = [
            {
                "id": h["id"],
                "x": float(h["x"]),
                "y": float(h["y"]),
                "charge_pads": int(h.get("charge_pads", 0)),
            }
            for h in config.get("hubs", [])
        ]
        self._hub_map = {h["id"]: h for h in self._hubs}

        for entry in config.get("initial_wind_forecast", []):
            self._wind_schedule[int(entry["tick"])] = (
                float(entry["vx"]),
                float(entry["vy"]),
            )
        if self._wind_schedule:
            first_tick = min(self._wind_schedule)
            vx, vy = self._wind_schedule[first_tick]
            self._current_wind = {"vx": vx, "vy": vy}
            self._wind_schedule[0] = (vx, vy)

        self._ingest_storms(config.get("initial_storms", []))
        for b in config.get("initial_hub_blackouts", []):
            self._remember_blackout(b)
        self._recon_zones = [dict(rz) for rz in config.get("initial_recon_zones", [])]
        self._drones = [dict(d) for d in config.get("drones", [])]

    def update(self, state: dict[str, Any]) -> None:
        """Ingest the latest online observation and refresh predictions."""
        self._state = state
        self.tick = int(state.get("tick", self.tick))
        self.map_size = float(state.get("map_size", self.map_size))
        self.max_ticks = int(state.get("max_ticks", self.max_ticks))

        if "hubs" in state and state["hubs"]:
            self._hubs = [
                {
                    "id": h["id"],
                    "x": float(h["x"]),
                    "y": float(h["y"]),
                    "charge_pads": int(h.get("charge_pads", 0)),
                }
                for h in state["hubs"]
            ]
            self._hub_map = {h["id"]: h for h in self._hubs}
            for h in state["hubs"]:
                if "power_status" in h:
                    self._hub_power_current[h["id"]] = {
                        "power_status": h.get("power_status", "ONLINE"),
                        "blackout_in": h.get("blackout_in"),
                        "blackout_end": h.get("blackout_end"),
                    }

        wind = state.get("wind", {})
        self._current_wind = {
            "vx": float(wind.get("vx", 0.0)),
            "vy": float(wind.get("vy", 0.0)),
        }
        # The effective observed wind persists unless a future schedule entry changes it.
        self._wind_schedule[self.tick] = (
            self._current_wind["vx"],
            self._current_wind["vy"],
        )
        for entry in state.get("wind_forecast", []):
            entry_tick = int(entry["tick"])
            # Do not overwrite a current observed tick with stale schedule data.
            if entry_tick > self.tick:
                self._wind_schedule[entry_tick] = (
                    float(entry["vx"]),
                    float(entry["vy"]),
                )

        self._ingest_storms(state.get("storms", []))

        for zone in state.get("no_fly_zones", []):
            self._remember_nfz(zone)
        for b in state.get("hub_blackouts", []):
            self._remember_blackout(b)

        self._recon_zones = [dict(rz) for rz in state.get("recon_zones", [])]
        self._orders = [dict(o) for o in state.get("orders", [])]
        self._drones = [dict(d) for d in state.get("drones", [])]
        self._storm_cache.clear()
        self._storm_now_cache = None
        self._wind_at_cache.clear()

    def _ingest_storms(self, storms: Sequence[dict[str, Any]]) -> None:
        for s in storms:
            sid = str(s["id"])
            prev = self._storms.get(sid)
            meta = self._surge_meta.setdefault(
                sid,
                {
                    "warn_first_tick": None,
                    "start_tick": None,
                    "end_tick": None,
                    "active": False,
                    "target_radius": None,
                },
            )
            status = str(s.get("surge_status", "CALM"))
            target_radius = s.get("target_radius")
            base_radius = float(s.get("base_radius", s.get("radius", 0.0)))

            if status == "WARNING":
                # First observed warning tick starts the 10-tick warning window.
                if meta["warn_first_tick"] is None or (
                    prev is not None and prev.get("surge_status") != "WARNING"
                ):
                    meta["warn_first_tick"] = self.tick
                if meta["start_tick"] is None:
                    meta["start_tick"] = meta["warn_first_tick"] + STORM_SURGE_WARNING_TICKS
                if target_radius is not None:
                    meta["target_radius"] = float(target_radius)
            elif status == "SURGE":
                if meta["start_tick"] is None or (
                    prev is not None and prev.get("surge_status") != "SURGE"
                ):
                    meta["start_tick"] = self.tick
                meta["active"] = True
                if target_radius is not None:
                    meta["target_radius"] = float(target_radius)
            else:  # CALM
                if prev is not None and prev.get("surge_status") == "SURGE":
                    meta["active"] = False
                    meta["end_tick"] = self.tick - 1
                    meta["warn_first_tick"] = None
                    meta["start_tick"] = None
                    meta["target_radius"] = None
                elif prev is not None and prev.get("surge_status") == "WARNING":
                    meta["warn_first_tick"] = None
                    meta["start_tick"] = None
                    meta["target_radius"] = None

            self._storms[sid] = {
                "id": sid,
                "x": float(s["x"]),
                "y": float(s["y"]),
                "vx": float(s.get("vx", 0.0)),
                "vy": float(s.get("vy", 0.0)),
                "radius": float(s.get("radius", base_radius)),
                "base_radius": base_radius,
                "surge_status": status,
                "target_radius": float(target_radius)
                if target_radius is not None
                else base_radius,
            }

    def _remember_nfz(self, zone: dict[str, Any]) -> None:
        zid = str(zone["id"])
        self._nfz_knowledge[zid] = {
            "id": zid,
            "x": float(zone["x"]),
            "y": float(zone["y"]),
            "radius": float(zone["radius"]),
            "warn_tick": int(zone["warn_tick"]),
            "start_tick": int(zone["start_tick"]),
            "end_tick": int(zone["end_tick"]),
        }

    def _remember_blackout(self, blackout: dict[str, Any]) -> None:
        bid = str(blackout["id"])
        self._blackout_knowledge[bid] = {
            "id": bid,
            "hub_id": str(blackout["hub_id"]),
            "warn_tick": int(blackout["warn_tick"]),
            "start_tick": int(blackout["start_tick"]),
            "end_tick": int(blackout["end_tick"]),
        }

    # ------------------------------------------------------------------ environment at tick
    def wind_at(self, tick: int) -> dict[str, float]:
        """Predict wind vector at `tick` using latest known schedule entry <= tick."""
        tick = int(tick)
        if tick < self.tick:
            tick = self.tick
        if tick == self.tick:
            return self._current_wind
        cached = self._wind_at_cache.get(tick)
        if cached is not None:
            return cached
        best_tick = None
        best_val = None
        for entry_tick, vec in self._wind_schedule.items():
            if entry_tick <= tick and (best_tick is None or entry_tick > best_tick):
                best_tick = entry_tick
                best_val = vec
        if best_val is None:
            result = self._current_wind
        else:
            result = {"vx": best_val[0], "vy": best_val[1]}
        self._wind_at_cache[tick] = result
        return result

    def _predicted_radius(
        self,
        sid: str,
        base_radius: float,
        tick: int,
    ) -> tuple[float, str, float]:
        meta = self._surge_meta.get(sid, {})
        target = meta.get("target_radius")
        start = meta.get("start_tick")
        active = bool(meta.get("active"))
        if target is None:
            target = base_radius
        if start is not None and (active or tick >= start):
            ramp = min(1.0, max(0.0, (tick - start) / SURGE_RAMP_TICKS))
            # End time is unknown online: hold surged radius once ramped up.
            rad = max(base_radius, base_radius + (float(target) - base_radius) * ramp)
            status = "SURGE"
            return rad, status, float(target)
        if start is not None and tick < start:
            warn_first = meta.get("warn_first_tick")
            status = (
                "WARNING"
                if warn_first is not None and tick >= warn_first
                else "CALM"
            )
            return base_radius, status, float(target)
        return base_radius, "CALM", base_radius

    def storms_at(self, tick: int) -> list[dict[str, Any]]:
        """Predict storm states at `tick` (>= current tick)."""
        tick = max(int(tick), self.tick)
        if tick == self.tick:
            if self._storm_now_cache is None:
                self._storm_now_cache = [dict(s) for s in self._storms.values()]
            return self._storm_now_cache
        cached = self._storm_cache.get(tick)
        if cached is not None:
            return cached

        sim: dict[str, dict[str, Any]] = {
            sid: dict(s) for sid, s in self._storms.items()
        }
        for t in range(self.tick + 1, tick + 1):
            wind = self.wind_at(t)
            for sid, s in sim.items():
                nx = s["x"] + s["vx"] + STORM_WIND_COUPLING * wind["vx"]
                ny = s["y"] + s["vy"] + STORM_WIND_COUPLING * wind["vy"]
                if nx < 0.0:
                    nx = -nx
                    if s["vx"] < 0.0:
                        s["vx"] = -s["vx"]
                elif nx > self.map_size:
                    nx = 2.0 * self.map_size - nx
                    if s["vx"] > 0.0:
                        s["vx"] = -s["vx"]
                if ny < 0.0:
                    ny = -ny
                    if s["vy"] < 0.0:
                        s["vy"] = -s["vy"]
                elif ny > self.map_size:
                    ny = 2.0 * self.map_size - ny
                    if s["vy"] > 0.0:
                        s["vy"] = -s["vy"]
                s["x"] = max(0.0, min(self.map_size, nx))
                s["y"] = max(0.0, min(self.map_size, ny))
                rad, status, target = self._predicted_radius(
                    sid, s["base_radius"], t
                )
                s["radius"] = rad
                s["surge_status"] = status
                s["target_radius"] = target

        result = [dict(s) for s in sim.values()]
        self._storm_cache[tick] = result
        return result

    def visible_nfzs_at(self, tick: int) -> list[dict[str, Any]]:
        """Predict NFZ observations visible at `tick` (WARNING or ACTIVE)."""
        tick = int(tick)
        out: list[dict[str, Any]] = []
        for zone in self._nfz_knowledge.values():
            if zone["warn_tick"] <= tick <= zone["end_tick"]:
                out.append(
                    {
                        **zone,
                        "status": "ACTIVE" if tick >= zone["start_tick"] else "WARNING",
                    }
                )
        return out

    def active_nfzs_at(self, tick: int) -> list[dict[str, Any]]:
        """Predict active NFZs at `tick`."""
        tick = int(tick)
        return [
            {**zone, "status": "ACTIVE"}
            for zone in self._nfz_knowledge.values()
            if zone["start_tick"] <= tick <= zone["end_tick"]
        ]

    def visible_blackouts_at(self, tick: int) -> list[dict[str, Any]]:
        """Predict visible blackout observations at `tick`."""
        tick = int(tick)
        out: list[dict[str, Any]] = []
        for b in self._blackout_knowledge.values():
            if b["warn_tick"] <= tick <= b["end_tick"]:
                out.append(
                    {
                        **b,
                        "status": "OUTAGE" if tick >= b["start_tick"] else "WARNING",
                    }
                )
        return out

    def hub_power_at(self, hub_id: str, tick: int) -> dict[str, Any]:
        """Predict hub power status at `tick` (OUTAGE / WARNING / ONLINE)."""
        tick = int(tick)
        for b in self._blackout_knowledge.values():
            if b["hub_id"] != hub_id:
                continue
            if b["start_tick"] <= tick <= b["end_tick"]:
                return {
                    "power_status": "OUTAGE",
                    "blackout_in": 0,
                    "blackout_end": b["end_tick"],
                }
        for b in self._blackout_knowledge.values():
            if b["hub_id"] != hub_id:
                continue
            if b["warn_tick"] <= tick < b["start_tick"]:
                return {
                    "power_status": "WARNING",
                    "blackout_in": b["start_tick"] - tick,
                    "blackout_end": b["end_tick"],
                }
        return {"power_status": "ONLINE", "blackout_in": None, "blackout_end": None}

    def hub_power_map_at(self, tick: int) -> dict[str, dict[str, Any]]:
        """Predict power status for all known hubs at `tick`."""
        return {h["id"]: self.hub_power_at(h["id"], tick) for h in self._hubs}

    def predicted_state_at(self, tick: int) -> PredictedState:
        """Convenience aggregate prediction at `tick`."""
        return PredictedState(
            tick=int(tick),
            wind=self.wind_at(tick),
            storms=self.storms_at(tick),
            active_nfzs=self.active_nfzs_at(tick),
            hub_power=self.hub_power_map_at(tick),
        )

    # ------------------------------------------------------------------ action-level prediction
    def predict_move(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Predict MOVE at `tick` (default current tick) using predicted environment."""
        t = self.tick if tick is None else max(int(tick), self.tick)
        return predict_move(
            drone,
            target_x,
            target_y,
            wind=self.wind_at(t),
            storms=self.storms_at(t),
            active_nfzs=self.active_nfzs_at(t),
            hubs=self._hubs,
            map_size=self.map_size,
        )

    def predict_idle(
        self,
        drone: dict[str, Any],
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Predict IDLE at `tick` (default current tick)."""
        t = self.tick if tick is None else max(int(tick), self.tick)
        return predict_idle(
            drone,
            storms=self.storms_at(t),
            active_nfzs=self.active_nfzs_at(t),
            hubs=self._hubs,
        )

    def predict_deliver(
        self,
        drone: dict[str, Any],
        order: dict[str, Any],
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Predict DELIVER at `tick` (default current tick)."""
        t = self.tick if tick is None else max(int(tick), self.tick)
        return predict_deliver(
            drone,
            order,
            tick=t,
            storms=self.storms_at(t),
            active_nfzs=self.active_nfzs_at(t),
            hubs=self._hubs,
        )

    def simulate_direct_move(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        *,
        tick: int | None = None,
        max_ticks: int = 60,
        stop_radius: float = 1e-6,
    ) -> dict[str, Any]:
        """Roll out repeated MOVE actions toward a fixed target.

        Uses predicted wind/storms/NFZs at each tick and stops when within
        `stop_radius` of the target, when crashed, or after `max_ticks` steps.
        Returns path, battery use, hazard hits, and reach status.
        """
        sim = dict(drone)
        t = self.tick if tick is None else max(int(tick), self.tick)
        start_tick = t
        path: list[dict[str, Any]] = [
            {
                "tick": t,
                "x": float(sim["x"]),
                "y": float(sim["y"]),
                "battery": float(sim["battery"]),
            }
        ]
        total_drain = 0.0
        storm_ticks = 0
        nfz_hits = 0
        crashed = bool(sim.get("crashed", False))
        steps = 0

        while steps < max_ticks and not crashed and t < self.max_ticks:
            if distance(sim["x"], sim["y"], target_x, target_y) <= stop_radius:
                break
            res = self.predict_move(sim, target_x, target_y, tick=t)
            sim["x"] = res["x"]
            sim["y"] = res["y"]
            sim["battery"] = res["battery"]
            crashed = bool(res["crashed"])
            total_drain += res["drain"]
            if res["storm_hit"]:
                storm_ticks += 1
            if res["nfz_hit"]:
                nfz_hits += 1
            steps += 1
            t += 1
            path.append(
                {
                    "tick": t,
                    "x": res["x"],
                    "y": res["y"],
                    "battery": res["battery"],
                    "drain": res["drain"],
                    "storm_hit": res["storm_hit"],
                    "nfz_hit": res["nfz_hit"],
                    "crashed": res["crashed"],
                }
            )

        reached = (not crashed) and (
            distance(sim["x"], sim["y"], target_x, target_y) <= stop_radius
        )
        return {
            "reached": reached,
            "ticks": steps,
            "start_tick": start_tick,
            "end_tick": t,
            "x": float(sim["x"]),
            "y": float(sim["y"]),
            "final_battery": float(sim["battery"]),
            "battery_used": total_drain,
            "crashed": crashed,
            "storm_ticks": storm_ticks,
            "nfz_hits": nfz_hits,
            "path": path,
        }

    # ------------------------------------------------------------------ v2 helpers
    @property
    def hubs(self) -> list[dict[str, Any]]:
        """Known hub layout (id/x/y/charge_pads) used for route reserve checks."""
        return [dict(h) for h in self._hubs]

    def estimate_direct_route(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        *,
        tick: int | None = None,
        payload_weight: float | None = None,
        sample_count: int = 7,
    ) -> dict[str, Any]:
        """Estimate direct-route time/energy using predicted hazards."""
        t = self.tick if tick is None else int(tick)
        return estimate_direct_route(
            drone,
            target_x,
            target_y,
            tick=t,
            predictor=self,
            payload_weight=payload_weight,
            sample_count=sample_count,
        )

    def evaluate_safe_pads(
        self,
        drone: dict[str, Any],
        *,
        tick: int | None = None,
        payload_weight: float | None = None,
        reserve_margin: float = 1.0,
        reserve_energy_factor: float = 1.0,
        x: float | None = None,
        y: float | None = None,
        battery: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate reachable/safe pads for reserve checks."""
        t = self.tick if tick is None else int(tick)
        sim = dict(drone)
        if x is not None:
            sim["x"] = float(x)
        if y is not None:
            sim["y"] = float(y)
        if battery is not None:
            sim["battery"] = float(battery)
        return evaluate_safe_pads(
            sim,
            tick=t,
            predictor=self,
            payload_weight=payload_weight,
            reserve_margin=reserve_margin,
            reserve_energy_factor=reserve_energy_factor,
        )

    def simulate_route(
        self,
        drone: dict[str, Any],
        waypoints: Sequence[tuple[float, float]],
        *,
        start_tick: int | None = None,
        max_ticks: int | None = None,
        stop_radius: float = 2.0,
        waypoint_tolerance: float | None = None,
        payload_weight: float | None = None,
        require_reserve: bool = True,
        reserve_margin: float = 1.0,
        reserve_energy_factor: float = 1.0,
        reserve_every_tick: bool = True,
        reserve_sample_count: int = 5,
    ) -> dict[str, Any]:
        """Simulate repeated MOVE actions along waypoints with predicted hazards."""
        return simulate_route(
            drone,
            waypoints,
            predictor=self,
            start_tick=start_tick,
            max_ticks=max_ticks,
            stop_radius=stop_radius,
            waypoint_tolerance=waypoint_tolerance,
            payload_weight=payload_weight,
            require_reserve=require_reserve,
            reserve_margin=reserve_margin,
            reserve_energy_factor=reserve_energy_factor,
            reserve_every_tick=reserve_every_tick,
            reserve_sample_count=reserve_sample_count,
        )


# ---------------------------------------------------------------------- v2 route simulation
def _distance_point_to_segment(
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


def _route_visible_nfzs_at(
    predictor: WorldPredictor, tick: int
) -> list[dict[str, Any]]:
    try:
        return list(predictor.visible_nfzs_at(tick))
    except Exception:
        return []


def estimate_direct_route(
    drone: dict[str, Any],
    target_x: float,
    target_y: float,
    *,
    tick: int,
    predictor: WorldPredictor,
    payload_weight: float | None = None,
    sample_count: int = 7,
) -> dict[str, Any]:
    """Conservative direct-route estimate under predicted wind/storm/surge/NFZ.

    Returns `energy` (conservative battery drain), `eta` (ticks), storm
    exposure fraction, and whether a visible NFZ intersects the direct segment
    during the estimated travel window. Used for fast per-tick reserve checks;
    full collision-accurate accounting is provided by `simulate_route`.
    """
    x = float(drone["x"])
    y = float(drone["y"])
    tx = float(target_x)
    ty = float(target_y)
    dist = distance(x, y, tx, ty)
    payload = (
        float(drone.get("payload_weight", 0.0))
        if payload_weight is None
        else float(payload_weight)
    )
    if dist <= 1e-6:
        return {
            "distance": 0.0,
            "eta": 0,
            "energy": 0.0,
            "storm_exposure_frac": 0.0,
            "nfz_blocked": False,
            "payload_weight": payload,
            "start_tick": int(tick),
            "end_tick": int(tick),
        }
    max_ticks = max(1, int(predictor.max_ticks))
    t = int(tick)
    storms_now = predictor.storms_at(t)
    start_in_storm = in_storm(x, y, storms_now)
    max_speed = max(1.0, _drone_max_speed(drone))
    speed = max_speed * (STORM_SPEED_MULT if start_in_storm else 1.0)
    wind = predictor.wind_at(t)
    wind_mag = math.hypot(
        float(wind.get("vx", 0.0)), float(wind.get("vy", 0.0))
    )
    # Conservative headwind-adjusted speed gives an upper bound on ticks.
    eff_speed = max(1.0, speed - WIND_DRIFT_FACTOR * wind_mag)
    steps = max(1, int(math.ceil(dist / eff_speed)))
    end_tick = min(max_ticks - 1, t + steps)

    samples = max(3, int(sample_count))
    exposed = 0
    for idx in range(samples):
        frac = float(idx) / float(samples - 1)
        px = x + (tx - x) * frac
        py = y + (ty - y) * frac
        sample_t = min(
            max_ticks - 1, t + int(round(steps * frac))
        )
        storms = predictor.storms_at(sample_t)
        if in_storm(px, py, storms):
            exposed += 1
    exposure_frac = float(exposed) / float(samples)

    base_drain = _drone_base_drain(drone)
    base_energy = (
        base_drain * steps
        + DIST_DRAIN_COEFF * dist
        + WEIGHT_DRAIN_COEFF * payload * steps
    )
    energy = base_energy * (
        1.0 + (STORM_BATTERY_MULT - 1.0) * exposure_frac
    )
    # Small deterministic safety factor for approximation error.
    energy *= 1.05

    nfz_blocked = False
    check_ticks = {
        t,
        min(max_ticks - 1, t + steps // 2),
        end_tick,
    }
    for check_t in sorted(check_ticks):
        for zone in _route_visible_nfzs_at(predictor, check_t):
            if segment_intersects_circle(
                x,
                y,
                tx,
                ty,
                float(zone["x"]),
                float(zone["y"]),
                max(0.0, float(zone["radius"])),
            ):
                nfz_blocked = True
                break
        if nfz_blocked:
            break
    if nfz_blocked:
        # Reserve estimate accounts conservatively for an NFZ detour instead
        # of treating the pad as unreachable (avoids deadlock for escapes).
        energy = energy * 1.25 + NFZ_EXTRA_DRAIN
    return {
        "distance": dist,
        "eta": steps,
        "end_tick": t + steps,
        "energy": float(energy),
        "storm_exposure_frac": exposure_frac,
        "nfz_blocked": bool(nfz_blocked),
        "payload_weight": payload,
        "start_tick": t,
    }


def _hub_is_in_visible_nfz(
    hub_x: float,
    hub_y: float,
    predictor: WorldPredictor,
    tick: int,
) -> bool:
    for zone in _route_visible_nfzs_at(predictor, tick):
        if distance(
            hub_x, hub_y, float(zone["x"]), float(zone["y"])
        ) <= max(0.0, float(zone["radius"])):
            return True
    return False


def evaluate_safe_pads(
    drone: dict[str, Any],
    *,
    tick: int,
    predictor: WorldPredictor,
    payload_weight: float | None = None,
    reserve_margin: float = 1.0,
    reserve_energy_factor: float = 1.0,
    sample_count: int = 5,
) -> dict[str, Any]:
    """Evaluate all hubs as safe-pad reserve targets from current state.

    A hub is a viable reserve pad if direct predicted travel does not cross a
    visible NFZ and the battery covers estimated route energy multiplied by
    `reserve_energy_factor` plus `reserve_margin`. Preference ranks storm-free
    hubs, then powered hubs, then energy/time.
    """
    x = float(drone["x"])
    y = float(drone["y"])
    battery = float(drone.get("battery", 0.0))
    t = int(tick)
    max_ticks = max(1, int(predictor.max_ticks))
    options: list[dict[str, Any]] = []
    for hub in predictor.hubs:
        hx = float(hub["x"])
        hy = float(hub["y"])
        hub_id = str(hub.get("id", ""))
        dist = distance(x, y, hx, hy)
        if dist <= HUB_DOCK_RADIUS:
            energy = 0.0
            eta = 0
            end_tick = min(max_ticks - 1, t)
            storm_exposure_frac = 0.0
            hub_nfz_unsafe = _hub_is_in_visible_nfz(
                hx, hy, predictor, t
            ) or _hub_is_in_visible_nfz(
                hx, hy, predictor, end_tick
            )
            nfz_blocked = hub_nfz_unsafe
        else:
            estimate = estimate_direct_route(
                drone,
                hx,
                hy,
                tick=t,
                predictor=predictor,
                payload_weight=payload_weight,
                sample_count=sample_count,
            )
            energy = float(estimate["energy"])
            eta = int(estimate["eta"])
            end_tick = min(max_ticks - 1, t + eta)
            storm_exposure_frac = float(
                estimate["storm_exposure_frac"]
            )
            hub_nfz_unsafe = _hub_is_in_visible_nfz(
                hx, hy, predictor, t
            ) or _hub_is_in_visible_nfz(hx, hy, predictor, end_tick)
            nfz_blocked = bool(estimate["nfz_blocked"])
        arrival_tick = min(max_ticks - 1, t + int(eta))
        storms_arrival = predictor.storms_at(arrival_tick)
        storm_covered = in_storm(hx, hy, storms_arrival)
        if dist <= HUB_DOCK_RADIUS:
            storm_covered = in_storm(hx, hy, predictor.storms_at(t))
        power = predictor.hub_power_at(hub_id, arrival_tick)
        powered = power.get("power_status", "ONLINE") != "OUTAGE"
        within_horizon = t + int(eta) <= max_ticks
        required_energy = float(energy) * max(0.0, float(reserve_energy_factor))
        reachable = bool(
            within_horizon
            and not hub_nfz_unsafe
            and battery + 1e-9 >= required_energy + float(reserve_margin)
        )
        options.append(
            {
                "hub_id": hub_id,
                "x": hx,
                "y": hy,
                "reachable": reachable,
                "energy": float(energy),
                "required_energy": float(required_energy),
                "eta": int(eta),
                "available_battery": float(battery),
                "reserve_margin": float(battery - required_energy),
                "storm_covered": bool(storm_covered),
                "storm_exposure_frac": storm_exposure_frac,
                "powered": bool(powered),
                "power_status_at_arrival": str(
                    power.get("power_status", "ONLINE")
                ),
                "nfz_blocked": bool(nfz_blocked),
            }
        )
    options.sort(
        key=lambda item: (
            0 if item["reachable"] else 1,
            0 if not item["storm_covered"] else 1,
            0 if item["powered"] else 1,
            round(float(item["energy"]), 6),
            int(item["eta"]),
            item["hub_id"],
        )
    )
    reachable_options = [opt for opt in options if opt["reachable"]]
    best = reachable_options[0] if reachable_options else None
    return {
        "tick": t,
        "options": options,
        "reachable": reachable_options,
        "best": best,
        "reserve_feasible": bool(reachable_options),
        "alternate_pad_reachable": len(reachable_options) >= 2,
        "reachable_ids": [opt["hub_id"] for opt in reachable_options],
    }


def simulate_route(
    drone: dict[str, Any],
    waypoints: Sequence[tuple[float, float]],
    *,
    predictor: WorldPredictor,
    start_tick: int | None = None,
    max_ticks: int | None = None,
    stop_radius: float = 2.0,
    waypoint_tolerance: float | None = None,
    payload_weight: float | None = None,
    require_reserve: bool = True,
    reserve_margin: float = 1.0,
    reserve_energy_factor: float = 1.0,
    reserve_every_tick: bool = True,
    reserve_sample_count: int = 5,
) -> dict[str, Any]:
    """Simulate repeated engine MOVE actions along a waypoint sequence.

    Uses `WorldPredictor` predicted wind/storm drift/surge/NFZ each tick. When
    `require_reserve` is true, every simulated tick (including arrival) must
    retain conservative reserve from the post-move position/battery to at
    least one safe pad (storm-free/powered preferred, alternate pads tracked).
    Returned `actions` can be replayed verbatim in `SimulationEngine`.
    """
    wps = [
        (float(wp[0]), float(wp[1]))
        for wp in waypoints
        if wp is not None and len(wp) >= 2
    ]
    t0 = predictor.tick if start_tick is None else int(start_tick)
    t = t0
    sim = dict(drone)
    sim["x"] = float(drone["x"])
    sim["y"] = float(drone["y"])
    sim["battery"] = float(drone["battery"])
    if payload_weight is not None:
        sim["payload_weight"] = float(payload_weight)
    else:
        sim["payload_weight"] = float(drone.get("payload_weight", 0.0))
    max_steps = (
        max(1, int(max_ticks))
        if max_ticks is not None
        else max(1, int(predictor.max_ticks) - t0)
    )
    tol = (
        max(float(stop_radius), 8.0)
        if waypoint_tolerance is None
        else max(float(stop_radius), float(waypoint_tolerance))
    )
    path: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    total_drain = 0.0
    storm_ticks = 0
    nfz_hits = 0
    crashed = False
    steps = 0
    wp_index = 0
    reserve_failed = False
    reserve_failed_tick: int | None = None
    min_reserve_margin: float | None = None
    last_pad_check: dict[str, Any] | None = None
    min_reachable_pad_count: int | None = None
    reached = False

    def _current_tolerance() -> float:
        return stop_radius if wp_index >= len(wps) - 1 else tol

    def _advance_waypoints() -> None:
        nonlocal wp_index, reached
        while wp_index < len(wps):
            wx, wy = wps[wp_index]
            if distance(sim["x"], sim["y"], wx, wy) <= _current_tolerance():
                wp_index += 1
            else:
                break
        if wp_index >= len(wps):
            reached = True

    if not wps:
        reached = True
    else:
        _advance_waypoints()

    def _check_reserve(check_tick: int) -> None:
        nonlocal reserve_failed, reserve_failed_tick
        nonlocal min_reserve_margin, last_pad_check, min_reachable_pad_count
        if not require_reserve:
            return
        pad_info = evaluate_safe_pads(
            sim,
            tick=min(check_tick, max(1, predictor.max_ticks) - 1),
            predictor=predictor,
            payload_weight=payload_weight,
            reserve_margin=reserve_margin,
            reserve_energy_factor=reserve_energy_factor,
            sample_count=reserve_sample_count,
        )
        last_pad_check = pad_info
        reachable_count = len(pad_info.get("reachable", []))
        if min_reachable_pad_count is None or reachable_count < min_reachable_pad_count:
            min_reachable_pad_count = reachable_count
        best = pad_info.get("best")
        if best is not None:
            margin = float(best["reserve_margin"])
            if min_reserve_margin is None or margin < min_reserve_margin:
                min_reserve_margin = margin
        else:
            min_reserve_margin = -1.0
        if reserve_every_tick and not pad_info.get("reserve_feasible", False):
            reserve_failed = True
            if reserve_failed_tick is None:
                reserve_failed_tick = check_tick

    if require_reserve:
        _check_reserve(t0)

    while not reached and not crashed:
        if steps >= max_steps or t >= predictor.max_ticks:
            break
        if reserve_failed and reserve_every_tick:
            break
        wx, wy = wps[wp_index]
        res = predictor.predict_move(sim, wx, wy, tick=t)
        actions.append(
            {"type": "MOVE", "x": wx, "y": wy}
        )
        sim["x"] = float(res["x"])
        sim["y"] = float(res["y"])
        sim["battery"] = float(res["battery"])
        sim["status"] = "CRASHED" if res["crashed"] else "MOVING"
        total_drain += float(res["drain"])
        if res["storm_hit"]:
            storm_ticks += 1
        if res["nfz_hit"]:
            nfz_hits += 1
        crashed = bool(res["crashed"])
        steps += 1
        t += 1
        path.append(
            {
                "tick": t,
                "x": float(res["x"]),
                "y": float(res["y"]),
                "battery": float(res["battery"]),
                "drain": float(res["drain"]),
                "storm_hit": bool(res["storm_hit"]),
                "nfz_hit": bool(res["nfz_hit"]),
                "crashed": bool(res["crashed"]),
                "target_x": wx,
                "target_y": wy,
            }
        )
        if crashed:
            break
        if require_reserve and reserve_every_tick:
            _check_reserve(min(t, max(1, predictor.max_ticks) - 1))
            if reserve_failed:
                break
        if not reached:
            _advance_waypoints()
    if require_reserve and not reserve_every_tick:
        _check_reserve(min(t, max(1, predictor.max_ticks) - 1))

    feasible = bool(
        reached
        and not crashed
        and nfz_hits == 0
        and not (require_reserve and reserve_failed)
    )
    return {
        "reached": bool(reached),
        "feasible": feasible,
        "ticks": steps,
        "start_tick": t0,
        "end_tick": t,
        "x": float(sim["x"]),
        "y": float(sim["y"]),
        "final_battery": float(sim["battery"]),
        "battery_used": float(total_drain),
        "storm_ticks": storm_ticks,
        "nfz_hits": nfz_hits,
        "crashed": crashed,
        "path": path,
        "actions": actions,
        "waypoints": wps,
        "payload_weight": float(sim.get("payload_weight", 0.0)),
        "reserve_failed": bool(reserve_failed),
        "reserve_failed_tick": reserve_failed_tick,
        "min_reserve_margin": min_reserve_margin,
        "safe_pad_reachable": (
            bool(last_pad_check.get("reserve_feasible", False))
            if last_pad_check is not None
            else None
        ),
        "safe_pad_id": (
            last_pad_check["best"]["hub_id"]
            if last_pad_check is not None
            and last_pad_check.get("best") is not None
            else None
        ),
        "alternate_pad_reachable": (
            bool(last_pad_check.get("alternate_pad_reachable", False))
            if last_pad_check is not None
            else False
        ),
        "reachable_safe_pads": (
            list(last_pad_check.get("reachable_ids", []))
            if last_pad_check is not None
            else []
        ),
        "min_reachable_pad_count": min_reachable_pad_count,
        "last_pad_check": last_pad_check,
    }
