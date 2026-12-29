"""Reward decomposition and optional shaping for Decode the Storm training.

Core reward exactly decomposes the official scenario score (normalized by 1000):
- Delivery value (freshness-adjusted, late grace at 50%)
- On-time SLA
- Early turnaround bonus (CRITICAL/URGENT)
- Fleet safety event penalties + safety base
- Terminal energy efficiency
- Terminal reconciliation to the official engine score

Optional shaping is controlled by `RewardConfig` and multiplied by
`shaping_weight` (set 0 to disable all shaping; anneal during training).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from skyfleet.scoring import PRIORITY_WEIGHTS

from .forward_model import freshness_at
from .utils import clamp01, distance_between

SCORE_NORMALIZE = 1000.0
SAFETY_MAX_POINTS = 125.0
CRASH_SAFETY_FRACTION = 0.20
NFZ_SAFETY_FRACTION = 0.05
INVALID_SAFETY_FRACTION = 0.004
DELIVERY_VALUE_MAX = 450.0
ONTIME_SLA_MAX = 250.0
EARLY_BONUS_MAX = 60.0
EFFICIENCY_MAX = 175.0


@dataclass(frozen=True)
class RewardConfig:
    """Configuration for core reward normalization and optional shaping."""

    shaping_weight: float = 0.0  # Master multiplier; 0 disables all shaping.
    normalize: float = SCORE_NORMALIZE
    gamma: float = 0.997
    opportunity_potential_weight: float = 0.05
    progress_potential_weight: float = 0.05
    recon_potential_weight: float = 0.02
    readiness_potential_weight: float = 0.01
    deadline_miss_weight: float = 0.05
    battery_drain_weight: float = 0.02

    def with_shaping_weight(self, weight: float) -> "RewardConfig":
        return replace(self, shaping_weight=float(weight))


@dataclass
class RewardBreakdown:
    """Reward for one tick (and terminal components on the final tick)."""

    total: float
    core: float
    shaping: float
    components: dict[str, float]
    per_drone: dict[str, float]
    global_reward: float
    done: bool = False


def _order_priority_weight(order: dict[str, Any]) -> float:
    return float(PRIORITY_WEIGHTS.get(order.get("priority", "STANDARD"), 1.0))


def _order_value_norm(
    order: dict[str, Any],
    total_weighted: float,
    normalize: float,
    at_tick: int | None = None,
) -> float:
    if total_weighted <= 0.0:
        return 0.0
    tick = int(at_tick) if at_tick is not None else 0
    freshness = (
        freshness_at(order, tick)
        if order.get("perishable", False)
        else 1.0
    )
    pw = _order_priority_weight(order)
    base = float(order.get("base_reward", 0.0))
    return pw * base * freshness / total_weighted / normalize


def delivery_core_rewards(
    order_record: dict[str, Any],
    total_weighted: float,
    *,
    normalize: float = SCORE_NORMALIZE,
) -> dict[str, float]:
    """Compute normalized (divide-by-1000) core reward components for one delivery.

    `order_record` is an enriched delivered order dict (from `StepInfo.delivered_orders`),
    containing `delivered_tick`, `delivered_freshness`, `deadline_tick`, `spawn_tick`,
    `priority`, `base_reward`, and `delivery_event`.
    """
    if total_weighted <= 0.0:
        return {
            "delivery_value": 0.0,
            "ontime_sla": 0.0,
            "early_bonus": 0.0,
        }
    event = order_record.get("delivery_event", {})
    delivered_tick = order_record.get("delivered_tick")
    if delivered_tick is None:
        delivered_tick = event.get("tick", 0)
    delivered_tick = int(delivered_tick)
    deadline = int(order_record["deadline_tick"])
    spawn = int(order_record.get("spawn_tick") or 0)
    freshness = order_record.get("delivered_freshness")
    if freshness is None:
        freshness = freshness_at(order_record, delivered_tick)
    freshness = float(freshness)
    pw = _order_priority_weight(order_record)
    base = float(order_record.get("base_reward", 0.0))
    fresh_value = pw * base * freshness
    value_norm = fresh_value / total_weighted
    ontime = delivered_tick <= deadline

    delivery_value_pts = 0.0
    ontime_pts = 0.0
    early_pts = 0.0
    if ontime:
        delivery_value_pts = DELIVERY_VALUE_MAX * value_norm
        ontime_pts = ONTIME_SLA_MAX * value_norm
        if order_record.get("priority") in ("CRITICAL", "URGENT"):
            span = max(1, deadline - spawn)
            slack = clamp01((deadline - delivered_tick) / span)
            early_pts = EARLY_BONUS_MAX * value_norm * slack
    else:
        delivery_value_pts = DELIVERY_VALUE_MAX * 0.5 * value_norm

    scale = 1.0 / normalize
    return {
        "delivery_value": delivery_value_pts * scale,
        "ontime_sla": ontime_pts * scale,
        "early_bonus": early_pts * scale,
    }


def _opportunity_potential(
    obs: dict[str, Any], total_weighted: float, cfg: RewardConfig
) -> float:
    tick = int(obs.get("tick", 0))
    total = 0.0
    for order in obs.get("orders", []):
        if order.get("status") not in ("AVAILABLE", "LOADED"):
            continue
        value = _order_value_norm(order, total_weighted, cfg.normalize, tick)
        spawn = int(order.get("spawn_tick") or 0)
        deadline = int(order.get("deadline_tick") or spawn + 1)
        expire = int(order.get("expire_tick") or deadline + 1)
        expiry_window = max(1, expire - spawn)
        feasibility = clamp01((expire - tick) / expiry_window)
        status_factor = 1.0 if order.get("status") == "LOADED" else 0.8
        total += value * feasibility * status_factor
    return total


def _progress_potential(
    obs: dict[str, Any], total_weighted: float, cfg: RewardConfig
) -> float:
    tick = int(obs.get("tick", 0))
    map_size = float(obs.get("map_size", 1000.0))
    max_dist = max(1.0, map_size * 1.41421356)
    drones = {d["id"]: d for d in obs.get("drones", []) if not d.get("crashed")}
    total = 0.0
    for order in obs.get("orders", []):
        if order.get("status") != "LOADED":
            continue
        did = order.get("assigned_drone")
        drone = drones.get(did) if did is not None else None
        if drone is None:
            for d in obs.get("drones", []):
                if order["id"] in d.get("cargo", []) and not d.get("crashed"):
                    drone = d
                    break
        if drone is None:
            continue
        dist = distance_between(
            drone["x"], drone["y"], order["x"], order["y"]
        )
        progress = clamp01(1.0 - dist / max_dist)
        value = _order_value_norm(order, total_weighted, cfg.normalize, tick)
        total += value * progress
    return total


def _recon_potential(
    obs: dict[str, Any], total_weighted: float, cfg: RewardConfig
) -> float:
    tick = int(obs.get("tick", 0))
    zones = obs.get("recon_zones", [])
    if not zones:
        return 0.0
    orders = obs.get("orders", [])
    if orders and total_weighted > 0.0:
        avg_value = sum(
            _order_value_norm(o, total_weighted, cfg.normalize, tick)
            for o in orders
        ) / len(orders)
    else:
        avg_value = 100.0 / max(1.0, total_weighted) / cfg.normalize
    total = 0.0
    for zone in zones:
        if zone.get("scanned", False):
            continue
        active = int(zone.get("active_tick", 0))
        expire = int(zone.get("expire_tick", active + 1))
        window = max(1, expire - active)
        time_factor = clamp01((expire - tick) / window)
        hidden_count = float(zone.get("hidden_order_count", 0))
        total += 0.5 * hidden_count * avg_value * time_factor
    return total


def _readiness_potential(obs: dict[str, Any], cfg: RewardConfig) -> float:
    drones = [d for d in obs.get("drones", []) if not d.get("crashed")]
    if not drones:
        return 0.0
    ratios = []
    for d in drones:
        max_b = float(d.get("max_battery", 1.0) or 1.0)
        ratios.append(clamp01(float(d.get("battery", 0.0)) / max_b))
    return 0.02 * (sum(ratios) / len(ratios))


def potential_value(
    obs: dict[str, Any], total_weighted: float, cfg: RewardConfig
) -> float:
    """Combined shaping potential Φ(obs) in normalized score units."""
    return (
        cfg.opportunity_potential_weight
        * _opportunity_potential(obs, total_weighted, cfg)
        + cfg.progress_potential_weight
        * _progress_potential(obs, total_weighted, cfg)
        + cfg.recon_potential_weight
        * _recon_potential(obs, total_weighted, cfg)
        + cfg.readiness_potential_weight
        * _readiness_potential(obs, cfg)
    )


class RewardCalculator:
    """Stateful per-episode reward calculator driven by `StepInfo`."""

    def __init__(
        self,
        total_possible_weighted: float,
        config: RewardConfig | None = None,
        *,
        initial_observation: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or RewardConfig()
        self.total_possible_weighted = max(0.0, float(total_possible_weighted))
        self._prev_observation = initial_observation
        self._accumulated_core = 0.0
        self._finished = False

    def reset(
        self,
        total_possible_weighted: float | None = None,
        initial_observation: dict[str, Any] | None = None,
        config: RewardConfig | None = None,
    ) -> None:
        if total_possible_weighted is not None:
            self.total_possible_weighted = max(
                0.0, float(total_possible_weighted)
            )
        if config is not None:
            self.config = config
        self._prev_observation = initial_observation
        self._accumulated_core = 0.0
        self._finished = False

    @property
    def accumulated_core(self) -> float:
        return self._accumulated_core

    def compute(self, info: Any) -> RewardBreakdown:
        """Compute tick reward (with terminal terms if `info.done`)."""
        if self._finished:
            raise RuntimeError("Episode reward already finalized; call reset().")

        cfg = self.config
        scale = 1.0 / cfg.normalize
        W = self.total_possible_weighted
        components: dict[str, float] = {
            "delivery_value": 0.0,
            "ontime_sla": 0.0,
            "early_bonus": 0.0,
            "safety_penalty": 0.0,
            "efficiency": 0.0,
            "safety_base": 0.0,
            "reconciliation": 0.0,
            "shaping_potential": 0.0,
            "shaping_deadline": 0.0,
            "shaping_battery": 0.0,
        }
        per_drone: dict[str, float] = {}

        def add_drone(did: str | None, amount: float) -> None:
            if did is None or amount == 0.0:
                return
            per_drone[did] = per_drone.get(did, 0.0) + amount

        # 1) Delivery / SLA / early bonus event rewards.
        for order_record in getattr(info, "delivered_orders", []):
            parts = delivery_core_rewards(
                order_record, W, normalize=cfg.normalize
            )
            tick_sum = 0.0
            for key in ("delivery_value", "ontime_sla", "early_bonus"):
                components[key] += parts[key]
                tick_sum += parts[key]
            event = order_record.get("delivery_event", {})
            add_drone(event.get("drone_id"), tick_sum)

        # 2) Safety event penalties (negative normalized score points).
        crash_penalty = -SAFETY_MAX_POINTS * CRASH_SAFETY_FRACTION * scale
        nfz_penalty = -SAFETY_MAX_POINTS * NFZ_SAFETY_FRACTION * scale
        invalid_penalty = -SAFETY_MAX_POINTS * INVALID_SAFETY_FRACTION * scale
        for event in getattr(info, "crashes", []):
            components["safety_penalty"] += crash_penalty
            add_drone(event.get("drone_id"), crash_penalty)
        for event in getattr(info, "nfz_violations", []):
            components["safety_penalty"] += nfz_penalty
            add_drone(event.get("drone_id"), nfz_penalty)
        invalid_delta = int(getattr(info, "invalid_actions_delta", 0))
        if invalid_delta > 0:
            amount = invalid_penalty * invalid_delta
            components["safety_penalty"] += amount
            # Invalid action errors are not always drone-tagged; keep global.

        # 3) Optional shaping.
        shaping = 0.0
        if cfg.shaping_weight != 0.0:
            prev_obs = self._prev_observation
            next_obs = info.observations
            if prev_obs is not None:
                phi_prev = potential_value(prev_obs, W, cfg)
                phi_next = potential_value(next_obs, W, cfg)
                shaping_potential = (
                    cfg.shaping_weight * (cfg.gamma * phi_next - phi_prev)
                )
                components["shaping_potential"] = shaping_potential
                shaping += shaping_potential

            # Deadline-miss shaping: lost SLA opportunity when deadline passes.
            for order in getattr(info, "missed_deadline_orders", []):
                if W <= 0.0:
                    continue
                pw = _order_priority_weight(order)
                base = float(order.get("base_reward", 0.0))
                fresh = freshness_at(order, int(info.tick))
                lost_sla = ONTIME_SLA_MAX * (pw * base * fresh / W) * scale
                amount = (
                    -cfg.shaping_weight
                    * cfg.deadline_miss_weight
                    * lost_sla
                )
                components["shaping_deadline"] += amount
                shaping += amount

            battery_delta = float(getattr(info, "battery_used_delta", 0.0))
            if battery_delta > 0.0:
                amount = (
                    -cfg.shaping_weight
                    * cfg.battery_drain_weight
                    * battery_delta
                    * scale
                )
                components["shaping_battery"] += amount
                shaping += amount

        # 4) Terminal components + reconciliation to official score.
        done = bool(getattr(info, "done", False))
        core_before_terminal = (
            components["delivery_value"]
            + components["ontime_sla"]
            + components["early_bonus"]
            + components["safety_penalty"]
        )
        terminal_core = 0.0
        if done:
            score = getattr(info, "score", {}) or {}
            comps = score.get("components", {})
            stats = score.get("stats", {})
            efficiency = float(comps.get("energy_efficiency", 0.0)) * scale
            delivered_count = int(stats.get("delivered_orders", 0))
            safety_base = (
                SAFETY_MAX_POINTS * scale if delivered_count > 0 else 0.0
            )
            components["efficiency"] = efficiency
            components["safety_base"] = safety_base
            terminal_core = efficiency + safety_base

            official_norm = float(score.get("total_score", 0.0)) * scale
            # Reconciliation is applied to core only; shaping stays separate.
            core_sum_before_reconcile = (
                self._accumulated_core + core_before_terminal + terminal_core
            )
            reconciliation = official_norm - core_sum_before_reconcile
            components["reconciliation"] = reconciliation
            terminal_core += reconciliation

        core = core_before_terminal + terminal_core
        total = core + shaping
        self._accumulated_core += core_before_terminal + terminal_core
        self._prev_observation = info.observations
        if done:
            self._finished = True
        per_drone_total = sum(per_drone.values())
        return RewardBreakdown(
            total=total,
            core=core,
            shaping=shaping,
            components=components,
            per_drone=per_drone,
            global_reward=total - per_drone_total,
            done=done,
        )


def shaping_schedule(
    progress: float,
    initial: float = 0.1,
    final: float = 0.0,
) -> float:
    """Linear anneal helper for `RewardConfig.shaping_weight`.

    `progress` is clamped to [0, 1] (e.g. training iteration fraction).
    """
    p = clamp01(float(progress))
    return float(initial) * (1.0 - p) + float(final) * p
