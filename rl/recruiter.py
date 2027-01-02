"""Tick-0 fleet recruiter (v2: adaptive config-only surrogate + heavy soft guarantee).

Stateless, config-only fleet composition and home-hub allocation for
`SkyFleetController.select_fleet(config)`.

Method (WP-22):
- Enumerate all feasible ``(SCOUT, RUNNER, HEAVY)`` count tuples within
  ``fleet_budget`` / ``max_fleet_size`` using costs from ``config["drone_specs"]``
  (falling back to harness ``DRONE_SPECS``).
- Build a config-only surrogate from static tick-0 fields:
  * payload/order-weight prior from biome, default-fleet heavy share and
    visible recon-zone hidden-order counts;
  * class physical values from speed, payload, battery endurance, sensor and
    cost specs (normalized to canonical ``DRONE_SPECS``);
  * batching value from hub concentration / pad layout;
  * fleet-size/budget constraints via budget-per-slot pressure; when budget is
    tight relative to slots, scout utility is reduced so the surrogate prefers
    payload-efficient runners, while ample-budget maps keep more cheap scouts;
  * heavy utility adapts to estimated heavy demand, pad/layout and storm/spread
    exposure.
- Soft heavy guarantee: when a valid heavy-inclusive composition exists
  (HEAVY allowed by positive utility, at least one HEAVY fits budget and
  max fleet size), retain only heavy-inclusive compositions for selection.
  This runs before draft validation, with a strict fallback pass over all
  feasible compositions and then the single cheapest safe drone.
- Enumerate deterministic home-hub allocations (charge-pad-weighted and equal
  round-robin) per retained composition and rank by surrogate fit; validate
  every candidate with ``skyfleet.validator.validate_fleet_draft``.

Only static tick-0 config fields are used; no order data, scenario JSON reads,
or simulator rollouts are performed. Deterministic tie-breakers make repeated
calls identical, and runtime dependencies are stdlib + harness ``skyfleet``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from skyfleet.helpers import DRONE_SPECS
from skyfleet.validator import validate_fleet_draft

CLASS_ORDER: tuple[str, str, str] = ("SCOUT", "RUNNER", "HEAVY")

# Config-only heavy-cargo demand prior by biome (public-map style priors;
# generated maps also use these as a mild signal).
BIOME_HEAVY_ORDER_PRIOR: dict[str, float] = {
    "valley": 0.28,
    "coastal_gale": 0.27,
    "urban_night": 0.18,
    "mountain_frontier": 0.24,
    "archipelago": 0.26,
}
DEFAULT_HEAVY_ORDER_PRIOR = 0.27
RECON_HEAVY_ORDER_PRIOR = 0.30
DEFAULT_RECON_ORDER_SHARE = 0.10
DEFAULT_EXPECTED_ORDER_RATE = 0.75  # expected orders per max_ticks tick


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class RecruiterConfig:
    """Surrogate parameters for config-only fleet recruitment (v2)."""

    scout_utility: float = 1.0
    runner_utility: float = 1.35
    # WP-22: HEAVY is no longer banned by default; it is kept modest because
    # HEAVY is slow/high-drain and only pays off on heavy/batched cargo.
    heavy_utility: float = 0.5
    hub_base_weight: float = 1.0
    hub_pad_weight: float = 0.5
    composition_limit: int = 8
    # WP-22 adaptive surrogate controls.
    adaptive: bool = True
    heavy_soft_guarantee: bool = True
    heavy_min_count: int = 1
    slot_budget_reference: float = 0.85
    slot_budget_span: float = 0.25
    scout_slot_scarcity_penalty: float = 0.13
    scout_scarcity_floor: float = 0.90
    scout_spread_sensitivity: float = 0.02
    runner_batching_sensitivity: float = 0.0
    heavy_demand_reference: float = DEFAULT_HEAVY_ORDER_PRIOR
    heavy_demand_sensitivity: float = 0.35
    heavy_batching_sensitivity: float = 0.05
    heavy_pad_sensitivity: float = 0.03
    heavy_storm_penalty: float = 0.05
    heavy_spread_penalty: float = 0.10
    heavy_layout_floor: float = 0.55
    heavy_layout_ceiling: float = 1.25

    def class_utility(self, drone_class: str) -> float:
        if drone_class == "SCOUT":
            return float(self.scout_utility)
        if drone_class == "RUNNER":
            return float(self.runner_utility)
        if drone_class == "HEAVY":
            return float(self.heavy_utility)
        return 0.0


DEFAULT_RECRUITER_CONFIG = RecruiterConfig()
# Preserve the historical v1 no-HEAVY composition for training-mix controls
# and comparisons (`sample_training_draft` v1_no_heavy mode).
NO_HEAVY_RECRUITER_CONFIG = RecruiterConfig(
    adaptive=False,
    heavy_utility=0.0,
    heavy_soft_guarantee=False,
)


class FleetRecruiter:
    """Config-only fleet composition and home-hub allocator (v2)."""

    def __init__(self, config: RecruiterConfig | None = None) -> None:
        self.config = config or DEFAULT_RECRUITER_CONFIG

    # ------------------------------------------------------------------ config helpers
    @staticmethod
    def _hubs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [
            h
            for h in list(config.get("hubs", []) or [])
            if isinstance(h, Mapping) and "id" in h
        ]

    @staticmethod
    def _specs(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        raw = config.get("drone_specs") or {}
        specs: dict[str, Mapping[str, Any]] = {}
        for drone_class in CLASS_ORDER:
            spec = raw.get(drone_class) if isinstance(raw, Mapping) else None
            if not isinstance(spec, Mapping):
                spec = DRONE_SPECS[drone_class]
            merged = dict(DRONE_SPECS[drone_class])
            merged.update(dict(spec))
            specs[drone_class] = merged
        return specs

    def _costs(self, config: Mapping[str, Any]) -> dict[str, int]:
        specs = self._specs(config)
        return {
            drone_class: int(
                specs[drone_class].get(
                    "cost", DRONE_SPECS[drone_class]["cost"]
                )
            )
            for drone_class in CLASS_ORDER
        }

    def _allowed_classes(self) -> list[str]:
        return [
            drone_class
            for drone_class in CLASS_ORDER
            if self.config.class_utility(drone_class) > 0.0
        ]

    # ------------------------------------------------------------------ config features
    def config_features(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """Return deterministic config-only features used by the surrogate."""
        hubs = self._hubs(config)
        specs = self._specs(config)
        costs = self._costs(config)
        hub_count = len(hubs)
        pads = [
            max(0.0, float(h.get("charge_pads", 1) or 0))
            for h in hubs
        ]
        total_pads = sum(pads)
        pads_per_hub = total_pads / max(1, hub_count)
        pairwise: list[float] = []
        for idx, hub_a in enumerate(hubs):
            ax = float(hub_a.get("x", 0.0))
            ay = float(hub_a.get("y", 0.0))
            for hub_b in hubs[idx + 1:]:
                bx = float(hub_b.get("x", 0.0))
                by = float(hub_b.get("y", 0.0))
                pairwise.append(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
        hub_spread = (
            sum(pairwise) / len(pairwise) if pairwise else 0.0
        )
        map_size = max(1.0, float(config.get("map_size", 1000.0)))
        hub_spread_norm = hub_spread / max(1.0, 0.5 * map_size)

        budget = int(config.get("fleet_budget", 1000))
        max_size = max(1, int(config.get("max_fleet_size", 14)))
        max_ticks = max(1, int(config.get("max_ticks", 240)))
        budget_per_slot = float(budget) / float(max_size)
        budget_pressure = budget_per_slot / max(1.0, float(costs["RUNNER"]))
        slot_scarcity = _clamp(
            (float(self.config.slot_budget_reference) - budget_pressure)
            / max(1e-6, float(self.config.slot_budget_span)),
            0.0,
            1.0,
        )

        # Payload/order-weight prior.
        biome = str(config.get("biome", "")).lower()
        heavy_prior = float(
            BIOME_HEAVY_ORDER_PRIOR.get(biome, DEFAULT_HEAVY_ORDER_PRIOR)
        )
        default_fleet = [
            d
            for d in list(config.get("default_fleet", []) or [])
            if isinstance(d, Mapping)
            and str(d.get("drone_class", "")).upper() in CLASS_ORDER
        ]
        default_counts = Counter(
            str(d["drone_class"]).upper() for d in default_fleet
        )
        default_heavy_share = (
            float(default_counts.get("HEAVY", 0)) / float(len(default_fleet))
            if default_fleet
            else 0.0
        )
        if default_fleet:
            heavy_prior += 0.25 * (default_heavy_share - 0.20)
        recon_zones = [
            z
            for z in list(config.get("initial_recon_zones", []) or [])
            if isinstance(z, Mapping)
        ]
        recon_hidden = sum(
            max(0, int(z.get("hidden_order_count", 0) or 0))
            for z in recon_zones
        )
        expected_orders = max(
            1.0, DEFAULT_EXPECTED_ORDER_RATE * float(max_ticks)
        )
        recon_order_share = _clamp(
            float(recon_hidden) / (expected_orders + float(recon_hidden)),
            0.0,
            DEFAULT_RECON_ORDER_SHARE,
        )
        heavy_prior += recon_order_share * (
            RECON_HEAVY_ORDER_PRIOR - heavy_prior
        )
        heavy_prior = _clamp(heavy_prior, 0.12, 0.38)

        storms = list(config.get("initial_storms", []) or [])
        wind_forecast = list(config.get("initial_wind_forecast", []) or [])
        wind_mags = [
            (
                float(w.get("vx", 0.0) or 0.0) ** 2
                + float(w.get("vy", 0.0) or 0.0) ** 2
            )
            ** 0.5
            for w in wind_forecast
            if isinstance(w, Mapping)
        ]
        wind_magnitude = (
            sum(wind_mags) / len(wind_mags) if wind_mags else 0.0
        )
        wind_norm = _clamp(wind_magnitude / 18.0, 0.0, 1.5)
        blackouts = list(config.get("initial_hub_blackouts", []) or [])

        batching_pressure = _clamp(
            0.5 * max(0, 4 - hub_count) / 2.0
            + 0.5 * _clamp((3.0 - pads_per_hub) / 2.0, 0.0, 1.0)
            + 0.25 * float(recon_order_share) / DEFAULT_RECON_ORDER_SHARE,
            0.0,
            1.0,
        )

        # Normalized physical class values vs canonical harness specs.
        physical_index: dict[str, float] = {}
        for drone_class in CLASS_ORDER:
            spec = specs[drone_class]
            ref = DRONE_SPECS[drone_class]
            speed_term = max(1e-6, float(spec.get("max_speed", ref["max_speed"]))) / float(ref["max_speed"])
            payload_term = max(1e-6, float(spec.get("max_payload", ref["max_payload"]))) / float(ref["max_payload"])
            battery = max(1e-6, float(spec.get("max_battery", ref["max_battery"])))
            drain = max(1e-6, float(spec.get("base_drain", ref["base_drain"])))
            ref_endurance = float(ref["max_battery"]) / float(ref["base_drain"])
            endurance_term = (battery / drain) / ref_endurance
            cost_term = max(1e-6, float(costs[drone_class])) / float(ref["cost"])
            physical_index[drone_class] = (
                (speed_term ** 0.35)
                * (payload_term ** 0.35)
                * (endurance_term ** 0.20)
                * (cost_term ** -0.15)
            )

        # Adaptive effective class utilities.
        if self.config.adaptive:
            spread_adjust = float(self.config.scout_spread_sensitivity) * _clamp(
                hub_spread_norm - 1.0, -0.5, 0.5
            )
            scout_scarcity_mult = max(
                0.0,
                1.0
                - float(self.config.scout_slot_scarcity_penalty)
                * slot_scarcity,
            )
            scout_eff = (
                float(self.config.scout_utility)
                * physical_index["SCOUT"]
                * max(
                    float(self.config.scout_scarcity_floor),
                    scout_scarcity_mult * (1.0 + spread_adjust),
                )
            )
            concentration = _clamp(
                float(max(0, 4 - hub_count)) / 2.0, 0.0, 1.0
            )
            runner_eff = (
                float(self.config.runner_utility)
                * physical_index["RUNNER"]
                * (
                    1.0
                    + float(self.config.runner_batching_sensitivity)
                    * batching_pressure
                )
            )
            demand_ratio = heavy_prior / max(
                1e-6, float(self.config.heavy_demand_reference)
            )
            heavy_layout = (
                1.0
                + float(self.config.heavy_batching_sensitivity)
                * concentration
                + float(self.config.heavy_pad_sensitivity)
                * _clamp((pads_per_hub - 2.0) / 2.0, -1.0, 1.0)
                - float(self.config.heavy_spread_penalty)
                * _clamp(hub_spread_norm - 1.0, 0.0, 1.0)
                - float(self.config.heavy_storm_penalty)
                * min(2, len(storms))
                - 0.03 * wind_norm
            )
            heavy_layout = _clamp(
                heavy_layout,
                float(self.config.heavy_layout_floor),
                float(self.config.heavy_layout_ceiling),
            )
            heavy_eff = (
                float(self.config.heavy_utility)
                * physical_index["HEAVY"]
                * heavy_layout
                * max(
                    0.5,
                    1.0
                    + float(self.config.heavy_demand_sensitivity)
                    * (demand_ratio - 1.0),
                )
            )
        else:
            scout_eff = float(self.config.scout_utility)
            runner_eff = float(self.config.runner_utility)
            heavy_eff = float(self.config.heavy_utility)
            concentration = _clamp(
                float(max(0, 4 - hub_count)) / 2.0, 0.0, 1.0
            )

        return {
            "hub_count": int(hub_count),
            "charge_pads": int(total_pads),
            "pads_per_hub": float(pads_per_hub),
            "hub_spread": float(hub_spread),
            "hub_spread_norm": float(hub_spread_norm),
            "wind_magnitude": float(wind_magnitude),
            "wind_norm": float(wind_norm),
            "storm_count": int(len(storms)),
            "blackout_count": int(len(blackouts)),
            "recon_zone_count": int(len(recon_zones)),
            "recon_hidden_orders": int(recon_hidden),
            "recon_order_share": float(recon_order_share),
            "default_fleet_size": int(len(default_fleet)),
            "default_heavy_share": float(default_heavy_share),
            "heavy_order_fraction_prior": float(heavy_prior),
            "heavy_demand_ratio": float(heavy_prior / max(1e-6, float(self.config.heavy_demand_reference))),
            "batching_pressure": float(batching_pressure),
            "hub_concentration": float(concentration),
            "budget": int(budget),
            "max_fleet_size": int(max_size),
            "budget_per_slot": float(budget_per_slot),
            "budget_pressure": float(budget_pressure),
            "slot_scarcity": float(slot_scarcity),
            "physical_index": physical_index,
            "effective_utility": {
                "SCOUT": float(scout_eff),
                "RUNNER": float(runner_eff),
                "HEAVY": float(heavy_eff),
            },
        }

    def effective_class_utilities(
        self, config: Mapping[str, Any]
    ) -> dict[str, float]:
        """Return adaptive surrogate utilities per drone class."""
        return dict(self.config_features(config)["effective_utility"])

    # ------------------------------------------------------------------ composition search
    def enumerate_compositions(
        self, config: Mapping[str, Any]
    ) -> list[tuple[int, int, int]]:
        """Return feasible compositions sorted best-first by surrogate key."""
        max_size = int(config.get("max_fleet_size", 14))
        budget = int(config.get("fleet_budget", 1000))
        if max_size < 1:
            return []
        costs = self._costs(config)
        allowed = set(self._allowed_classes())
        if not allowed:
            return []
        utilities = self.effective_class_utilities(config)
        feasible: list[tuple[int, int, int]] = []
        for s in range(max_size + 1):
            if s > 0 and "SCOUT" not in allowed:
                continue
            for r in range(max_size - s + 1):
                if r > 0 and "RUNNER" not in allowed:
                    continue
                for h in range(max_size - s - r + 1):
                    if h > 0 and "HEAVY" not in allowed:
                        continue
                    count = s + r + h
                    if count < 1 or count > max_size:
                        continue
                    cost = (
                        s * costs["SCOUT"]
                        + r * costs["RUNNER"]
                        + h * costs["HEAVY"]
                    )
                    if cost > budget:
                        continue
                    feasible.append((s, r, h))
        feasible.sort(
            key=lambda counts: self._composition_key(
                counts, config, utilities=utilities
            ),
            reverse=True,
        )
        return feasible

    def _composition_cost(
        self, counts: tuple[int, int, int], config: Mapping[str, Any]
    ) -> int:
        costs = self._costs(config)
        s, r, h = counts
        return (
            s * costs["SCOUT"] + r * costs["RUNNER"] + h * costs["HEAVY"]
        )

    def _composition_key(
        self,
        counts: tuple[int, int, int],
        config: Mapping[str, Any],
        *,
        utilities: Mapping[str, float] | None = None,
    ) -> tuple[Any, ...]:
        if utilities is None:
            utilities = self.effective_class_utilities(config)
        s, r, h = counts
        score = (
            float(utilities.get("SCOUT", 0.0)) * s
            + float(utilities.get("RUNNER", 0.0)) * r
            + float(utilities.get("HEAVY", 0.0)) * h
        )
        cost = int(self._composition_cost(counts, config))
        return (
            round(score, 6),
            s + r + h,
            -cost,
            s,
            r,
            h,
        )

    def _guaranteed_compositions(
        self, feasible: list[tuple[int, int, int]]
    ) -> list[tuple[int, int, int]]:
        """Apply soft HEAVY guarantee when any heavy-inclusive draft exists."""
        if not self.config.heavy_soft_guarantee or not feasible:
            return list(feasible)
        if "HEAVY" not in self._allowed_classes():
            return list(feasible)
        min_heavy = max(1, int(self.config.heavy_min_count))
        for threshold in (min_heavy, 1):
            heavy_pool = [c for c in feasible if c[2] >= threshold]
            if heavy_pool:
                return heavy_pool
        return list(feasible)

    def select_composition(
        self, config: Mapping[str, Any]
    ) -> tuple[int, int, int] | None:
        """Return the highest-surrogate feasible class-count tuple.

        Applies the soft HEAVY guarantee before ranking when possible.
        """
        feasible = self.enumerate_compositions(config)
        if not feasible:
            return None
        pool = self._guaranteed_compositions(feasible)
        return pool[0] if pool else None

    # ------------------------------------------------------------------ hub allocation
    def hub_weights(self, config: Mapping[str, Any]) -> list[float]:
        """Per-hub attractiveness weights from charge pads (config only)."""
        weights: list[float] = []
        for hub in self._hubs(config):
            pads = float(hub.get("charge_pads", 1) or 0)
            pads = max(0.0, pads)
            weight = (
                float(self.config.hub_base_weight)
                + float(self.config.hub_pad_weight) * pads
            )
            weights.append(max(1e-6, weight))
        return weights

    def _weighted_allocation(
        self, config: Mapping[str, Any], count: int
    ) -> list[str]:
        hubs = self._hubs(config)
        ids = [str(h["id"]) for h in hubs]
        weights = self.hub_weights(config)
        if count <= 0 or not ids:
            return []
        total = sum(weights)
        raw = [count * w / total for w in weights]
        counts = [int(x) for x in raw]
        remaining = count - sum(counts)
        order = sorted(
            range(len(ids)),
            key=lambda idx: (-(raw[idx] - counts[idx]), ids[idx]),
        )
        for k in range(remaining):
            counts[order[k % len(order)]] += 1
        sequence: list[str] = []
        rem = list(counts)
        while sum(rem) > 0:
            for idx, hub_id in enumerate(ids):
                if rem[idx] > 0:
                    sequence.append(hub_id)
                    rem[idx] -= 1
        return sequence

    @staticmethod
    def _equal_allocation(config: Mapping[str, Any], count: int) -> list[str]:
        ids = [str(h["id"]) for h in config.get("hubs", []) or []]
        if count <= 0 or not ids:
            return []
        return [ids[idx % len(ids)] for idx in range(count)]

    def hub_allocations(
        self, config: Mapping[str, Any], count: int
    ) -> list[list[str]]:
        """Return deterministic candidate hub assignment sequences."""
        allocations: list[list[str]] = []
        for sequence in (
            self._weighted_allocation(config, count),
            self._equal_allocation(config, count),
        ):
            if sequence not in allocations:
                allocations.append(sequence)
        return allocations

    def hub_allocation_score(
        self, config: Mapping[str, Any], sequence: Sequence[str]
    ) -> float:
        """Surrogate fit of a hub allocation against pad-weighted targets."""
        hubs = self._hubs(config)
        if not hubs or not sequence:
            return 0.0
        ids = [str(h["id"]) for h in hubs]
        weights = self.hub_weights(config)
        total = sum(weights) or 1.0
        n = float(len(sequence))
        counts = {hub_id: 0 for hub_id in ids}
        for hub_id in sequence:
            if hub_id in counts:
                counts[hub_id] += 1
        error = sum(
            (counts[ids[i]] / n - weights[i] / total) ** 2
            for i in range(len(ids))
        )
        return -float(error)

    # ------------------------------------------------------------------ draft building
    def class_sequence(self, counts: tuple[int, int, int]) -> list[str]:
        s, r, h = counts
        remaining = {"SCOUT": s, "RUNNER": r, "HEAVY": h}
        classes: list[str] = []
        while sum(remaining.values()) > 0:
            for drone_class in CLASS_ORDER:
                if remaining[drone_class] > 0:
                    classes.append(drone_class)
                    remaining[drone_class] -= 1
        return classes

    def build_draft(
        self,
        config: Mapping[str, Any],
        counts: tuple[int, int, int],
        homes: Sequence[str],
    ) -> list[dict[str, str]]:
        classes = self.class_sequence(counts)
        if len(homes) != len(classes):
            return []
        return [
            {"drone_class": drone_class, "home_hub": str(home_hub)}
            for drone_class, home_hub in zip(classes, homes)
        ]

    def _draft_key(
        self,
        config: Mapping[str, Any],
        counts: tuple[int, int, int],
        sequence: Sequence[str],
        variant_index: int,
        *,
        utilities: Mapping[str, float] | None = None,
    ) -> tuple[Any, ...]:
        hub_score = self.hub_allocation_score(config, sequence)
        return self._composition_key(
            counts, config, utilities=utilities
        ) + (
            round(hub_score, 9),
            -int(variant_index),
        )

    def safe_fallback_draft(
        self, config: Mapping[str, Any]
    ) -> list[dict[str, str]] | None:
        """Return a single cheapest valid drone draft when available."""
        hubs = self._hubs(config)
        max_size = int(config.get("max_fleet_size", 14))
        budget = int(config.get("fleet_budget", 1000))
        if not hubs or max_size < 1:
            return None
        costs = self._costs(config)
        candidates = sorted(
            CLASS_ORDER,
            key=lambda drone_class: (
                costs[drone_class],
                CLASS_ORDER.index(drone_class),
            ),
        )
        hub_id = str(hubs[0]["id"])
        for drone_class in candidates:
            if costs[drone_class] <= budget:
                return [
                    {
                        "drone_class": drone_class,
                        "home_hub": hub_id,
                    }
                ]
        return None

    def _best_validated_draft(
        self,
        config: Mapping[str, Any],
        compositions: Sequence[tuple[int, int, int]],
        *,
        budget: int,
        max_size: int,
        known_hub_ids: set[str],
        utilities: Mapping[str, float] | None = None,
    ) -> list[dict[str, str]] | None:
        retained = compositions[: max(1, int(self.config.composition_limit))]
        best_draft: list[dict[str, str]] | None = None
        best_key: tuple[Any, ...] | None = None
        for counts in retained:
            allocations = self.hub_allocations(config, sum(counts))
            for variant_index, sequence in enumerate(allocations):
                draft = self.build_draft(config, counts, sequence)
                if not draft:
                    continue
                normalized, errors = validate_fleet_draft(
                    draft,
                    fleet_budget=budget,
                    max_fleet_size=max_size,
                    known_hub_ids=known_hub_ids,
                )
                if errors or not normalized:
                    continue
                key = self._draft_key(
                    config,
                    counts,
                    sequence,
                    variant_index,
                    utilities=utilities,
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_draft = normalized
        return best_draft

    # ------------------------------------------------------------------ public API
    def recruit(
        self, config: Mapping[str, Any] | None
    ) -> list[dict[str, str]] | None:
        """Choose a validated deterministic fleet draft from static config."""
        if not isinstance(config, Mapping):
            return None
        hubs = self._hubs(config)
        max_size = int(config.get("max_fleet_size", 14))
        budget = int(config.get("fleet_budget", 1000))
        if not hubs or max_size < 1:
            return None
        known_hub_ids = {str(h["id"]) for h in hubs}

        feasible = self.enumerate_compositions(config)
        if not feasible:
            feasible = []
        utilities = self.effective_class_utilities(config)
        guaranteed = self._guaranteed_compositions(feasible)
        pools: list[list[tuple[int, int, int]]] = []
        if guaranteed:
            pools.append(guaranteed)
        if feasible and list(feasible) != list(guaranteed):
            pools.append(feasible)
        for pool in pools:
            draft = self._best_validated_draft(
                config,
                pool,
                budget=budget,
                max_size=max_size,
                known_hub_ids=known_hub_ids,
                utilities=utilities,
            )
            if draft is not None:
                return draft

        fallback = self.safe_fallback_draft(config)
        if fallback is None:
            return None
        normalized, errors = validate_fleet_draft(
            fallback,
            fleet_budget=budget,
            max_fleet_size=max_size,
            known_hub_ids=known_hub_ids,
        )
        if errors or not normalized:
            return None
        return normalized


DEFAULT_RECRUITER = FleetRecruiter()


def recruit_fleet(
    config: Mapping[str, Any] | None,
    recruiter_config: RecruiterConfig | None = None,
) -> list[dict[str, str]] | None:
    """Convenience stateless entry point used by `SkyFleetController`."""
    recruiter = (
        DEFAULT_RECRUITER
        if recruiter_config is None
        else FleetRecruiter(recruiter_config)
    )
    return recruiter.recruit(config)


__all__ = [
    "BIOME_HEAVY_ORDER_PRIOR",
    "CLASS_ORDER",
    "DEFAULT_RECRUITER",
    "DEFAULT_RECRUITER_CONFIG",
    "NO_HEAVY_RECRUITER_CONFIG",
    "FleetRecruiter",
    "RecruiterConfig",
    "recruit_fleet",
]
