"""Tick-0 fleet recruiter (WP-17).

Stateless, config-only fleet composition and home-hub allocation for
`SkyFleetController.select_fleet(config)`.

Method:
- Enumerate all feasible ``(SCOUT, RUNNER, HEAVY)`` count tuples within
  ``fleet_budget`` / ``max_fleet_size`` using costs from ``config["drone_specs"]``
  (falling back to harness ``DRONE_SPECS``).
- Prune classes with non-positive prior utility (the trained/current planner
  policy has a strong empirical preference for SCOUT/RUNNER fleets; HEAVY is
  disabled by default as a learned prior from randomized-map evaluations).
- Score/prune compositions with a fast config-only surrogate prior, then
  enumerate deterministic home-hub allocations (charge-pad-weighted and
  equal round-robin) per retained composition and rank by surrogate fit.
- Validate every candidate with ``skyfleet.validator.validate_fleet_draft`` and
  fall back to a single safe cheapest drone if enumeration finds nothing.

Only static tick-0 config fields are used; no order data, scenario JSON reads,
or simulator rollouts are performed. Deterministic tie-breakers make repeated
calls identical, and runtime dependencies are stdlib + harness ``skyfleet``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from skyfleet.helpers import DRONE_SPECS
from skyfleet.validator import validate_fleet_draft

CLASS_ORDER: tuple[str, str, str] = ("SCOUT", "RUNNER", "HEAVY")


@dataclass(frozen=True)
class RecruiterConfig:
    """Surrogate-prior parameters for config-only fleet recruitment."""

    scout_utility: float = 1.0
    runner_utility: float = 1.35
    heavy_utility: float = 0.0
    hub_base_weight: float = 1.0
    hub_pad_weight: float = 0.5
    composition_limit: int = 8

    def class_utility(self, drone_class: str) -> float:
        if drone_class == "SCOUT":
            return float(self.scout_utility)
        if drone_class == "RUNNER":
            return float(self.runner_utility)
        if drone_class == "HEAVY":
            return float(self.heavy_utility)
        return 0.0


DEFAULT_RECRUITER_CONFIG = RecruiterConfig()


class FleetRecruiter:
    """Config-only fleet composition and home-hub allocator."""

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

    def _costs(self, config: Mapping[str, Any]) -> dict[str, int]:
        specs = config.get("drone_specs") or DRONE_SPECS
        costs: dict[str, int] = {}
        for drone_class in CLASS_ORDER:
            spec = specs.get(drone_class)
            if spec is None:
                spec = DRONE_SPECS[drone_class]
            costs[drone_class] = int(
                spec.get("cost", DRONE_SPECS[drone_class]["cost"])
            )
        return costs

    def _allowed_classes(self) -> list[str]:
        return [
            drone_class
            for drone_class in CLASS_ORDER
            if self.config.class_utility(drone_class) > 0.0
        ]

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
            key=lambda counts: self._composition_key(counts, config),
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
        self, counts: tuple[int, int, int], config: Mapping[str, Any]
    ) -> tuple[Any, ...]:
        s, r, h = counts
        score = (
            float(self.config.scout_utility) * s
            + float(self.config.runner_utility) * r
            + float(self.config.heavy_utility) * h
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

    def select_composition(
        self, config: Mapping[str, Any]
    ) -> tuple[int, int, int] | None:
        """Return the highest-surrogate feasible class-count tuple."""
        feasible = self.enumerate_compositions(config)
        if not feasible:
            return None
        return feasible[0]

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
    ) -> tuple[Any, ...]:
        hub_score = self.hub_allocation_score(config, sequence)
        return self._composition_key(counts, config) + (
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
        retained = feasible[: max(1, int(self.config.composition_limit))]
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
                    config, counts, sequence, variant_index
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_draft = normalized
        if best_draft is not None:
            return best_draft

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
    "CLASS_ORDER",
    "DEFAULT_RECRUITER",
    "DEFAULT_RECRUITER_CONFIG",
    "FleetRecruiter",
    "RecruiterConfig",
    "recruit_fleet",
]
