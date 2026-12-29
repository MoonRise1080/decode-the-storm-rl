"""Shared internal types for planning, prediction, and training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ValidationResult:
    """Result of lightweight action-shape validation."""

    ok: bool
    errors: tuple[str, ...] = ()


@dataclass
class Candidate:
    """A candidate macro-action generated for one drone at one tick."""

    candidate_id: str
    drone_id: str
    kind: str
    action: dict[str, Any]
    target_order_ids: list[str] = field(default_factory=list)
    target_hub_id: str | None = None
    target_point: tuple[float, float] | None = None
    score: float = 0.0
    valid: bool = True
    eta_ticks: int | None = None
    estimated_value: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    debug_label: str | None = None


@dataclass
class TaskAssignment:
    """A task assigned to a drone by the shared scheduler."""

    drone_id: str
    kind: str
    order_ids: list[str] = field(default_factory=list)
    hub_id: str | None = None
    point: tuple[float, float] | None = None
    priority: float = 0.0
    sequence: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StormSurgePrediction:
    """Observed/inferred storm surge cycle used by the forward model."""

    storm_id: str
    target_radius: float
    warn_first_tick: int | None = None
    start_tick: int | None = None
    end_tick: int | None = None
    active: bool = False


@dataclass(frozen=True)
class PredictedState:
    """Predicted environment snapshot at a future tick."""

    tick: int
    wind: dict[str, float]
    storms: list[dict[str, Any]]
    active_nfzs: list[dict[str, Any]]
    hub_power: dict[str, dict[str, Any]]
