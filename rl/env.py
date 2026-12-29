"""Training/evaluation environment wrapper around the Decode the Storm engine.

This module is for training and evaluation only. It may read scenario JSON files
from disk, but runtime controller modules must never import or call it to read
scenarios during a live run.

The wrapper exposes:
- `TrainingEnv.reset(seed=None, fleet_draft=None) -> observation`
- `TrainingEnv.step(actions) -> (observation, StepInfo)`
- `BatchEnv` for stepping multiple scenarios in lockstep
- validation helpers mirroring the engine's tick action validation
- per-tick deltas/events needed by the reward module
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import PRIORITY_WEIGHTS
from skyfleet.validator import validate_fleet_draft, validate_tick_actions

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "scenarios"


def load_scenario(path: str | Path) -> dict[str, Any]:
    """Load a scenario JSON file (training/evaluation only)."""
    p = Path(path)
    if not p.is_absolute():
        if p.exists():
            p = p.resolve()
        else:
            p = (REPO_ROOT / p).resolve()
    return json.loads(p.read_text(encoding="utf-8-sig"))


def list_public_scenario_paths() -> list[Path]:
    """Return sorted paths of public scenario JSONs in `scenarios/`."""
    return sorted(SCENARIOS_DIR.glob("*.json"))


def compute_total_possible_weighted(scenario: dict[str, Any]) -> float:
    """Sum priority-weighted base reward over all orders (including hidden)."""
    total = 0.0
    for key in ("orders", "hidden_orders"):
        for order in scenario.get(key, []):
            pw = float(PRIORITY_WEIGHTS.get(order.get("priority", "STANDARD"), 1.0))
            total += float(order.get("base_reward", 0.0)) * pw
    return total


@dataclass
class StepInfo:
    """Per-tick result metadata for training/rewards/evaluation."""

    tick: int
    observations: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    deliveries: list[dict[str, Any]] = field(default_factory=list)
    crashes: list[dict[str, Any]] = field(default_factory=list)
    nfz_violations: list[dict[str, Any]] = field(default_factory=list)
    unload_events: list[dict[str, Any]] = field(default_factory=list)
    recon_events: list[dict[str, Any]] = field(default_factory=list)
    blackout_events: list[dict[str, Any]] = field(default_factory=list)
    invalid_errors: list[str] = field(default_factory=list)
    invalid_actions_delta: int = 0
    battery_used_delta: float = 0.0
    useful_work_delta: float = 0.0
    delivered_orders: list[dict[str, Any]] = field(default_factory=list)
    missed_deadline_orders: list[dict[str, Any]] = field(default_factory=list)
    order_status_counts: dict[str, int] = field(default_factory=dict)
    score_before: dict[str, Any] = field(default_factory=dict)
    score: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    truncated: bool = False
    episode_reset: bool = False

    @property
    def score_delta(self) -> float:
        return float(self.score.get("total_score", 0.0)) - float(
            self.score_before.get("total_score", 0.0)
        )


class TrainingEnv:
    """Single-scenario environment wrapper around `SimulationEngine`."""

    def __init__(
        self,
        scenario: dict[str, Any] | None = None,
        *,
        scenario_path: str | Path | None = None,
        record_replay: bool = False,
    ) -> None:
        if scenario is None and scenario_path is None:
            raise ValueError("Provide either `scenario` or `scenario_path`.")
        if scenario is None:
            scenario = load_scenario(scenario_path)  # type: ignore[arg-type]
        self.scenario: dict[str, Any] = copy.deepcopy(scenario)
        self.record_replay = bool(record_replay)
        self.engine: SimulationEngine | None = None
        self._observation: dict[str, Any] | None = None
        self._done: bool = True
        self._order_by_id: dict[str, dict[str, Any]] = {}
        self.total_possible_weighted: float = compute_total_possible_weighted(
            self.scenario
        )
        self._reset_count: int = 0

    # ------------------------------------------------------------------ lifecycle
    def reset(
        self,
        seed: int | None = None,
        fleet_draft: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Reset the environment and return the tick-0 online observation.

        If `seed` is provided it overrides `scenario["seed"]` for this episode.
        `fleet_draft` is validated and passed to the engine (None uses default).
        """
        scenario = copy.deepcopy(self.scenario)
        if seed is not None:
            scenario["seed"] = int(seed)
        validated_draft: list[dict[str, str]] | None = None
        if fleet_draft is not None:
            known_hub_ids = {h["id"] for h in scenario.get("hubs", [])}
            norm, errors = validate_fleet_draft(
                fleet_draft,
                fleet_budget=int(scenario.get("fleet_budget", 1000)),
                max_fleet_size=int(scenario.get("max_fleet_size", 14)),
                known_hub_ids=known_hub_ids,
            )
            if errors:
                raise ValueError("Invalid fleet draft: " + "; ".join(errors))
            validated_draft = norm

        self.engine = SimulationEngine(
            scenario,
            record_replay=self.record_replay,
            fleet_draft=validated_draft,
        )
        self._order_by_id = {o["id"]: o for o in self.engine._all_orders}
        self.total_possible_weighted = compute_total_possible_weighted(scenario)
        self._observation = self.engine.get_observation()
        self._done = False
        self._reset_count += 1
        return copy.deepcopy(self._observation)

    @property
    def observation(self) -> dict[str, Any]:
        if self._observation is None:
            raise RuntimeError("Environment has not been reset yet.")
        return self._observation

    @property
    def tick(self) -> int:
        if self.engine is None:
            return 0
        return self.engine.tick

    @property
    def max_ticks(self) -> int:
        if self.engine is None:
            return int(self.scenario.get("max_ticks", 240))
        return self.engine.max_ticks

    @property
    def done(self) -> bool:
        return self._done

    @property
    def init_config(self) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("Environment has not been reset yet.")
        return self.engine.get_init_config()

    # ------------------------------------------------------------------ validation
    def visible_order_ids(self) -> set[str]:
        if self.engine is None:
            return set()
        return {
            o["id"]
            for o in self.engine._all_orders
            if o["status"] in ("AVAILABLE", "LOADED")
            and o["spawn_tick"] is not None
            and o["spawn_tick"] <= self.engine.tick
        }

    def validate_actions(
        self, raw_actions: Any
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Validate/normalize actions for the current tick without mutating engine."""
        if self.engine is None:
            raise RuntimeError("Environment has not been reset yet.")
        known_drone_ids = {d["id"] for d in self.engine.drones}
        known_hub_ids = {h["id"] for h in self.engine.hubs}
        visible_order_ids = self.visible_order_ids()
        return validate_tick_actions(
            raw_actions,
            known_drone_ids=known_drone_ids,
            known_hub_ids=known_hub_ids,
            visible_order_ids=visible_order_ids,
        )

    def filter_valid_actions(self, raw_actions: Any) -> list[dict[str, Any]]:
        """Return only schema-valid, deduplicated actions for the current tick."""
        valid, _ = self.validate_actions(raw_actions)
        return valid

    # ------------------------------------------------------------------ stepping
    def _order_status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if self.engine is None:
            return counts
        for order in self.engine._all_orders:
            status = str(order.get("status", "UNKNOWN"))
            counts[status] = counts.get(status, 0) + 1
        return counts

    def orders_snapshot(self) -> list[dict[str, Any]]:
        """Deep-copied snapshot of all orders (including hidden) for training rewards."""
        if self.engine is None:
            raise RuntimeError("Environment has not been reset yet.")
        return copy.deepcopy(self.engine._all_orders)

    def step(self, raw_actions: Any) -> tuple[dict[str, Any], StepInfo]:
        """Advance one tick using `raw_actions`, returning (observation, info)."""
        if self.engine is None:
            raise RuntimeError("Environment has not been reset yet.")
        if self._done:
            raise RuntimeError("Episode is done; call reset() before step().")

        engine = self.engine
        tick_before = engine.tick
        score_before = engine.get_score()
        battery_before = engine.total_battery_used
        work_before = engine.useful_work
        invalid_before = engine.invalid_actions
        events_before = len(engine.events)

        tick_errors = engine.step(raw_actions)

        new_events = list(engine.events[events_before:])
        deliveries = [e for e in new_events if e.get("type") == "DELIVERY"]
        crashes = [e for e in new_events if e.get("type") == "CRASH"]
        nfz_violations = [e for e in new_events if e.get("type") == "NFZ_VIOLATION"]
        unload_events = [e for e in new_events if e.get("type") == "UNLOAD"]
        recon_events = [e for e in new_events if e.get("type") == "RECON_SCAN"]
        blackout_events = [
            e
            for e in new_events
            if e.get("type") in ("HUB_BLACKOUT", "HUB_RESTORED")
        ]

        delivered_orders: list[dict[str, Any]] = []
        for event in deliveries:
            oid = event.get("order_id")
            order = self._order_by_id.get(oid)
            if order is not None:
                rec = copy.deepcopy(order)
                rec["delivery_event"] = copy.deepcopy(event)
                delivered_orders.append(rec)

        missed_deadline_orders: list[dict[str, Any]] = []
        for order in engine._all_orders:
            if (
                order.get("spawn_tick") is not None
                and int(order["spawn_tick"]) <= tick_before
                and int(order["deadline_tick"]) == tick_before
                and order["status"] != "DELIVERED"
            ):
                missed_deadline_orders.append(copy.deepcopy(order))

        observation = engine.get_observation()
        self._observation = observation
        score_after = engine.get_score()
        self._done = engine.tick >= engine.max_ticks

        info = StepInfo(
            tick=tick_before,
            observations=observation,
            events=new_events,
            deliveries=deliveries,
            crashes=crashes,
            nfz_violations=nfz_violations,
            unload_events=unload_events,
            recon_events=recon_events,
            blackout_events=blackout_events,
            invalid_errors=list(tick_errors),
            invalid_actions_delta=engine.invalid_actions - invalid_before,
            battery_used_delta=engine.total_battery_used - battery_before,
            useful_work_delta=engine.useful_work - work_before,
            delivered_orders=delivered_orders,
            missed_deadline_orders=missed_deadline_orders,
            order_status_counts=self._order_status_counts(),
            score_before=score_before,
            score=score_after,
            done=self._done,
            truncated=False,
        )
        return copy.deepcopy(observation), info


class BatchEnv:
    """Lockstep batch of `TrainingEnv` instances for rollout collection."""

    def __init__(
        self,
        scenarios: Sequence[dict[str, Any] | str | Path],
        *,
        record_replay: bool = False,
        auto_reset: bool = False,
    ) -> None:
        self.envs: list[TrainingEnv] = []
        for item in scenarios:
            if isinstance(item, dict):
                self.envs.append(
                    TrainingEnv(item, record_replay=record_replay)
                )
            else:
                self.envs.append(
                    TrainingEnv(
                        scenario_path=item, record_replay=record_replay
                    )
                )
        self.auto_reset = bool(auto_reset)
        self._last_seeds: list[int | None] = [None] * len(self.envs)

    def __len__(self) -> int:
        return len(self.envs)

    def reset(
        self, seeds: Sequence[int | None] | None = None
    ) -> list[dict[str, Any]]:
        if seeds is not None and len(seeds) != len(self.envs):
            raise ValueError("seeds length must match number of environments.")
        out: list[dict[str, Any]] = []
        for i, env in enumerate(self.envs):
            seed = seeds[i] if seeds is not None else None
            self._last_seeds[i] = seed
            out.append(env.reset(seed=seed))
        return out

    def reset_index(
        self, index: int, seed: int | None = None
    ) -> dict[str, Any]:
        self._last_seeds[index] = seed
        return self.envs[index].reset(seed=seed)

    def step(
        self, actions_batch: Sequence[Any]
    ) -> list[tuple[dict[str, Any], StepInfo]]:
        if len(actions_batch) != len(self.envs):
            raise ValueError("actions_batch length must match number of environments.")
        results: list[tuple[dict[str, Any], StepInfo]] = []
        for i, (env, actions) in enumerate(zip(self.envs, actions_batch)):
            reset_info = False
            if env.done and self.auto_reset:
                env.reset(seed=self._last_seeds[i])
                reset_info = True
            obs, info = env.step(actions)
            if reset_info:
                info.episode_reset = True
            results.append((obs, info))
        return results
