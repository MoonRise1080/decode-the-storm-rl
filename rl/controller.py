"""Runtime heuristic controller wiring forward model, scheduler, planner, candidates.

Runtime dependencies: Python stdlib + NumPy (unused directly) + `skyfleet` helpers.
Never reads scenario JSON files; only uses `config` and per-tick `state`.
"""

from __future__ import annotations

from typing import Any

from skyfleet.helpers import DRONE_SPECS, distance

from .candidates import (
    CandidateConfig,
    CandidateGenerator,
    ReservationState,
    commit_candidate,
    valid_mask,
)
from .forward_model import WorldPredictor
from .motion_planner import MotionConfig, MotionPlanner
from .scheduler import SchedulerConfig, TaskScheduler
from .types import Candidate, TaskAssignment
from .utils import (
    find_dock_hub,
    make_idle_action,
    validate_action_dict,
)


class SkyFleetController:
    """Rule-based controller over the scheduler/candidate/motion pipeline."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.map_size = float(config.get("map_size", 1000.0))
        self.predictor = WorldPredictor(config=config)
        self.generator = CandidateGenerator(CandidateConfig())
        self.planner = MotionPlanner(MotionConfig())
        self.scheduler = TaskScheduler(SchedulerConfig())
        self._last_tasks: dict[str, TaskAssignment] = {}
        self._last_actions: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ fleet draft
    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Choose a balanced fleet within budget and assign home hubs round-robin."""
        hubs = config.get("hubs", [])
        if not hubs:
            return None
        hub_ids = [h["id"] for h in hubs]
        budget = int(config.get("fleet_budget", 1000))
        max_size = int(config.get("max_fleet_size", 14))
        specs = config.get("drone_specs", DRONE_SPECS)
        costs = {
            "SCOUT": int(specs["SCOUT"]["cost"]),
            "RUNNER": int(specs["RUNNER"]["cost"]),
            "HEAVY": int(specs["HEAVY"]["cost"]),
        }
        # Enumerate small composition space; score balances speed/payload/battery.
        best_choice: tuple[float, int, int, int, int] | None = None
        for s in range(0, max_size + 1):
            for r in range(0, max_size - s + 1):
                for h in range(0, max_size - s - r + 1):
                    count = s + r + h
                    if count < 1 or count > max_size:
                        continue
                    cost = s * costs["SCOUT"] + r * costs["RUNNER"] + h * costs["HEAVY"]
                    if cost > budget:
                        continue
                    utility = 1.0 * s + 1.35 * r + 1.8 * h
                    # Prefer utility, then more drones, then lower cost, then
                    # deterministic class counts.
                    key = (
                        round(utility, 6),
                        count,
                        -cost,
                        s,
                        r,
                        h,
                    )
                    if best_choice is None or key > best_choice:
                        best_choice = key
                        best_counts = (s, r, h)
        if best_choice is None:
            return None
        s_cnt, r_cnt, h_cnt = best_counts
        classes: list[str] = []
        remaining = {"SCOUT": s_cnt, "RUNNER": r_cnt, "HEAVY": h_cnt}
        pattern = ["SCOUT", "RUNNER", "HEAVY"]
        while sum(remaining.values()) > 0:
            for cls in pattern:
                if remaining[cls] > 0:
                    classes.append(cls)
                    remaining[cls] -= 1
        draft: list[dict[str, str]] = []
        for idx, cls in enumerate(classes):
            draft.append(
                {
                    "drone_class": cls,
                    "home_hub": hub_ids[idx % len(hub_ids)],
                }
            )
        return draft

    # ------------------------------------------------------------------ heuristic scoring
    @staticmethod
    def heuristic_candidate_score(
        candidate: Candidate,
        state: dict[str, Any],
    ) -> float:
        """Deterministic rule score for choosing among matching/fallback candidates."""
        meta = candidate.metadata
        kind = candidate.kind
        if kind == "evade":
            return 100.0
        if kind == "deliver":
            score = candidate.estimated_value
            if meta.get("in_range", False):
                score += 0.05
            score -= 0.002 * float(meta.get("predicted_drain", 0.0))
            if meta.get("nfz_hit", False):
                score -= 5.0
            if meta.get("storm_hit", False):
                score -= 0.2
            return score
        if kind in ("load", "pickup"):
            score = candidate.estimated_value
            if meta.get("at_hub", False):
                score += 0.04
            score -= 0.00025 * float(meta.get("dist", 0.0))
            score -= 0.008 * float(meta.get("predicted_drain", 0.0))
            if meta.get("nfz_hit", False):
                score -= 5.0
            if meta.get("storm_hit", False):
                score -= 0.2
            score += 0.01 * float(meta.get("batch_size", 0))
            return score
        if kind == "charge":
            ratio = float(meta.get("battery_ratio", 1.0))
            power = meta.get("power_status", "ONLINE")
            if power == "OUTAGE":
                return -10.0
            score = (0.38 - ratio) * 4.0
            if ratio < 0.18:
                score += 3.0
            if meta.get("at_hub", False):
                score += 0.05
            score -= 0.00025 * float(meta.get("dist", 0.0))
            return score
        if kind == "scan":
            hidden = float(meta.get("hidden_order_count", 0))
            score = hidden * 0.2
            score -= 0.00025 * float(meta.get("dist", 0.0))
            score -= 0.008 * float(meta.get("predicted_drain", 0.0))
            if meta.get("nfz_hit", False):
                score -= 5.0
            return score
        if kind == "unload":
            return 0.05
        if kind == "reposition":
            return 0.005 - 0.00025 * float(meta.get("dist", 0.0))
        if kind == "idle":
            return 0.0
        return 0.0

    # ------------------------------------------------------------------ safety guard
    def _validated_action(
        self,
        action: Any,
        state: dict[str, Any],
        drone_id: str,
    ) -> dict[str, Any]:
        drone_ids = {d["id"] for d in state.get("drones", [])}
        hub_ids = {h["id"] for h in state.get("hubs", [])}
        order_ids = {o["id"] for o in state.get("orders", [])}
        if not isinstance(action, dict) or not validate_action_dict(
            action, drone_ids, hub_ids, order_ids, self.map_size
        ).ok:
            return make_idle_action(drone_id, "fallback")
        if action.get("type") == "MOVE":
            return {
                k: v
                for k, v in action.items()
                if k in ("type", "drone_id", "x", "y", "debug_label")
            }
        return dict(action)

    # ------------------------------------------------------------------ decide
    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        self.predictor.update(state)
        tasks = self.scheduler.schedule(state, self.predictor, self.planner)
        task_by_drone = {t.drone_id: t for t in tasks}
        reservations = ReservationState()
        actions: list[dict[str, Any]] = []

        for drone in state.get("drones", []):
            if drone.get("crashed", False):
                continue
            did = drone["id"]
            task = task_by_drone.get(did)
            candidates = self.generator.generate(
                state, drone, self.predictor, reservations
            )
            if not candidates:
                action = make_idle_action(did, "idle")
                actions.append(self._validated_action(action, state, did))
                continue
            mask = valid_mask(candidates, reservations, state)
            valid_candidates = [
                c for c, ok in zip(candidates, mask) if ok
            ]
            if not valid_candidates:
                action = make_idle_action(did, "idle")
                actions.append(self._validated_action(action, state, did))
                continue
            matching: list[Candidate] = []
            if task is not None:
                matching = [
                    c
                    for c in valid_candidates
                    if TaskScheduler._candidate_matches_task(c, task)
                ]
            if not matching and task is not None and task.kind == "charge":
                docked = find_dock_hub(
                    float(drone["x"]), float(drone["y"]), state.get("hubs", [])
                )
                if docked is not None and task.hub_id == docked["id"]:
                    # Safely wait docked until the hub powers up or a pad frees.
                    actions.append(
                        self._validated_action(
                            make_idle_action(did, "wait_power"), state, did
                        )
                    )
                    continue
            pool = matching if matching else valid_candidates
            best = max(
                pool,
                key=lambda c: (
                    self.heuristic_candidate_score(c, state),
                    c.candidate_id,
                ),
            )
            action = self.expand_and_validate_candidate(
                best, drone, state, reservations
            )
            actions.append(action)
            if action.get("type") != "IDLE":
                commit_candidate(best, reservations, state)

        self._last_tasks = task_by_drone
        self._last_actions = actions
        return actions

    def expand_and_validate_candidate(
        self,
        candidate: Candidate,
        drone: dict[str, Any],
        state: dict[str, Any],
        reservations: ReservationState | None = None,
    ) -> dict[str, Any]:
        """Expand a candidate to one action and apply runtime safety guards."""
        did = drone["id"]
        action = self.planner.expand_candidate(
            candidate, state, self.predictor, reservations=reservations
        )
        action = self._validated_action(action, state, did)
        # Final safety: if the expanded MOVE would be infeasible, fall back.
        if action.get("type") == "MOVE":
            tick_now = int(state.get("tick", 0))
            pred = self.predictor.predict_move(
                drone,
                float(action["x"]),
                float(action["y"]),
                tick=tick_now,
            )
            active_nfzs_now = self.predictor.active_nfzs_at(tick_now)
            start_in_nfz = any(
                distance(
                    float(drone["x"]),
                    float(drone["y"]),
                    float(z["x"]),
                    float(z["y"]),
                )
                <= float(z["radius"])
                for z in active_nfzs_now
            )
            ends_in_nfz = any(
                distance(
                    float(pred["x"]),
                    float(pred["y"]),
                    float(z["x"]),
                    float(z["y"]),
                )
                <= float(z["radius"])
                for z in active_nfzs_now
            )
            nfz_bad = pred["nfz_hit"] and not (start_in_nfz and not ends_in_nfz)
            if pred["crashed"] or nfz_bad:
                action = make_idle_action(did, "fallback")
        return action


__all__ = ["SkyFleetController"]
