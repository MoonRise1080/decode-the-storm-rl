"""Runtime controller wiring forward model, scheduler, planner, and policy.

Loads the trained NumPy masked policy from `rl/weights/policy.npz` when
present and selects among masked scheduler/planner candidates (deterministic
argmax); falls back safely to the rule-based heuristic if weights are absent,
invalid, or policy selection fails.

Runtime dependencies: Python stdlib + NumPy + `skyfleet` helpers.
Never reads scenario JSON files; only uses `config` and per-tick `state`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from skyfleet.helpers import (
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    NFZ_EXTRA_DRAIN,
    STORM_BATTERY_MULT,
    WEIGHT_DRAIN_COEFF,
    distance,
    eta_ticks,
    intersects_nfz,
    intersects_storm,
)

from .candidates import (
    CandidateConfig,
    CandidateGenerator,
    ReservationState,
    commit_candidate,
    valid_mask,
)
from .features import (
    DecisionFeatures,
    candidate_matches_task,
    coerce_mask,
    extract_candidate_matrix,
    extract_drone_features,
    extract_global_features,
)
from .forward_model import WorldPredictor
from .motion_planner import MotionConfig, MotionPlanner
from .policy import Policy
from .scheduler import SchedulerConfig, TaskScheduler
from .types import Candidate, TaskAssignment
from .utils import (
    find_dock_hub,
    make_idle_action,
    validate_action_dict,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "weights" / "policy.npz"
POLICY_BATTERY_MARGIN = 12.0
POLICY_ENERGY_SAFETY_FACTOR = 1.15
POLICY_CANDIDATE_TOPK = 2


class SkyFleetController:
    """Policy + rule-based controller over the scheduler/candidate/planner pipeline."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        policy_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.map_size = float(config.get("map_size", 1000.0))
        self.predictor = WorldPredictor(config=config)
        self.generator = CandidateGenerator(CandidateConfig())
        self.planner = MotionPlanner(MotionConfig())
        self.scheduler = TaskScheduler(SchedulerConfig())
        self.policy: Policy | None = None
        self.policy_path: Path | None = None
        self.policy_error: str | None = None
        self._load_policy(policy_path)
        self._last_tasks: dict[str, TaskAssignment] = {}
        self._last_actions: list[dict[str, Any]] = []

    def _load_policy(self, policy_path: str | Path | None) -> None:
        path = (
            Path(policy_path)
            if policy_path is not None
            else DEFAULT_POLICY_PATH
        )
        if not path.is_file():
            return
        self.policy_path = path
        try:
            self.policy = Policy.load(path)
        except Exception as exc:  # Corrupt/incompatible weights -> heuristic fallback.
            self.policy = None
            self.policy_error = str(exc)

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

    def _move_energy_estimate(
        self,
        drone: dict[str, Any],
        target_x: float,
        target_y: float,
        tick: int,
        payload_weight: float,
    ) -> float:
        """Conservative route energy estimate matching scheduler cost model."""
        x = float(drone.get("x", 0.0))
        y = float(drone.get("y", 0.0))
        dist = distance(x, y, target_x, target_y)
        if dist <= 1e-6:
            return 0.0
        drone_class = str(drone.get("drone_class", "SCOUT")).upper()
        spec = DRONE_SPECS.get(drone_class, DRONE_SPECS["SCOUT"])
        max_speed = float(drone.get("max_speed", spec["max_speed"]))
        base_drain = float(drone.get("base_drain", spec["base_drain"]))
        storms = self.predictor.storms_at(tick)
        nfzs = self.predictor.active_nfzs_at(tick)
        storm_hit = bool(
            storms and intersects_storm(x, y, target_x, target_y, storms)
        )
        nfz_hit = bool(
            nfzs and intersects_nfz(x, y, target_x, target_y, nfzs)
        )
        try:
            eta = int(
                eta_ticks(
                    drone,
                    target_x,
                    target_y,
                    wind=self.predictor.wind_at(tick),
                    storms=storms,
                    no_fly_zones=nfzs,
                )
            )
        except Exception:
            eta = max(1, int(dist / max(1.0, max_speed)))
        eta = max(1, eta)
        energy = (
            base_drain * eta
            + DIST_DRAIN_COEFF * dist
            + WEIGHT_DRAIN_COEFF * float(payload_weight) * eta
        ) * (STORM_BATTERY_MULT if storm_hit else 1.0)
        if nfz_hit:
            energy += NFZ_EXTRA_DRAIN
        return float(energy)

    def policy_candidate_mask(
        self,
        state: dict[str, Any],
        drone: dict[str, Any],
        candidates: list[Candidate],
        mask: list[bool] | Any,
        task: TaskAssignment | None = None,
    ) -> list[bool]:
        """Battery-reserve safety + scheduler/top-K candidate mask for policy."""
        mask_arr = coerce_mask(mask, len(candidates))
        base = [bool(v) for v in mask_arr]
        if not any(base):
            return base
        hubs = list(state.get("hubs", []))
        if not hubs:
            return base
        tick = int(state.get("tick", 0))
        x = float(drone.get("x", 0.0))
        y = float(drone.get("y", 0.0))
        battery = float(drone.get("battery", 0.0))
        payload = float(drone.get("payload_weight", 0.0))
        docked = find_dock_hub(x, y, hubs)
        nearest_hub = min(
            hubs,
            key=lambda h: (
                distance(x, y, float(h["x"]), float(h["y"])),
                str(h.get("id", "")),
            ),
        )
        return_drone = dict(drone)
        return_drone["x"] = x
        return_drone["y"] = y
        return_drone["payload_weight"] = 0.0
        current_return_energy = self._move_energy_estimate(
            return_drone,
            float(nearest_hub["x"]),
            float(nearest_hub["y"]),
            tick,
            0.0,
        )
        safe = [False] * len(candidates)
        for idx, candidate in enumerate(candidates):
            if not base[idx]:
                continue
            action = candidate.action if isinstance(candidate.action, dict) else {}
            meta = (
                candidate.metadata
                if isinstance(candidate.metadata, dict)
                else {}
            )
            atype = str(action.get("type", "")).upper()
            if atype != "MOVE":
                if docked is not None:
                    safe[idx] = True
                    continue
                post_battery = float(
                    meta.get("predicted_battery", battery)
                )
                safe[idx] = (
                    post_battery + 1e-9
                    >= current_return_energy + POLICY_BATTERY_MARGIN
                )
                continue
            point = candidate.target_point
            if point is not None:
                tx, ty = float(point[0]), float(point[1])
            else:
                tx = float(action.get("x", x))
                ty = float(action.get("y", y))
            out_energy = self._move_energy_estimate(
                drone, tx, ty, tick, payload
            )
            target_docked = find_dock_hub(tx, ty, hubs)
            if target_docked is not None:
                needed = out_energy
            else:
                target_hub = min(
                    hubs,
                    key=lambda h: (
                        distance(tx, ty, float(h["x"]), float(h["y"])),
                        str(h.get("id", "")),
                    ),
                )
                target_return_drone = dict(return_drone)
                target_return_drone["x"] = tx
                target_return_drone["y"] = ty
                return_energy = self._move_energy_estimate(
                    target_return_drone,
                    float(target_hub["x"]),
                    float(target_hub["y"]),
                    tick,
                    0.0,
                )
                needed = out_energy + return_energy
            needed *= POLICY_ENERGY_SAFETY_FACTOR
            safe[idx] = (
                battery + 1e-9 >= needed + POLICY_BATTERY_MARGIN
            )
        if not any(safe):
            # Fallback when reserve checks reject everything: keep the single
            # highest-heuristic valid candidate selectable.
            best_idx: int | None = None
            best_key: tuple[float, str] | None = None
            for idx, candidate in enumerate(candidates):
                if not base[idx]:
                    continue
                key = (
                    float(self.heuristic_candidate_score(candidate, state)),
                    str(candidate.candidate_id),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_idx = idx
            if best_idx is not None:
                safe[best_idx] = True
        if int(POLICY_CANDIDATE_TOPK) <= 0:
            return safe
        safe_indices = [idx for idx, keep in enumerate(safe) if keep]
        selected: set[int] = set()
        if task is not None:
            for idx in safe_indices:
                if candidate_matches_task(candidates[idx], task):
                    selected.add(idx)
        ranked = sorted(
            safe_indices,
            key=lambda idx: (
                float(
                    self.heuristic_candidate_score(candidates[idx], state)
                ),
                str(candidates[idx].candidate_id),
            ),
            reverse=True,
        )
        for idx in ranked[: int(POLICY_CANDIDATE_TOPK)]:
            selected.add(idx)
        if not selected and ranked:
            selected.add(ranked[0])
        return [idx in selected for idx in range(len(candidates))]

    def _select_policy_candidate(
        self,
        state: dict[str, Any],
        drone: dict[str, Any],
        candidates: list[Candidate],
        mask: list[bool],
        task: TaskAssignment | None,
        global_features: Any,
    ) -> Candidate | None:
        """Select a masked candidate with the trained NumPy policy (argmax)."""
        if self.policy is None or global_features is None:
            return None
        mask_arr = coerce_mask(mask, len(candidates))
        if not bool(mask_arr.any()):
            return None
        for candidate in candidates:
            candidate.score = float(
                self.heuristic_candidate_score(candidate, state)
            )
        safe_mask = self.policy_candidate_mask(
            state, drone, candidates, mask_arr.tolist(), task=task
        )
        mask_arr = coerce_mask(safe_mask, len(candidates))
        if not bool(mask_arr.any()):
            return None
        decision = DecisionFeatures(
            global_features=global_features,
            drone_features=extract_drone_features(state, drone),
            candidate_features=extract_candidate_matrix(
                state, drone, candidates, task
            ),
            mask=mask_arr,
        )
        try:
            index = self.policy.select_from_decision(
                decision, deterministic=True
            )
        except Exception:
            return None
        if (
            index is None
            or index < 0
            or index >= len(candidates)
            or not bool(mask_arr[index])
        ):
            return None
        return candidates[index]

    # ------------------------------------------------------------------ decide
    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        self.predictor.update(state)
        tasks = self.scheduler.schedule(state, self.predictor, self.planner)
        task_by_drone = {t.drone_id: t for t in tasks}
        reservations = ReservationState()
        actions: list[dict[str, Any]] = []
        global_features = (
            extract_global_features(state)
            if self.policy is not None
            else None
        )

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
            chosen: Candidate | None = None
            if self.policy is not None:
                chosen = self._select_policy_candidate(
                    state, drone, candidates, mask, task, global_features
                )
            if chosen is None:
                pool = matching if matching else valid_candidates
                chosen = max(
                    pool,
                    key=lambda c: (
                        self.heuristic_candidate_score(c, state),
                        c.candidate_id,
                    ),
                )
            action = self.expand_and_validate_candidate(
                chosen, drone, state, reservations
            )
            actions.append(action)
            if action.get("type") != "IDLE":
                commit_candidate(chosen, reservations, state)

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


__all__ = ["DEFAULT_POLICY_PATH", "SkyFleetController"]
