from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_fleet_draft
from rl import controller as controller_module
from rl.controller import SkyFleetController
from rl.env import (
    TrainingEnv,
    list_public_scenario_paths,
    load_scenario,
)
from rl.eval import (
    audit_runtime_dependencies,
    evaluate_scenario,
    evaluate_scenarios,
    load_controller,
)
from rl.features import CANDIDATE_KINDS, extract_global_features
from rl.policy import Policy, PolicyConfig
from rl.types import Candidate, TaskAssignment
from rl.utils import validate_action_list

MISSING_POLICY_PATH = (
    Path(__file__).resolve().parent / "missing_policy_weights.npz"
)

ROOT = Path(__file__).resolve().parents[1]


def _mask_scenario() -> dict:
    return {
        "id": "mask_test",
        "name": "Mask Test",
        "biome": "valley",
        "seed": 3,
        "max_ticks": 30,
        "fleet_budget": 110,
        "max_fleet_size": 1,
        "default_fleet": [{"drone_class": "RUNNER", "home_hub": "H1"}],
        "hubs": [
            {
                "id": "H1",
                "name": "H1",
                "x": 100.0,
                "y": 100.0,
                "charge_pads": 1,
            }
        ],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": [],
        "hidden_orders": [],
    }


def _mask_candidates() -> list[Candidate]:
    return [
        Candidate(
            candidate_id="c0_idle",
            drone_id="D01_R",
            kind="idle",
            action={"type": "IDLE", "drone_id": "D01_R"},
            metadata={},
        ),
        Candidate(
            candidate_id="c1_charge",
            drone_id="D01_R",
            kind="charge",
            action={"type": "CHARGE", "drone_id": "D01_R", "hub_id": "H1"},
            target_hub_id="H1",
            metadata={
                "battery_ratio": 0.5,
                "power_status": "ONLINE",
                "at_hub": True,
                "dist": 0.0,
            },
        ),
        Candidate(
            candidate_id="c2_unsafe_move",
            drone_id="D01_R",
            kind="reposition",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 900.0,
                "y": 900.0,
            },
            target_hub_id="H1",
            target_point=(900.0, 900.0),
            metadata={"dist": 1131.4, "at_hub": False},
        ),
        Candidate(
            candidate_id="c3_safe_move",
            drone_id="D01_R",
            kind="reposition",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 150.0,
                "y": 100.0,
            },
            target_hub_id="H1",
            target_point=(150.0, 100.0),
            metadata={"dist": 50.0, "at_hub": False},
        ),
    ]


class TestController(unittest.TestCase):
    def test_select_fleet_valid_and_deterministic(self) -> None:
        for path in list_public_scenario_paths():
            scenario = load_scenario(path)
            engine = SimulationEngine(scenario, record_replay=False)
            init_config = engine.get_init_config()
            ctrl = SkyFleetController(init_config)
            draft = ctrl.select_fleet(init_config)
            draft2 = SkyFleetController(init_config).select_fleet(init_config)
            self.assertIs(type(draft), list)
            self.assertEqual(draft, draft2)
            known_hubs = {h["id"] for h in scenario["hubs"]}
            norm, errors = validate_fleet_draft(
                draft,
                fleet_budget=int(scenario["fleet_budget"]),
                max_fleet_size=int(scenario["max_fleet_size"]),
                known_hub_ids=known_hubs,
            )
            self.assertEqual(errors, [])
            self.assertGreaterEqual(len(norm), 1)
            self.assertLessEqual(len(norm), int(scenario["max_fleet_size"]))

    def test_public_runs_no_crashes_invalid_and_baseline_score(self) -> None:
        controller_cls, _ = load_controller("bot.py")
        scenarios = [load_scenario(p) for p in list_public_scenario_paths()]
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            summary = evaluate_scenarios(controller_cls, scenarios)
        for res in summary["results"]:
            self.assertGreater(res["score"], 0.0, res["scenario_id"])
            self.assertEqual(res["stats"]["crashed_drones"], 0, res["scenario_id"])
            self.assertEqual(res["stats"]["nfz_violations"], 0, res["scenario_id"])
            self.assertEqual(res["stats"]["invalid_actions"], 0, res["scenario_id"])
            self.assertTrue(res["runtime_ok"], res["scenario_id"])
        self.assertGreater(summary["aggregate"]["final_score"], 151.51)

    def test_controller_determinism(self) -> None:
        scenario = load_scenario(list_public_scenario_paths()[0])
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            result = evaluate_scenario(
                SkyFleetController, scenario, check_determinism=True
            )
        self.assertTrue(result["deterministic"])
        self.assertEqual(result["stats"]["crashed_drones"], 0)

    def test_docked_outage_wait_then_charge(self) -> None:
        scenario = {
            "id": "outage_wait",
            "name": "Outage Wait",
            "biome": "valley",
            "seed": 7,
            "max_ticks": 30,
            "fleet_budget": 1000,
            "max_fleet_size": 4,
            "drones": [
                {
                    "drone_class": "RUNNER",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 15.0,
                }
            ],
            "hubs": [
                {
                    "id": "H1",
                    "name": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "charge_pads": 1,
                }
            ],
            "storms": [],
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "no_fly_zones": [],
            "hub_blackouts": [
                {
                    "id": "BO-1",
                    "hub_id": "H1",
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 10,
                }
            ],
            "recon_zones": [],
            "orders": [],
            "hidden_orders": [],
        }
        env = TrainingEnv(scenario)
        obs = env.reset()
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            ctrl = SkyFleetController(env.init_config)
            initial_battery = obs["drones"][0]["battery"]
            for _ in range(20):
                actions = ctrl.decide(obs)
                self.assertIsInstance(actions, list)
                obs, info = env.step(actions)
                self.assertFalse(info.crashes)
                self.assertEqual(info.nfz_violations, [])
                self.assertEqual(info.invalid_errors, [])
        self.assertFalse(env.done)
        final_battery = next(
            d["battery"] for d in obs["drones"] if d["id"] == "D01_R"
        )
        self.assertGreater(final_battery, initial_battery)

    def test_runtime_dependency_audit_passes(self) -> None:
        audit = audit_runtime_dependencies("bot.py")
        self.assertTrue(audit["ok"], audit["violations"])

    def test_policy_weight_loading_and_safe_fallback(self) -> None:
        scenario = load_scenario(list_public_scenario_paths()[0])
        env = TrainingEnv(scenario)
        obs = env.reset()
        config = env.init_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.npz"
            ctrl_missing = SkyFleetController(config, policy_path=missing)
            self.assertIsNone(ctrl_missing.policy)
            self.assertIsNone(ctrl_missing.policy_path)
            self.assertIsNone(ctrl_missing.policy_error)
            actions_missing = ctrl_missing.decide(obs)
            self.assertIsInstance(actions_missing, list)
            self.assertTrue(actions_missing)

            corrupt = root / "corrupt.npz"
            corrupt.write_bytes(b"not a valid npz")
            ctrl_corrupt = SkyFleetController(config, policy_path=corrupt)
            self.assertIsNone(ctrl_corrupt.policy)
            self.assertEqual(ctrl_corrupt.policy_path, corrupt)
            self.assertIsNotNone(ctrl_corrupt.policy_error)
            actions_corrupt = ctrl_corrupt.decide(obs)
            self.assertIsInstance(actions_corrupt, list)
            self.assertTrue(actions_corrupt)

            policy_path = root / "policy.npz"
            Policy.random_init(
                PolicyConfig(
                    global_hidden=8, trunk_hidden=8, value_hidden=4
                ),
                seed=2,
            ).save(policy_path)
            ctrl_a = SkyFleetController(config, policy_path=policy_path)
            ctrl_b = SkyFleetController(config, policy_path=policy_path)
            self.assertIsNotNone(ctrl_a.policy)
            self.assertEqual(ctrl_a.policy_path, policy_path)
            self.assertIsNone(ctrl_a.policy_error)
            actions_a = ctrl_a.decide(obs)
            actions_b = ctrl_b.decide(obs)
            self.assertEqual(actions_a, actions_b)
            validation = validate_action_list(
                actions_a,
                {d["id"] for d in obs["drones"]},
                {h["id"] for h in obs["hubs"]},
                {o["id"] for o in obs["orders"]},
                map_size=float(obs["map_size"]),
            )
            self.assertTrue(validation.ok, validation.errors)
            env2 = TrainingEnv(scenario)
            env2.reset()
            _, info = env2.step(actions_a)
            self.assertEqual(info.invalid_errors, [])
            self.assertEqual(info.crashes, [])

    def test_policy_candidate_mask_safety_topk_task_and_fallback(self) -> None:
        scenario = _mask_scenario()
        env = TrainingEnv(scenario)
        state = env.reset()
        config = env.init_config
        ctrl = SkyFleetController(config, policy_path=MISSING_POLICY_PATH)
        ctrl.predictor.update(state)
        drone = state["drones"][0]
        candidates = _mask_candidates()
        base = [True, True, True, True]

        safe_mask = ctrl.policy_candidate_mask(
            state, drone, candidates, base, task=None
        )
        # Docked non-MOVE actions are safe; far MOVE is filtered; top-2
        # heuristic choices are idle (0.0) and nearby reposition (~-0.0075).
        self.assertEqual(safe_mask, [True, False, False, True])

        task = TaskAssignment(
            drone_id="D01_R",
            kind="charge",
            hub_id="H1",
        )
        with_task = ctrl.policy_candidate_mask(
            state, drone, candidates, base, task=task
        )
        self.assertEqual(with_task, [True, True, False, True])

        restricted = ctrl.policy_candidate_mask(
            state, drone, candidates, [False, True, True, False], task=None
        )
        self.assertEqual(restricted, [False, True, False, False])

        none_mask = ctrl.policy_candidate_mask(
            state, drone, candidates, [False, False, False, False], task=None
        )
        self.assertEqual(none_mask, [False, False, False, False])

        # Low battery airborne: every reserve check fails, so the fallback
        # keeps exactly the highest-heuristic base-valid candidate (idle).
        low_state = dict(state)
        low_drone = dict(drone)
        low_drone["x"] = 500.0
        low_drone["y"] = 500.0
        low_drone["battery"] = 1.0
        low_state["drones"] = [low_drone]
        ctrl.predictor.update(low_state)
        fallback = ctrl.policy_candidate_mask(
            low_state, low_drone, candidates, base, task=None
        )
        self.assertEqual(fallback, [True, False, False, False])

    def test_runtime_policy_selection_uses_masked_decision(self) -> None:
        scenario = _mask_scenario()
        env = TrainingEnv(scenario)
        state = env.reset()
        ctrl = SkyFleetController(
            env.init_config, policy_path=MISSING_POLICY_PATH
        )
        ctrl.predictor.update(state)
        drone = state["drones"][0]
        candidates = _mask_candidates()
        global_features = extract_global_features(state)

        class RecordingPolicy:
            def __init__(self) -> None:
                self.masks: list[list[bool]] = []

            def select_from_decision(self, decision, *, deterministic=True):
                self.masks.append([bool(v) for v in decision.mask])
                for idx, keep in enumerate(decision.mask):
                    if keep:
                        return idx
                return None

        class OutOfMaskPolicy:
            def select_from_decision(self, decision, *, deterministic=True):
                return 2

        recorder = RecordingPolicy()
        ctrl.policy = recorder
        chosen = ctrl._select_policy_candidate(
            state,
            drone,
            candidates,
            [True, True, True, True],
            None,
            global_features,
        )
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.candidate_id, "c0_idle")
        self.assertEqual(recorder.masks, [[True, False, False, True]])

        ctrl.policy = OutOfMaskPolicy()
        self.assertIsNone(
            ctrl._select_policy_candidate(
                state,
                drone,
                candidates,
                [True, True, True, True],
                None,
                global_features,
            )
        )
        self.assertIsNone(
            ctrl._select_policy_candidate(
                state, drone, candidates, [True, True, True, True], None, None
            )
        )

    def test_policy_selection_used_and_failure_falls_back(self) -> None:
        # No-order docked scenario: scheduler task is idle and mask permits it,
        # so the policy's idle selection must be respected.
        idle_scenario = _mask_scenario()
        idle_env = TrainingEnv(idle_scenario)
        idle_obs = idle_env.reset()
        idle_config = idle_env.init_config

        class IdlePolicy:
            def __init__(self) -> None:
                self.calls = 0

            def select_from_decision(self, decision, *, deterministic=True):
                self.calls += 1
                idle_col = CANDIDATE_KINDS.index("idle")
                for idx in range(len(decision.mask)):
                    if (
                        bool(decision.mask[idx])
                        and decision.candidate_features[idx, idle_col] > 0.5
                    ):
                        return idx
                return None

        class BrokenPolicy:
            def select_from_decision(self, decision, *, deterministic=True):
                raise RuntimeError("simulated policy failure")

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.npz"
            ctrl_idle = SkyFleetController(idle_config, policy_path=missing)
            idle_policy = IdlePolicy()
            ctrl_idle.policy = idle_policy
            actions_idle = ctrl_idle.decide(idle_obs)
            self.assertEqual(idle_policy.calls, 1)
            active_ids = [
                d["id"]
                for d in idle_obs["drones"]
                if not d.get("crashed", False)
            ]
            self.assertEqual(
                {a["drone_id"] for a in actions_idle}, set(active_ids)
            )
            for action in actions_idle:
                self.assertEqual(action["type"], "IDLE")

            scenario = load_scenario(list_public_scenario_paths()[0])
            env = TrainingEnv(scenario)
            obs = env.reset()
            config = env.init_config
            heuristic = SkyFleetController(config, policy_path=missing)
            expected = heuristic.decide(obs)
            ctrl_broken = SkyFleetController(config, policy_path=missing)
            ctrl_broken.policy = BrokenPolicy()
            actions_broken = ctrl_broken.decide(obs)
            self.assertEqual(actions_broken, expected)


if __name__ == "__main__":
    unittest.main()
