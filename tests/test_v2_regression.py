from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from rl import controller as controller_module
from rl.candidates import ReservationState, valid_mask
from rl.controller import SkyFleetController
from rl.env import TrainingEnv
from rl.features import (
    CANDIDATE_DIM,
    DRONE_DIM,
    FEATURE_SCHEMA,
    FEATURE_VERSION,
    GLOBAL_DIM,
)
from rl.policy import Policy

MISSING_POLICY_PATH = (
    Path(__file__).resolve().parent / "missing_policy_weights.npz"
)


def _heavy_delivery_scenario() -> dict:
    return {
        "id": "v2_heavy_delivery",
        "name": "V2 Heavy Delivery",
        "biome": "valley",
        "seed": 17,
        "max_ticks": 60,
        "fleet_budget": 150,
        "max_fleet_size": 1,
        "default_fleet": [
            {"drone_class": "SCOUT", "home_hub": "H1"}
        ],
        "hubs": [
            {
                "id": "H1",
                "name": "Hub 1",
                "x": 200.0,
                "y": 200.0,
                "charge_pads": 2,
            }
        ],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": [
            {
                "id": "O1",
                "x": 230.0,
                "y": 200.0,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": 9.0,
                "priority": "CRITICAL",
                "spawn_tick": 0,
                "deadline_tick": 50,
                "expire_tick": 70,
                "base_reward": 200.0,
                "perishable": False,
                "decay_rate": 0.0,
            }
        ],
        "hidden_orders": [],
    }


class TestV2Regression(unittest.TestCase):
    def test_heavy_recruited_and_delivers_heavy_order_end_to_end(self) -> None:
        scenario = _heavy_delivery_scenario()
        env = TrainingEnv(scenario)
        obs = env.reset()
        config = env.init_config
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(config)
        draft = controller.select_fleet(config)
        self.assertIs(type(draft), list)
        self.assertEqual(
            draft, [{"drone_class": "HEAVY", "home_hub": "H1"}]
        )
        obs = env.reset(fleet_draft=draft)
        self.assertEqual(obs["drones"][0]["drone_class"], "HEAVY")

        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(env.init_config)
        while not env.done:
            actions = controller.decide(obs)
            self.assertIs(type(actions), list)
            obs, _info = env.step(actions)
        score = env.engine.get_score()
        stats = score["stats"]
        self.assertEqual(stats["delivered_orders"], 1)
        self.assertEqual(stats["crashed_drones"], 0)
        self.assertEqual(stats["nfz_violations"], 0)
        self.assertEqual(stats["invalid_actions"], 0)
        deliveries = [
            e for e in env.engine.events if e.get("type") == "DELIVERY"
        ]
        self.assertTrue(deliveries)
        self.assertTrue(deliveries[0]["drone_id"].endswith("_H"))

    def test_inside_visible_nfz_escape_candidate_survives_safety_mask(self) -> None:
        scenario = {
            "id": "v2_nfz_escape",
            "name": "V2 NFZ Escape",
            "biome": "valley",
            "seed": 23,
            "max_ticks": 20,
            "fleet_budget": 1000,
            "max_fleet_size": 2,
            "default_fleet": [
                {"drone_class": "SCOUT", "home_hub": "H1"}
            ],
            "drones": [
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 200.0,
                    "y": 200.0,
                    "battery": 40.0,
                }
            ],
            "hubs": [
                {
                    "id": "H1",
                    "name": "Hub 1",
                    "x": 100.0,
                    "y": 100.0,
                    "charge_pads": 2,
                }
            ],
            "storms": [],
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "no_fly_zones": [
                {
                    "id": "NFZ-1",
                    "x": 200.0,
                    "y": 200.0,
                    "radius": 80.0,
                    "warn_tick": 0,
                    "start_tick": 5,
                    "end_tick": 15,
                }
            ],
            "hub_blackouts": [],
            "recon_zones": [],
            "orders": [],
            "hidden_orders": [],
        }
        env = TrainingEnv(scenario)
        obs = env.reset()
        config = env.init_config
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(config)
        controller.predictor.update(obs)
        drone = obs["drones"][0]
        tasks = controller.scheduler.schedule(
            obs, controller.predictor, controller.planner
        )
        task = next(t for t in tasks if t.drone_id == drone["id"])
        self.assertEqual(task.kind, "evade")
        candidates = controller.generator.generate(
            obs, drone, controller.predictor, ReservationState()
        )
        base_mask = valid_mask(candidates, ReservationState(), obs)
        policy_mask = controller.policy_candidate_mask(
            obs, drone, candidates, base_mask, task=task
        )
        selected = [
            c.kind for c, keep in zip(candidates, policy_mask) if keep
        ]
        self.assertIn("evade", selected)
        self.assertNotIn("idle", selected)
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            action = SkyFleetController(config).decide(obs)[0]
        self.assertEqual(action["type"], "MOVE")

    def test_runtime_weights_metadata_when_present(self) -> None:
        weights_path = Path(controller_module.DEFAULT_POLICY_PATH)
        if not weights_path.is_file():
            self.skipTest("runtime weights not present")
        policy = Policy.load(weights_path)
        metadata = policy.metadata()
        self.assertEqual(metadata["feature_version"], FEATURE_VERSION)
        self.assertEqual(metadata["feature_schema"], FEATURE_SCHEMA)
        self.assertEqual(metadata["global_dim"], GLOBAL_DIM)
        self.assertEqual(metadata["drone_dim"], DRONE_DIM)
        self.assertEqual(metadata["candidate_dim"], CANDIDATE_DIM)
        self.assertEqual(metadata["activation"], "tanh")


if __name__ == "__main__":
    unittest.main()
