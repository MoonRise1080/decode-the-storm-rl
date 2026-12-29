from __future__ import annotations

import copy
import unittest
from pathlib import Path

from skyfleet.engine import SimulationEngine
from rl.env import (
    BatchEnv,
    TrainingEnv,
    compute_total_possible_weighted,
    list_public_scenario_paths,
    load_scenario,
)

ROOT = Path(__file__).resolve().parents[1]


def tiny_scenario(max_ticks: int = 5, scenario_id: str = "tiny") -> dict:
    return {
        "id": scenario_id,
        "name": "Tiny Test",
        "biome": "valley",
        "seed": 123,
        "max_ticks": max_ticks,
        "fleet_budget": 1000,
        "max_fleet_size": 4,
        "default_fleet": [{"drone_class": "SCOUT", "home_hub": "H1"}],
        "hubs": [
            {"id": "H1", "name": "Hub 1", "x": 100.0, "y": 100.0, "charge_pads": 2}
        ],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": [
            {
                "id": "O1",
                "x": 100.0,
                "y": 110.0,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": 1.0,
                "priority": "CRITICAL",
                "spawn_tick": 0,
                "deadline_tick": 50,
                "expire_tick": 60,
                "base_reward": 100.0,
                "perishable": False,
                "decay_rate": 0.0,
            }
        ],
        "hidden_orders": [],
    }


class TestTrainingEnv(unittest.TestCase):
    def test_reset_determinism(self) -> None:
        scenario = load_scenario(list_public_scenario_paths()[0])
        env = TrainingEnv(scenario)
        obs1 = env.reset(seed=11)
        obs2 = env.reset(seed=11)
        self.assertEqual(obs1, obs2)
        actions = []
        obs_a, info_a = env.step(actions)
        env.reset(seed=11)
        obs_b, info_b = env.step(actions)
        self.assertEqual(obs_a, obs_b)
        self.assertEqual(info_a.score, info_b.score)

        # Two independent envs with same seed/scenario agree.
        env2 = TrainingEnv(scenario)
        env2.reset(seed=11)
        env2.step(actions)
        obs_c = env2.observation
        self.assertEqual(env.observation, obs_c)

    def test_step_matches_direct_engine(self) -> None:
        scenario = load_scenario(list_public_scenario_paths()[0])
        env = TrainingEnv(scenario)
        obs = env.reset()
        engine = SimulationEngine(copy.deepcopy(scenario), record_replay=False)
        self.assertEqual(obs, engine.get_observation())

        did = obs["drones"][0]["id"]
        actions = [{"type": "MOVE", "drone_id": did, "x": 520.0, "y": 430.0}]
        env_obs, info = env.step(actions)
        engine.step(actions)
        self.assertEqual(env_obs, engine.get_observation())
        self.assertEqual(info.score, engine.get_score())
        self.assertEqual(env.observation, engine.get_observation())
        self.assertAlmostEqual(info.battery_used_delta, engine.total_battery_used)
        self.assertEqual(info.tick, 0)
        self.assertFalse(info.done)

        # A second idle tick stays in sync.
        env_obs2, info2 = env.step([])
        engine.step([])
        self.assertEqual(env_obs2, engine.get_observation())
        self.assertEqual(info2.score, engine.get_score())

    def test_validation_and_invalid_events(self) -> None:
        env = TrainingEnv(tiny_scenario())
        obs = env.reset()
        did = obs["drones"][0]["id"]
        bad_actions = [
            {"type": "MOVE", "drone_id": did, "x": 120.0, "y": 100.0},
            {"type": "MOVE", "drone_id": did, "x": 130.0, "y": 100.0},  # duplicate
            {"type": "MOVE", "drone_id": "NOPE", "x": 10.0, "y": 10.0},
            {"type": "MOVE", "drone_id": did, "x": 2000.0, "y": 0.0},
        ]
        valid, errors = env.validate_actions(bad_actions)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["x"], 120.0)
        self.assertEqual(len(errors), 3)
        self.assertEqual(len(env.filter_valid_actions(bad_actions)), 1)

        _, info = env.step(bad_actions)
        self.assertEqual(info.invalid_actions_delta, 3)
        self.assertEqual(len(info.invalid_errors), 3)
        self.assertEqual(info.score["stats"]["invalid_actions"], 3)
        self.assertIsNotNone(env.engine)
        self.assertEqual(env.engine.invalid_actions, 3)

    def test_reward_info_and_delivery_enriched(self) -> None:
        env = TrainingEnv(tiny_scenario(max_ticks=3))
        obs = env.reset()
        did = obs["drones"][0]["id"]
        self.assertEqual(len(obs["orders"]), 1)
        self.assertEqual(obs["orders"][0]["id"], "O1")

        # Tick 0: LOAD O1 at H1.
        _, load_info = env.step(
            [
                {
                    "type": "LOAD",
                    "drone_id": did,
                    "hub_id": "H1",
                    "order_ids": ["O1"],
                }
            ]
        )
        self.assertEqual(load_info.order_status_counts.get("LOADED"), 1)
        self.assertEqual(load_info.battery_used_delta, 0.0)

        # Tick 1: DELIVER O1 within delivery radius.
        _, deliver_info = env.step(
            [{"type": "DELIVER", "drone_id": did, "order_id": "O1"}]
        )
        self.assertEqual(len(deliver_info.deliveries), 1)
        self.assertEqual(len(deliver_info.delivered_orders), 1)
        dorder = deliver_info.delivered_orders[0]
        self.assertEqual(dorder["id"], "O1")
        self.assertEqual(dorder["status"], "DELIVERED")
        self.assertEqual(dorder["delivery_event"]["freshness"], 1.0)
        self.assertGreater(deliver_info.useful_work_delta, 0.0)
        self.assertGreater(deliver_info.score_delta, 0.0)
        self.assertEqual(deliver_info.order_status_counts.get("DELIVERED"), 1)

        # Tick 2: finish episode.
        _, final_info = env.step([])
        self.assertTrue(final_info.done)
        self.assertEqual(final_info.score, env.engine.get_score())
        with self.assertRaises(RuntimeError):
            env.step([])

    def test_batch_env_and_snapshot(self) -> None:
        s1 = tiny_scenario(max_ticks=1, scenario_id="b1")
        s2 = tiny_scenario(max_ticks=1, scenario_id="b2")
        batch = BatchEnv([s1, s2], auto_reset=True)
        obs_list = batch.reset([7, 8])
        self.assertEqual(len(obs_list), 2)
        results = batch.step([[], []])
        self.assertEqual(len(results), 2)
        for _, info in results:
            self.assertTrue(info.done)
            self.assertFalse(info.episode_reset)
        results2 = batch.step([[], []])
        for _, info in results2:
            self.assertTrue(info.episode_reset)
            self.assertTrue(info.done)

        # Snapshot includes hidden orders in public scenario.
        pub2 = load_scenario(
            ROOT / "scenarios" / "pub_02_gale_corridor.json"
        )
        env = TrainingEnv(pub2)
        env.reset()
        self.assertEqual(len(env.orders_snapshot()), 155)
        self.assertGreater(env.total_possible_weighted, 0.0)
        self.assertAlmostEqual(
            env.total_possible_weighted,
            compute_total_possible_weighted(pub2),
        )


if __name__ == "__main__":
    unittest.main()
