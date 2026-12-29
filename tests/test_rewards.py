from __future__ import annotations

import unittest

from rl.env import TrainingEnv
from rl.rewards import (
    RewardCalculator,
    RewardConfig,
    delivery_core_rewards,
    shaping_schedule,
)


def base_scenario(**overrides) -> dict:
    scenario = {
        "id": "reward_tiny",
        "name": "Reward Tiny",
        "biome": "valley",
        "seed": 5,
        "max_ticks": 4,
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
                "deadline_tick": 10,
                "expire_tick": 30,
                "base_reward": 100.0,
                "perishable": False,
                "decay_rate": 0.0,
            }
        ],
        "hidden_orders": [],
    }
    scenario.update(overrides)
    return scenario


def run_episode(env: TrainingEnv, actions_by_tick: list[list[dict]], config=None):
    obs = env.reset()
    W = env.total_possible_weighted
    calc = RewardCalculator(
        W, config=config or RewardConfig(), initial_observation=obs
    )
    rewards = []
    infos = []
    while not env.done:
        idx = len(infos)
        actions = actions_by_tick[idx] if idx < len(actions_by_tick) else []
        obs, info = env.step(actions)
        infos.append(info)
        rewards.append(calc.compute(info))
    return rewards, infos


class TestRewards(unittest.TestCase):
    def test_delivery_formula_components(self) -> None:
        order = {
            "id": "O1",
            "priority": "CRITICAL",
            "base_reward": 100.0,
            "delivered_freshness": 1.0,
            "delivered_tick": 1,
            "deadline_tick": 10,
            "spawn_tick": 0,
            "delivery_event": {"drone_id": "D01_S", "ontime": True},
        }
        # W = 4 * 100 = 400.
        parts = delivery_core_rewards(order, 400.0)
        self.assertAlmostEqual(parts["delivery_value"], 450.0 / 1000.0)
        self.assertAlmostEqual(parts["ontime_sla"], 250.0 / 1000.0)
        # slack = (10 - 1) / 10 = 0.9 -> 60 * 0.9 = 54 pts.
        self.assertAlmostEqual(parts["early_bonus"], 54.0 / 1000.0)

        late = dict(order, delivered_tick=11)
        late_parts = delivery_core_rewards(late, 400.0)
        self.assertAlmostEqual(late_parts["delivery_value"], 225.0 / 1000.0)
        self.assertEqual(late_parts["ontime_sla"], 0.0)
        self.assertEqual(late_parts["early_bonus"], 0.0)

        standard = dict(order, priority="STANDARD", delivered_tick=1)
        std_parts = delivery_core_rewards(standard, 100.0)
        self.assertAlmostEqual(std_parts["delivery_value"], 450.0 / 1000.0)
        self.assertEqual(std_parts["early_bonus"], 0.0)

    def test_exact_alignment_delivery_episode(self) -> None:
        env = TrainingEnv(base_scenario())
        rewards, infos = run_episode(
            env,
            [
                [
                    {
                        "type": "LOAD",
                        "drone_id": "D01_S",
                        "hub_id": "H1",
                        "order_ids": ["O1"],
                    }
                ],
                [{"type": "DELIVER", "drone_id": "D01_S", "order_id": "O1"}],
            ],
        )
        total = sum(r.total for r in rewards)
        official = env.engine.get_score()["total_score"] / 1000.0
        self.assertAlmostEqual(total, official, places=9)
        self.assertAlmostEqual(
            sum(r.core for r in rewards), official, places=9
        )
        # Core components (excluding reconciliation) match expected pieces.
        delivery_tick = next(
            r for r in rewards if r.components["delivery_value"] > 0.0
        )
        self.assertAlmostEqual(
            delivery_tick.components["delivery_value"], 450.0 / 1000.0
        )
        self.assertAlmostEqual(
            delivery_tick.components["ontime_sla"], 250.0 / 1000.0
        )
        self.assertAlmostEqual(
            delivery_tick.components["early_bonus"], 54.0 / 1000.0
        )
        # Per-drone attribution includes delivery reward.
        self.assertIn("D01_S", delivery_tick.per_drone)
        self.assertGreater(delivery_tick.per_drone["D01_S"], 0.7)

    def test_exact_alignment_with_invalid_action_and_safety(self) -> None:
        env = TrainingEnv(base_scenario())
        rewards, infos = run_episode(
            env,
            [
                [
                    {
                        "type": "LOAD",
                        "drone_id": "D01_S",
                        "hub_id": "H1",
                        "order_ids": ["O1"],
                    },
                    {
                        "type": "LOAD",
                        "drone_id": "D01_S",
                        "hub_id": "H1",
                        "order_ids": ["O1"],
                    },
                ],
                [{"type": "DELIVER", "drone_id": "D01_S", "order_id": "O1"}],
            ],
        )
        total = sum(r.total for r in rewards)
        official_data = env.engine.get_score()
        self.assertEqual(official_data["stats"]["invalid_actions"], 1)
        self.assertAlmostEqual(
            total, official_data["total_score"] / 1000.0, places=9
        )
        invalid_step = rewards[0]
        self.assertAlmostEqual(
            invalid_step.components["safety_penalty"], -0.5 / 1000.0
        )
        final_step = rewards[-1]
        self.assertTrue(final_step.done)
        self.assertAlmostEqual(
            final_step.components["safety_base"], 125.0 / 1000.0
        )
        self.assertAlmostEqual(
            sum(r.core for r in rewards), official_data["total_score"] / 1000.0, places=9
        )

    def test_exact_alignment_no_delivery_crash(self) -> None:
        # Low-battery drone moves away and crashes; no deliveries -> official 0.
        scenario = base_scenario()
        scenario["default_fleet"] = [
            {"drone_class": "SCOUT", "home_hub": "H1", "battery": 0.1}
        ]
        # Engine reads battery from `drones` when default_fleet lacks battery;
        # use custom drones source for low battery.
        scenario["default_fleet"] = [{"drone_class": "SCOUT", "home_hub": "H1"}]
        scenario["drones"] = [
            {
                "drone_class": "SCOUT",
                "home_hub": "H1",
                "battery": 0.1,
                "x": 100.0,
                "y": 100.0,
            }
        ]
        scenario["orders"] = []
        env = TrainingEnv(scenario)
        rewards, infos = run_episode(
            env,
            [[{"type": "MOVE", "drone_id": "D01_S", "x": 900.0, "y": 900.0}]],
        )
        official = env.engine.get_score()
        self.assertEqual(official["total_score"], 0.0)
        self.assertEqual(official["stats"]["crashed_drones"], 1)
        self.assertTrue(any(i.crashes for i in infos))
        total = sum(r.total for r in rewards)
        self.assertAlmostEqual(total, 0.0, places=9)
        crash_step = next(
            r for r in rewards if r.components["safety_penalty"] < 0.0
        )
        self.assertAlmostEqual(
            crash_step.components["safety_penalty"], -25.0 / 1000.0
        )
        self.assertAlmostEqual(
            crash_step.per_drone["D01_S"], -25.0 / 1000.0
        )

    def test_late_delivery_exact(self) -> None:
        scenario = base_scenario()
        scenario["orders"][0]["deadline_tick"] = 0
        scenario["orders"][0]["expire_tick"] = 5
        env = TrainingEnv(scenario)
        rewards, infos = run_episode(
            env,
            [
                [
                    {
                        "type": "LOAD",
                        "drone_id": "D01_S",
                        "hub_id": "H1",
                        "order_ids": ["O1"],
                    }
                ],
                [{"type": "DELIVER", "drone_id": "D01_S", "order_id": "O1"}],
            ],
        )
        official = env.engine.get_score()
        self.assertAlmostEqual(
            sum(r.total for r in rewards),
            official["total_score"] / 1000.0,
            places=9,
        )
        delivery_step = next(
            r for r in rewards if r.components["delivery_value"] > 0.0
        )
        self.assertAlmostEqual(
            delivery_step.components["delivery_value"], 225.0 / 1000.0
        )
        self.assertEqual(delivery_step.components["ontime_sla"], 0.0)
        self.assertEqual(delivery_step.components["early_bonus"], 0.0)
        # Deadline-miss shaping happens at deadline tick 0 (unless delivery at 0).
        # Order loaded at tick 0, so not delivered by deadline 0 -> shaping if enabled.

    def test_shaping_disabled_and_enabled(self) -> None:
        scenario = base_scenario()
        scenario["orders"][0]["deadline_tick"] = 0
        scenario["orders"][0]["expire_tick"] = 5
        env = TrainingEnv(scenario)
        rewards_zero, _ = run_episode(
            env,
            [],
            config=RewardConfig(shaping_weight=0.0),
        )
        for r in rewards_zero:
            self.assertEqual(r.shaping, 0.0)
            for key in ("shaping_potential", "shaping_deadline", "shaping_battery"):
                self.assertEqual(r.components[key], 0.0)

        env2 = TrainingEnv(scenario)
        rewards_on, infos = run_episode(
            env2,
            [[{"type": "MOVE", "drone_id": "D01_S", "x": 500.0, "y": 500.0}]],
            config=RewardConfig(shaping_weight=1.0),
        )
        self.assertTrue(any(r.shaping != 0.0 for r in rewards_on))
        self.assertLess(rewards_on[0].components["shaping_deadline"], 0.0)
        self.assertLess(rewards_on[0].components["shaping_battery"], 0.0)
        # Core total still matches official score even with shaping.
        self.assertAlmostEqual(
            sum(r.core for r in rewards_on),
            env2.engine.get_score()["total_score"] / 1000.0,
            places=9,
        )
        self.assertAlmostEqual(shaping_schedule(0.0, 0.1, 0.0), 0.1)
        self.assertAlmostEqual(shaping_schedule(0.5, 0.1, 0.0), 0.05)
        self.assertAlmostEqual(shaping_schedule(1.0, 0.1, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
