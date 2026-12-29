from __future__ import annotations

import copy
import unittest

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_fleet_draft
from rl.env import TrainingEnv
from rl.scenario_gen import (
    TRAIN_SEED_BASE,
    VALIDATION_SEEDS,
    generate_curriculum_scenario,
    generate_scenario,
    generate_train_batch,
    generate_validation_scenarios,
    train_seed,
    validation_seed,
)

REQUIRED_KEYS = {
    "id",
    "name",
    "biome",
    "description",
    "seed",
    "max_ticks",
    "fleet_budget",
    "max_fleet_size",
    "default_fleet",
    "hubs",
    "storms",
    "wind_schedule",
    "no_fly_zones",
    "hub_blackouts",
    "recon_zones",
    "orders",
    "hidden_orders",
}


class TestScenarioGen(unittest.TestCase):
    def test_schema_and_validity(self) -> None:
        scenario = generate_scenario(12345)
        self.assertTrue(REQUIRED_KEYS.issubset(scenario.keys()))
        self.assertEqual(scenario["max_ticks"], 240)
        self.assertEqual(len(scenario["hubs"]), len({h["id"] for h in scenario["hubs"]}))
        self.assertGreaterEqual(len(scenario["hubs"]), 3)
        self.assertLessEqual(len(scenario["hubs"]), 4)

        # Orders count 145..205 including hidden.
        all_orders = scenario["orders"] + scenario["hidden_orders"]
        self.assertGreaterEqual(len(all_orders), 145)
        self.assertLessEqual(len(all_orders), 205)
        ids = [o["id"] for o in all_orders]
        self.assertEqual(len(ids), len(set(ids)))

        hub_ids = {h["id"] for h in scenario["hubs"]}
        recon_ids = {rz["id"] for rz in scenario["recon_zones"]}
        for order in scenario["orders"]:
            self.assertIn(order["hub_id"], hub_ids)
            self.assertGreater(order["deadline_tick"], order["spawn_tick"])
            self.assertGreater(order["expire_tick"], order["deadline_tick"])
            self.assertGreater(order["weight"], 0.0)
            if order["perishable"]:
                self.assertGreater(order["decay_rate"], 0.0)
            else:
                self.assertEqual(order["decay_rate"], 0.0)
        for order in scenario["hidden_orders"]:
            self.assertIn(order["hub_id"], hub_ids)
            self.assertIn(order["recon_zone_id"], recon_ids)
            self.assertGreater(order["rel_expire"], order["rel_deadline"])

        draft = scenario["default_fleet"]
        norm, errors = validate_fleet_draft(
            draft,
            fleet_budget=scenario["fleet_budget"],
            max_fleet_size=scenario["max_fleet_size"],
            known_hub_ids=hub_ids,
        )
        self.assertEqual(errors, [])
        self.assertGreaterEqual(len(norm), 1)

        # Engine accepts the scenario.
        engine = SimulationEngine(copy.deepcopy(scenario), record_replay=False)
        for _ in range(3):
            engine.step([])

    def test_determinism_and_variety(self) -> None:
        a = generate_scenario(999)
        b = generate_scenario(999)
        self.assertEqual(a, b)
        c = generate_scenario(1000)
        self.assertNotEqual(a, c)

        budgets = set()
        hub_counts = set()
        recon_seen = False
        surge_seen = False
        blackout_seen = False
        nfz_seen = False
        counts = []
        max_weight = 0.0
        for seed in range(50):
            sc = generate_scenario(seed)
            budgets.add(sc["fleet_budget"])
            hub_counts.add(len(sc["hubs"]))
            recon_seen = recon_seen or bool(sc["recon_zones"])
            surge_seen = surge_seen or any(s["surges"] for s in sc["storms"])
            blackout_seen = blackout_seen or bool(sc["hub_blackouts"])
            nfz_seen = nfz_seen or bool(sc["no_fly_zones"])
            counts.append(len(sc["orders"]) + len(sc["hidden_orders"]))
            max_weight = max(
                max_weight,
                max(o["weight"] for o in sc["orders"] + sc["hidden_orders"]),
            )
        self.assertLess(min(budgets), 1000)
        self.assertGreater(max(budgets), 1050)
        self.assertEqual(hub_counts, {3, 4})
        self.assertTrue(recon_seen)
        self.assertTrue(surge_seen)
        self.assertTrue(blackout_seen)
        self.assertTrue(nfz_seen)
        self.assertGreaterEqual(min(counts), 145)
        self.assertLessEqual(max(counts), 205)
        self.assertGreater(max(counts), 190)
        self.assertGreater(max_weight, 7.5)

    def test_fixed_seeds_and_batches(self) -> None:
        self.assertEqual(len(VALIDATION_SEEDS), 16)
        self.assertEqual(validation_seed(0), VALIDATION_SEEDS[0])
        self.assertEqual(train_seed(5), TRAIN_SEED_BASE + 5)
        with self.assertRaises(ValueError):
            validation_seed(16)

        val1 = generate_validation_scenarios()
        val2 = generate_validation_scenarios()
        self.assertEqual(val1, val2)
        self.assertEqual(len(val1), 16)
        self.assertEqual(val1[0]["seed"], VALIDATION_SEEDS[0])

        batch1 = generate_train_batch(4, start_index=10)
        batch2 = generate_train_batch(4, start_index=10)
        self.assertEqual(batch1, batch2)
        self.assertEqual(
            [s["seed"] for s in batch1],
            [TRAIN_SEED_BASE + 10 + i for i in range(4)],
        )

    def test_generated_scenarios_run_in_training_env(self) -> None:
        for seed in (0, 1, 2):
            scenario = generate_scenario(seed)
            env = TrainingEnv(scenario)
            env.reset(seed=seed)
            for _ in range(3):
                _, info = env.step([])
            self.assertGreaterEqual(info.score["stats"]["total_orders"], 145)

    def test_curriculum_scenario_bounds_and_determinism(self) -> None:
        seed = 42
        easy_a = generate_curriculum_scenario(seed, 0)
        easy_b = generate_curriculum_scenario(seed, 0)
        self.assertEqual(easy_a, easy_b)
        self.assertEqual(easy_a, generate_curriculum_scenario(seed, -1))
        self.assertTrue(REQUIRED_KEYS.issubset(easy_a.keys()))
        self.assertEqual(easy_a["max_ticks"], 32)
        self.assertEqual(easy_a["max_fleet_size"], 2)
        self.assertIn(easy_a["fleet_budget"], (190, 210, 230))
        self.assertEqual(len(easy_a["hubs"]), 1)
        self.assertEqual(easy_a["hubs"][0]["id"], "H1")
        self.assertTrue(4 <= len(easy_a["orders"]) <= 7)
        self.assertEqual(easy_a["hidden_orders"], [])
        self.assertFalse(any(order["perishable"] for order in easy_a["orders"]))
        for key in (
            "storms",
            "no_fly_zones",
            "hub_blackouts",
            "recon_zones",
        ):
            self.assertEqual(easy_a[key], [], key)

        medium_a = generate_curriculum_scenario(seed, 1)
        medium_b = generate_curriculum_scenario(seed, 1)
        self.assertEqual(medium_a, medium_b)
        self.assertEqual(medium_a["max_ticks"], 96)
        self.assertEqual(medium_a["max_fleet_size"], 4)
        self.assertTrue(430 <= medium_a["fleet_budget"] <= 560)
        self.assertEqual(len(medium_a["hubs"]), 2)
        self.assertTrue(20 <= len(medium_a["orders"]) <= 28)
        self.assertEqual(medium_a["hidden_orders"], [])
        self.assertLessEqual(len(medium_a["storms"]), 1)
        for key in ("no_fly_zones", "hub_blackouts", "recon_zones"):
            self.assertEqual(medium_a[key], [], key)

        full = generate_curriculum_scenario(seed, 2)
        self.assertEqual(full, generate_scenario(seed))
        self.assertEqual(generate_curriculum_scenario(seed, 5), full)

        for scenario in (easy_a, medium_a):
            hub_ids = {h["id"] for h in scenario["hubs"]}
            _, errors = validate_fleet_draft(
                scenario["default_fleet"],
                fleet_budget=scenario["fleet_budget"],
                max_fleet_size=scenario["max_fleet_size"],
                known_hub_ids=hub_ids,
            )
            self.assertEqual(errors, [])
            engine = SimulationEngine(copy.deepcopy(scenario), record_replay=False)
            for _ in range(3):
                engine.step([])
            self.assertTrue(
                all(
                    order["deadline_tick"] > order["spawn_tick"]
                    and order["expire_tick"] > order["deadline_tick"]
                    for order in scenario["orders"]
                )
            )


if __name__ == "__main__":
    unittest.main()
