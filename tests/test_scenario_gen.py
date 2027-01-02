from __future__ import annotations

import copy
import unittest

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_fleet_draft
from rl.env import TrainingEnv
from rl.scenario_gen import (
    TRAIN_SEED_BASE,
    V2_STRESS_SEEDS,
    VALIDATION_SEEDS,
    draft_mix_mode,
    generate_curriculum_scenario,
    generate_scenario,
    generate_train_batch,
    generate_v2_curriculum_scenario,
    generate_v2_scenario,
    generate_v2_stress_scenarios,
    generate_validation_scenarios,
    sample_training_draft,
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


    def test_v2_profile_targeted_domain_randomization(self) -> None:
        import math

        self.assertEqual(len(V2_STRESS_SEEDS), 8)
        suite_a = generate_v2_stress_scenarios()
        suite_b = generate_v2_stress_scenarios()
        self.assertEqual(suite_a, suite_b)
        self.assertEqual(
            [s["seed"] for s in suite_a], list(V2_STRESS_SEEDS)
        )
        a = generate_v2_scenario(4242)
        b = generate_v2_scenario(4242)
        self.assertEqual(a, b)
        self.assertTrue(REQUIRED_KEYS.issubset(a.keys()))

        seeds = list(V2_STRESS_SEEDS) + list(range(4))
        storm_hub_hits = 0
        early_nfz = 0
        recon_ready = 0
        heavy_ok = 0
        for seed in seeds:
            sc = generate_v2_scenario(seed)
            self.assertEqual(len(sc["storms"]), len(sc["storms"]))
            self.assertTrue(sc["storms"], seed)
            self.assertTrue(
                any(
                    sg["warn_tick"] <= 40
                    for storm in sc["storms"]
                    for sg in storm.get("surges", [])
                ),
                seed,
            )
            storms = sc["storms"]
            hubs = sc["hubs"]
            if any(
                math.hypot(h["x"] - s["x"], h["y"] - s["y"])
                <= float(s["radius"])
                for h in hubs
                for s in storms
            ):
                storm_hub_hits += 1
            self.assertTrue(sc["no_fly_zones"], seed)
            if sc["no_fly_zones"][0]["warn_tick"] <= 45:
                early_nfz += 1
            self.assertTrue(sc["recon_zones"], seed)
            self.assertTrue(sc["hidden_orders"], seed)
            if sc["hidden_orders"]:
                recon_ready += 1
            all_orders = sc["orders"] + sc["hidden_orders"]
            self.assertTrue(145 <= len(all_orders) <= 205, seed)
            ids = [o["id"] for o in all_orders]
            self.assertEqual(len(ids), len(set(ids)), seed)
            heavy = [
                o
                for o in all_orders
                if float(o["weight"]) > 7.5
            ]
            if len(heavy) / len(all_orders) >= 0.27:
                heavy_ok += 1
            hub_ids = {h["id"] for h in hubs}
            recon_ids = {rz["id"] for rz in sc["recon_zones"]}
            for order in sc["orders"]:
                self.assertIn(order["hub_id"], hub_ids)
                self.assertGreater(order["deadline_tick"], order["spawn_tick"])
                self.assertGreater(order["expire_tick"], order["deadline_tick"])
            for order in sc["hidden_orders"]:
                self.assertIn(order["hub_id"], hub_ids)
                self.assertIn(order["recon_zone_id"], recon_ids)
                self.assertGreater(order["rel_expire"], order["rel_deadline"])
            _, errors = validate_fleet_draft(
                sc["default_fleet"],
                fleet_budget=sc["fleet_budget"],
                max_fleet_size=sc["max_fleet_size"],
                known_hub_ids=hub_ids,
            )
            self.assertEqual(errors, [], seed)
            engine = SimulationEngine(copy.deepcopy(sc), record_replay=False)
            for _ in range(3):
                engine.step([])
        self.assertGreater(storm_hub_hits, 0)
        self.assertGreaterEqual(early_nfz, len(seeds) - 1)
        self.assertEqual(recon_ready, len(seeds))
        self.assertGreaterEqual(heavy_ok, len(seeds) - 1)

    def test_v2_curriculum_bounds_and_validity(self) -> None:
        easy = generate_v2_curriculum_scenario(42, 0)
        self.assertEqual(easy, generate_v2_curriculum_scenario(42, 0))
        self.assertEqual(easy["max_ticks"], 48)
        self.assertEqual(easy["max_fleet_size"], 3)
        self.assertIn("HEAVY", [d["drone_class"] for d in easy["default_fleet"]])
        self.assertTrue(8 <= len(easy["orders"]) <= 12)
        self.assertTrue(
            any(float(o["weight"]) > 7.5 for o in easy["orders"])
        )
        medium = generate_v2_curriculum_scenario(42, 1)
        self.assertEqual(medium, generate_v2_curriculum_scenario(42, 1))
        self.assertEqual(medium["max_ticks"], 120)
        self.assertEqual(len(medium["hubs"]), 2)
        self.assertEqual(len(medium["storms"]), 1)
        self.assertEqual(len(medium["no_fly_zones"]), 1)
        self.assertEqual(len(medium["recon_zones"]), 1)
        self.assertTrue(medium["hidden_orders"])
        self.assertTrue(24 <= len(medium["orders"]) <= 32)
        self.assertEqual(
            generate_v2_curriculum_scenario(42, 2),
            generate_v2_scenario(42),
        )
        for scenario in (easy, medium):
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

    def test_training_draft_sampler_mix_and_validity(self) -> None:
        self.assertEqual(
            [draft_mix_mode(seed) for seed in range(4)],
            ["v2_recruiter", "v2_recruiter", "mixed_heavy", "heavy_heavy"],
        )
        modes = [draft_mix_mode(seed) for seed in range(100)]
        self.assertEqual(modes.count("v2_recruiter"), 50)
        self.assertEqual(modes.count("mixed_heavy"), 25)
        self.assertEqual(modes.count("heavy_heavy"), 25)

        for seed in range(4):
            scenario = generate_v2_scenario(115000 + seed)
            draft = sample_training_draft(scenario)
            again = sample_training_draft(scenario)
            self.assertEqual(draft, again)
            self.assertIsNotNone(draft)
            assert draft is not None
            hub_ids = {h["id"] for h in scenario["hubs"]}
            _, errors = validate_fleet_draft(
                draft,
                fleet_budget=scenario["fleet_budget"],
                max_fleet_size=scenario["max_fleet_size"],
                known_hub_ids=hub_ids,
            )
            self.assertEqual(errors, [])
            classes = [d["drone_class"] for d in draft]
            mode = draft_mix_mode(scenario["seed"])
            if mode == "v2_recruiter":
                from skyfleet.engine import SimulationEngine
                from rl.recruiter import recruit_fleet

                runtime_config = SimulationEngine(
                    scenario, record_replay=False
                ).get_init_config()
                self.assertEqual(draft, recruit_fleet(runtime_config))
                self.assertIn("HEAVY", classes)
            elif mode == "mixed_heavy":
                self.assertIn("HEAVY", classes)
                self.assertLessEqual(classes.count("HEAVY"), 2)
                self.assertTrue(
                    any(c != "HEAVY" for c in classes)
                )
            else:
                self.assertGreaterEqual(classes.count("HEAVY"), 2)
                self.assertGreaterEqual(
                    classes.count("HEAVY") * 2, len(classes)
                )
        # Explicit v1_no_heavy control remains available and no-HEAVY.
        control = sample_training_draft(
            generate_v2_scenario(115000), mode="v1_no_heavy"
        )
        self.assertIsNotNone(control)
        assert control is not None
        self.assertNotIn("HEAVY", [d["drone_class"] for d in control])
        # Tiny budgets fall back gracefully to a valid draft.
        tiny = {
            "seed": 3,
            "hubs": [{"id": "H1", "x": 100.0, "y": 100.0, "charge_pads": 1}],
            "fleet_budget": 80,
            "max_fleet_size": 2,
            "default_fleet": [{"drone_class": "SCOUT", "home_hub": "H1"}],
        }
        fallback = sample_training_draft(tiny)
        self.assertEqual(
            [d["drone_class"] for d in fallback], ["SCOUT"]
        )


if __name__ == "__main__":
    unittest.main()
