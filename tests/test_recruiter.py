from __future__ import annotations

import time
import unittest
from collections import Counter

from skyfleet.validator import validate_fleet_draft
from rl.controller import SkyFleetController
from rl.env import TrainingEnv, list_public_scenario_paths, load_scenario
from rl.recruiter import (
    CLASS_ORDER,
    DEFAULT_RECRUITER_CONFIG,
    FleetRecruiter,
    RecruiterConfig,
    recruit_fleet,
)
from rl.scenario_gen import generate_scenario


def _config_with(
    *,
    budget: int = 1000,
    max_size: int = 14,
    pads: list[int] | None = None,
    hub_count: int = 3,
    cost_override: dict[str, int] | None = None,
) -> dict:
    pads = pads or [2] * hub_count
    specs = {
        "SCOUT": {"cost": 80},
        "RUNNER": {"cost": 110},
        "HEAVY": {"cost": 150},
    }
    if cost_override:
        for drone_class, cost in cost_override.items():
            specs[drone_class]["cost"] = int(cost)
    return {
        "fleet_budget": int(budget),
        "max_fleet_size": int(max_size),
        "drone_specs": specs,
        "hubs": [
            {
                "id": f"H{i + 1}",
                "name": f"Hub {i + 1}",
                "x": 200.0 + 200.0 * i,
                "y": 500.0,
                "charge_pads": int(pads[i]),
            }
            for i in range(hub_count)
        ],
    }


class TestRecruiter(unittest.TestCase):
    def test_public_and_synthetic_drafts_valid_and_deterministic(self) -> None:
        configs: list[tuple[str, dict]] = []
        for path in list_public_scenario_paths():
            env = TrainingEnv(load_scenario(path))
            env.reset()
            configs.append((path.stem, env.init_config))
        for seed in (0, 1, 2):
            env = TrainingEnv(generate_scenario(seed))
            env.reset()
            configs.append((f"gen_{seed}", env.init_config))
        configs.extend(
            [
                ("single_small", _config_with(budget=80, max_size=1, pads=[1], hub_count=1)),
                ("budget_edge", _config_with(budget=950, max_size=7, pads=[3, 1, 2])),
                ("custom_costs", _config_with(budget=700, max_size=8, pads=[1, 3, 3], cost_override={"SCOUT": 90, "RUNNER": 120, "HEAVY": 200})),
            ]
        )
        for name, config in configs:
            with self.subTest(config=name):
                draft_a = recruit_fleet(config)
                draft_b = recruit_fleet(config)
                self.assertIs(type(draft_a), list)
                self.assertEqual(draft_a, draft_b)
                known_hubs = {h["id"] for h in config["hubs"]}
                normalized, errors = validate_fleet_draft(
                    draft_a,
                    fleet_budget=int(config["fleet_budget"]),
                    max_fleet_size=int(config["max_fleet_size"]),
                    known_hub_ids=known_hubs,
                )
                self.assertEqual(errors, [])
                self.assertEqual(draft_a, normalized)
                self.assertGreaterEqual(len(draft_a), 1)
                self.assertLessEqual(len(draft_a), int(config["max_fleet_size"]))
                cost = sum(
                    int(config["drone_specs"][d["drone_class"]]["cost"])
                    for d in draft_a
                )
                self.assertLessEqual(cost, int(config["fleet_budget"]))
                self.assertTrue(
                    all(d["home_hub"] in known_hubs for d in draft_a)
                )
                self.assertTrue(
                    all(d["drone_class"] in CLASS_ORDER for d in draft_a)
                )

    def test_composition_surrogate_and_pad_weighted_hubs(self) -> None:
        config = _config_with(budget=650, max_size=6, pads=[3, 1, 1])
        recruiter = FleetRecruiter()
        counts = recruiter.select_composition(config)
        self.assertEqual(counts, (1, 5, 0))
        draft = recruiter.recruit(config)
        self.assertIsNotNone(draft)
        assert draft is not None
        class_counts = Counter(item["drone_class"] for item in draft)
        self.assertEqual(class_counts, {"SCOUT": 1, "RUNNER": 5})
        hub_counts = Counter(item["home_hub"] for item in draft)
        self.assertEqual(hub_counts, {"H1": 3, "H2": 2, "H3": 1})
        expected = [
            {"drone_class": "SCOUT", "home_hub": "H1"},
            {"drone_class": "RUNNER", "home_hub": "H2"},
            {"drone_class": "RUNNER", "home_hub": "H3"},
            {"drone_class": "RUNNER", "home_hub": "H1"},
            {"drone_class": "RUNNER", "home_hub": "H2"},
            {"drone_class": "RUNNER", "home_hub": "H1"},
        ]
        self.assertEqual(draft, expected)

    def test_no_heavy_default_prior_and_configurable_heavy_prior(self) -> None:
        self.assertEqual(DEFAULT_RECRUITER_CONFIG.heavy_utility, 0.0)
        config = _config_with(budget=1000, max_size=14, pads=[2, 2, 2])
        draft = recruit_fleet(config)
        self.assertIsNotNone(draft)
        assert draft is not None
        class_counts = Counter(item["drone_class"] for item in draft)
        self.assertEqual(class_counts.get("HEAVY", 0), 0)
        self.assertEqual(class_counts, {"SCOUT": 7, "RUNNER": 4})

        heavy_config = _config_with(budget=450, max_size=3, pads=[2, 2, 2])
        heavy_draft = recruit_fleet(
            heavy_config, RecruiterConfig(heavy_utility=2.0)
        )
        self.assertIsNotNone(heavy_draft)
        assert heavy_draft is not None
        heavy_counts = Counter(item["drone_class"] for item in heavy_draft)
        self.assertEqual(heavy_counts, {"HEAVY": 3})

    def test_fallback_and_invalid_config_handling(self) -> None:
        recruiter = FleetRecruiter()
        self.assertIsNone(recruit_fleet(None))
        self.assertIsNone(recruit_fleet({}))
        self.assertIsNone(
            recruit_fleet(_config_with(budget=500, max_size=0))
        )
        too_poor = _config_with(budget=79, max_size=2, pads=[1], hub_count=1)
        self.assertIsNone(recruit_fleet(too_poor))
        cheapest = recruiter.safe_fallback_draft(
            _config_with(budget=80, max_size=2, pads=[1], hub_count=1)
        )
        self.assertEqual(
            cheapest,
            [{"drone_class": "SCOUT", "home_hub": "H1"}],
        )
        custom_costs = _config_with(
            budget=120,
            max_size=1,
            pads=[1],
            hub_count=1,
            cost_override={"SCOUT": 130, "RUNNER": 140, "HEAVY": 150},
        )
        self.assertIsNone(recruit_fleet(custom_costs))

    def test_controller_select_fleet_is_stateless_and_uses_recruiter(self) -> None:
        env = TrainingEnv(load_scenario(list_public_scenario_paths()[0]))
        env.reset()
        config = env.init_config
        ctrl_a = SkyFleetController(config)
        ctrl_b = SkyFleetController(config)
        before = list(ctrl_a.__dict__.keys())
        draft_a = ctrl_a.select_fleet(config)
        draft_b = ctrl_b.select_fleet(config)
        self.assertEqual(draft_a, draft_b)
        self.assertEqual(draft_a, recruit_fleet(config))
        self.assertEqual(set(ctrl_a.__dict__.keys()), set(before))

        no_hubs = dict(config)
        no_hubs["hubs"] = []
        self.assertIsNone(ctrl_a.select_fleet(no_hubs))

    def test_init_plus_select_fleet_cpu_budget_public_and_synthetic(self) -> None:
        configs: list[dict] = []
        for path in list_public_scenario_paths():
            env = TrainingEnv(load_scenario(path))
            env.reset()
            configs.append(env.init_config)
        for seed in (0, 1, 2, 3):
            env = TrainingEnv(generate_scenario(seed))
            env.reset()
            configs.append(env.init_config)
        configs.append(_config_with(budget=1000, max_size=14))
        max_ms = 0.0
        for config in configs:
            started = time.process_time()
            controller = SkyFleetController(config)
            draft = controller.select_fleet(config)
            elapsed_ms = (time.process_time() - started) * 1000.0
            max_ms = max(max_ms, elapsed_ms)
            self.assertIs(type(draft), list)
            self.assertLess(
                elapsed_ms,
                5000.0,
                f"init + select_fleet exceeded budget: {elapsed_ms:.3f} ms",
            )
        # Keep a generous margin below the 5,000 ms cap.
        self.assertLess(max_ms, 2500.0)


if __name__ == "__main__":
    unittest.main()
