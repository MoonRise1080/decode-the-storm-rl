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
    NO_HEAVY_RECRUITER_CONFIG,
    FleetRecruiter,
    RecruiterConfig,
    recruit_fleet,
)
from rl.scenario_gen import (
    draft_mix_mode,
    generate_scenario,
    sample_training_draft,
)


def _config_with(
    *,
    budget: int = 1000,
    max_size: int = 14,
    pads: list[int] | None = None,
    hub_count: int = 3,
    cost_override: dict[str, int] | None = None,
    biome: str = "valley",
    recon_hidden: int = 0,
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
    config = {
        "fleet_budget": int(budget),
        "max_fleet_size": int(max_size),
        "max_ticks": 240,
        "map_size": 1000.0,
        "biome": biome,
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
    if recon_hidden:
        config["initial_recon_zones"] = [
            {
                "id": "R1",
                "x": 300.0,
                "y": 300.0,
                "radius": 80.0,
                "active_tick": 0,
                "expire_tick": 200,
                "hidden_order_count": int(recon_hidden),
            }
        ]
    return config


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
                (
                    "custom_costs",
                    _config_with(
                        budget=700,
                        max_size=8,
                        pads=[1, 3, 3],
                        cost_override={"SCOUT": 90, "RUNNER": 120, "HEAVY": 200},
                    ),
                ),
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

    def test_soft_heavy_guarantee_public_and_feasibility(self) -> None:
        # Default prior is no longer a HEAVY ban and public drafts include HEAVY.
        self.assertGreater(DEFAULT_RECRUITER_CONFIG.heavy_utility, 0.0)
        self.assertTrue(DEFAULT_RECRUITER_CONFIG.heavy_soft_guarantee)
        self.assertTrue(DEFAULT_RECRUITER_CONFIG.adaptive)
        for path in sorted(list_public_scenario_paths()):
            env = TrainingEnv(load_scenario(path))
            env.reset()
            draft = recruit_fleet(env.init_config)
            self.assertIsNotNone(draft)
            assert draft is not None
            classes = [d["drone_class"] for d in draft]
            self.assertIn("HEAVY", classes, path.stem)
            self.assertGreaterEqual(classes.count("HEAVY"), 1)

        # Heavy feasible with max_fleet_size=1 and budget >= HEAVY cost.
        single = recruit_fleet(_config_with(budget=150, max_size=1))
        self.assertEqual(single, [{"drone_class": "HEAVY", "home_hub": "H1"}])

        # Heavy not feasible (budget below HEAVY cost): no HEAVY, valid draft.
        cheap = _config_with(budget=149, max_size=2)
        cheap_draft = recruit_fleet(cheap)
        self.assertIsNotNone(cheap_draft)
        assert cheap_draft is not None
        self.assertNotIn("HEAVY", [d["drone_class"] for d in cheap_draft])
        _, errors = validate_fleet_draft(
            cheap_draft,
            fleet_budget=149,
            max_fleet_size=2,
            known_hub_ids={h["id"] for h in cheap["hubs"]},
        )
        self.assertEqual(errors, [])

        # Explicit heavy_utility=0 disables the class and the guarantee.
        disabled = recruit_fleet(
            _config_with(budget=1000, max_size=14),
            RecruiterConfig(heavy_utility=0.0),
        )
        self.assertIsNotNone(disabled)
        assert disabled is not None
        self.assertNotIn("HEAVY", [d["drone_class"] for d in disabled])

        # Configurable heavy prior can still select multiple HEAVY drones.
        heavy_draft = recruit_fleet(
            _config_with(budget=450, max_size=3, pads=[2, 2, 2]),
            RecruiterConfig(heavy_utility=2.0, adaptive=False),
        )
        self.assertIsNotNone(heavy_draft)
        assert heavy_draft is not None
        self.assertEqual(
            Counter(d["drone_class"] for d in heavy_draft), {"HEAVY": 3}
        )

        # NO_HEAVY config preserves the historical v1 control composition.
        no_heavy = recruit_fleet(
            _config_with(budget=1000, max_size=14),
            NO_HEAVY_RECRUITER_CONFIG,
        )
        self.assertIsNotNone(no_heavy)
        assert no_heavy is not None
        self.assertNotIn("HEAVY", [d["drone_class"] for d in no_heavy])

    def test_adaptive_surrogate_features_budget_and_layout(self) -> None:
        recruiter = FleetRecruiter()
        config = _config_with(
            budget=650, max_size=6, pads=[3, 1, 1], hub_count=3
        )
        features = recruiter.config_features(config)
        for key in (
            "heavy_order_fraction_prior",
            "batching_pressure",
            "budget_pressure",
            "slot_scarcity",
            "hub_spread",
            "pads_per_hub",
            "physical_index",
            "effective_utility",
        ):
            self.assertIn(key, features)
        counts = recruiter.select_composition(config)
        self.assertEqual(counts, (2, 3, 1))
        draft = recruiter.recruit(config)
        self.assertIsNotNone(draft)
        assert draft is not None
        self.assertEqual(
            Counter(item["drone_class"] for item in draft),
            {"SCOUT": 2, "RUNNER": 3, "HEAVY": 1},
        )
        hub_counts = Counter(item["home_hub"] for item in draft)
        self.assertEqual(hub_counts, {"H1": 3, "H2": 2, "H3": 1})
        expected = [
            {"drone_class": "SCOUT", "home_hub": "H1"},
            {"drone_class": "RUNNER", "home_hub": "H2"},
            {"drone_class": "HEAVY", "home_hub": "H3"},
            {"drone_class": "SCOUT", "home_hub": "H1"},
            {"drone_class": "RUNNER", "home_hub": "H2"},
            {"drone_class": "RUNNER", "home_hub": "H1"},
        ]
        self.assertEqual(draft, expected)

        # Budget-per-slot pressure adapts scout utility (tight budget lowers it).
        tight = recruiter.config_features(
            _config_with(budget=700, max_size=10, pads=[2, 2, 2])
        )
        ample = recruiter.config_features(
            _config_with(budget=1200, max_size=10, pads=[2, 2, 2])
        )
        self.assertGreater(tight["slot_scarcity"], ample["slot_scarcity"])
        self.assertLess(tight["budget_pressure"], ample["budget_pressure"])
        self.assertLess(
            tight["effective_utility"]["SCOUT"],
            ample["effective_utility"]["SCOUT"],
        )

        # Payload/recon and biome priors raise estimated heavy-order demand.
        base = recruiter.config_features(
            _config_with(budget=1000, max_size=14, biome="urban_night")
        )
        recon = recruiter.config_features(
            _config_with(
                budget=1000,
                max_size=14,
                biome="urban_night",
                recon_hidden=18,
            )
        )
        valley = recruiter.config_features(
            _config_with(budget=1000, max_size=14, biome="valley")
        )
        self.assertGreater(
            recon["heavy_order_fraction_prior"],
            base["heavy_order_fraction_prior"],
        )
        self.assertGreater(
            valley["heavy_order_fraction_prior"],
            base["heavy_order_fraction_prior"],
        )
        self.assertGreater(
            valley["effective_utility"]["HEAVY"],
            base["effective_utility"]["HEAVY"],
        )

        # Physical spec values affect effective utility (speed/payload/cost).
        heavy_base = recruiter.config_features(
            _config_with(budget=1000, max_size=14)
        )
        fast_spec = _config_with(budget=1000, max_size=14)
        from skyfleet.helpers import DRONE_SPECS

        for cls in CLASS_ORDER:
            fast_spec["drone_specs"].setdefault(cls, {}).update(
                {
                    "max_speed": DRONE_SPECS[cls]["max_speed"],
                    "max_payload": DRONE_SPECS[cls]["max_payload"],
                    "max_battery": DRONE_SPECS[cls]["max_battery"],
                    "base_drain": DRONE_SPECS[cls]["base_drain"],
                }
            )
        fast_spec["drone_specs"]["HEAVY"].update(
            {"max_speed": 40.0, "max_payload": 20.0}
        )
        heavy_fast = recruiter.config_features(fast_spec)
        self.assertGreater(
            heavy_fast["physical_index"]["HEAVY"],
            heavy_base["physical_index"]["HEAVY"],
        )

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

    def test_training_draft_mix_handoff_keeps_control_modes(self) -> None:
        # Training draft sampler modes are deterministic, valid, and the final
        # v2 recruiter distribution is 50% of the mix alongside mixed/heavy.
        for seed in (0, 1, 2, 3):
            scenario = generate_scenario(seed)
            mode = draft_mix_mode(seed)
            draft = sample_training_draft(scenario)
            again = sample_training_draft(scenario)
            self.assertIsNotNone(draft)
            assert draft is not None
            self.assertEqual(draft, again)
            normalized, errors = validate_fleet_draft(
                draft,
                fleet_budget=int(scenario["fleet_budget"]),
                max_fleet_size=int(scenario["max_fleet_size"]),
                known_hub_ids={h["id"] for h in scenario["hubs"]},
            )
            self.assertEqual(errors, [])
            self.assertEqual(draft, normalized)
            classes = [d["drone_class"] for d in draft]
            if mode == "v2_recruiter":
                self.assertIn("HEAVY", classes)
            elif mode == "mixed_heavy":
                self.assertIn("HEAVY", classes)
                self.assertLessEqual(classes.count("HEAVY"), 2)
                self.assertTrue(any(c != "HEAVY" for c in classes))
            else:
                self.assertIn("HEAVY", classes)

        # Explicit v1_no_heavy control mode remains no-HEAVY and valid.
        scenario = generate_scenario(0)
        control = sample_training_draft(scenario, mode="v1_no_heavy")
        self.assertIsNotNone(control)
        assert control is not None
        self.assertNotIn("HEAVY", [d["drone_class"] for d in control])

        # v2 default recruiter itself produces HEAVY on the same config.
        config = {
            "hubs": scenario["hubs"],
            "fleet_budget": scenario["fleet_budget"],
            "max_fleet_size": scenario["max_fleet_size"],
            "drone_specs": {
                "SCOUT": {"cost": 80},
                "RUNNER": {"cost": 110},
                "HEAVY": {"cost": 150},
            },
        }
        draft = recruit_fleet(config)
        self.assertIsNotNone(draft)
        assert draft is not None
        self.assertIn("HEAVY", [d["drone_class"] for d in draft])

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
