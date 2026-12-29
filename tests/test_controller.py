from __future__ import annotations

import unittest
from pathlib import Path

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_fleet_draft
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

ROOT = Path(__file__).resolve().parents[1]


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


if __name__ == "__main__":
    unittest.main()
