from __future__ import annotations

import copy
import unittest

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_tick_actions
from rl.candidates import CandidateGenerator
from rl.env import TrainingEnv, load_scenario
from rl.forward_model import WorldPredictor
from rl.motion_planner import MotionConfig, MotionPlanner

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def base_scenario(**overrides) -> dict:
    scenario = {
        "id": "motion_tiny",
        "name": "Motion Tiny",
        "biome": "valley",
        "seed": 10,
        "max_ticks": 240,
        "fleet_budget": 1000,
        "max_fleet_size": 4,
        "default_fleet": [{"drone_class": "RUNNER", "home_hub": "H1"}],
        "hubs": [
            {"id": "H1", "name": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2},
            {"id": "H2", "name": "H2", "x": 900.0, "y": 500.0, "charge_pads": 2},
        ],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": [],
        "hidden_orders": [],
    }
    scenario.update(overrides)
    return scenario


def make_state_pred(scenario: dict):
    env = TrainingEnv(scenario)
    state = env.reset()
    pred = WorldPredictor(env.init_config, state)
    return env, state, pred


class TestMotionPlanner(unittest.TestCase):
    def test_route_avoids_active_nfz(self) -> None:
        scenario = base_scenario()
        scenario["no_fly_zones"] = [
            {
                "id": "NFZ-1",
                "x": 500.0,
                "y": 500.0,
                "radius": 100.0,
                "warn_tick": 0,
                "start_tick": 0,
                "end_tick": 200,
            }
        ]
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=80,
            stop_radius=25.0,
        )
        self.assertTrue(route["reached"], route)
        self.assertTrue(route["feasible"], route)
        self.assertEqual(route["nfz_hits"], 0)
        self.assertFalse(route["crashed"])
        self.assertEqual(len(route["path"]), route["ticks"])
        self.assertGreater(route["ticks"], 5)

    def test_plan_move_avoids_storm_on_first_step(self) -> None:
        scenario = base_scenario()
        scenario["storms"] = [
            {
                "id": "S1",
                "x": 500.0,
                "y": 500.0,
                "vx": 0.0,
                "vy": 0.0,
                "radius": 100.0,
                "surges": [],
            }
        ]
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        action = planner.plan_move(
            drone, 900.0, 500.0, state=state, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        self.assertEqual(action["type"], "MOVE")
        result = pred.predict_move(drone, action["x"], action["y"], 0)
        self.assertFalse(result["crashed"])
        self.assertFalse(result["nfz_hit"])
        # Direct path hits storm center; planner should steer clear.
        self.assertFalse(result["storm_hit"])

    def test_battery_feasibility_no_crash(self) -> None:
        scenario = base_scenario()
        env, state, pred = make_state_pred(scenario)
        drone = copy.deepcopy(state["drones"][0])
        drone["x"] = 100.0
        drone["y"] = 500.0
        drone["battery"] = 5.0
        planner = MotionPlanner()
        # Far target unreachable with low battery -> infeasible, no crash.
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=40,
            stop_radius=10.0,
        )
        self.assertFalse(route["feasible"])
        self.assertFalse(route["crashed"])
        self.assertEqual(route["nfz_hits"], 0)
        # With an impossible battery state, planner returns no unsafe move.
        drone_low = copy.deepcopy(drone)
        drone_low["battery"] = 0.05
        action = planner.plan_move(
            drone_low, 900.0, 500.0, state=state, predictor=pred, tick=0
        )
        self.assertIsNone(action)

    def test_route_to_nearby_hub_is_feasible(self) -> None:
        scenario = base_scenario()
        env, state, pred = make_state_pred(scenario)
        drone = copy.deepcopy(state["drones"][0])
        drone["x"] = 160.0
        drone["y"] = 500.0
        drone["battery"] = 12.0
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            100.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=10,
            stop_radius=25.0,
        )
        self.assertTrue(route["reached"], route)
        self.assertTrue(route["feasible"], route)
        self.assertFalse(route["crashed"])
        # No intermediate step may be an unsafe crash move.
        for step in route["path"]:
            self.assertGreaterEqual(step["battery"], 0.0)

    def test_route_to_hub_inside_storm_reaches(self) -> None:
        scenario = base_scenario()
        scenario["hubs"] = [
            {"id": "H1", "name": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2},
            {"id": "H2", "name": "H2", "x": 500.0, "y": 500.0, "charge_pads": 2},
        ]
        scenario["storms"] = [
            {
                "id": "S1",
                "x": 500.0,
                "y": 500.0,
                "vx": 0.0,
                "vy": 0.0,
                "radius": 100.0,
                "surges": [],
            }
        ]
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            500.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=80,
            stop_radius=25.0,
        )
        self.assertTrue(route["reached"], route)
        self.assertTrue(route["feasible"], route)
        self.assertFalse(route["crashed"])

    def test_route_avoids_warning_nfz_before_activation(self) -> None:
        scenario = base_scenario()
        scenario["no_fly_zones"] = [
            {
                "id": "NFZ-1",
                "x": 500.0,
                "y": 500.0,
                "radius": 100.0,
                "warn_tick": 0,
                "start_tick": 10,
                "end_tick": 200,
            }
        ]
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=80,
            stop_radius=25.0,
        )
        self.assertTrue(route["reached"], route)
        self.assertEqual(route["nfz_hits"], 0)
        for step in route["path"]:
            dist_center = ((step["x"] - 500.0) ** 2 + (step["y"] - 500.0) ** 2) ** 0.5
            self.assertGreater(dist_center, 100.0)

    def test_choose_charge_hub_skips_blackout(self) -> None:
        scenario = base_scenario()
        scenario["hub_blackouts"] = [
            {
                "id": "BO-1",
                "hub_id": "H1",
                "warn_tick": 0,
                "start_tick": 0,
                "end_tick": 100,
            }
        ]
        env, state, pred = make_state_pred(scenario)
        drone = copy.deepcopy(state["drones"][0])
        drone["battery"] = 20.0
        planner = MotionPlanner()
        choice = planner.choose_charge_hub(drone, state, pred)
        self.assertIsNotNone(choice)
        self.assertEqual(choice["hub_id"], "H2")
        self.assertNotEqual(choice["power_status_at_arrival"], "OUTAGE")

    def test_expand_candidates_produces_valid_actions(self) -> None:
        scenario = load_scenario(ROOT / "scenarios" / "pub_01_valley_ops.json")
        env, state, pred = make_state_pred(scenario)
        gen = CandidateGenerator()
        planner = MotionPlanner()
        known_drone_ids = {d["id"] for d in state["drones"]}
        known_hub_ids = {h["id"] for h in state["hubs"]}
        visible_order_ids = env.visible_order_ids()
        for drone in state["drones"][:3]:
            candidates = gen.generate(state, drone, pred)
            for cand in candidates:
                action = planner.expand_candidate(cand, state, pred)
                valid, errors = validate_tick_actions(
                    [action],
                    known_drone_ids=known_drone_ids,
                    known_hub_ids=known_hub_ids,
                    visible_order_ids=visible_order_ids,
                )
                self.assertEqual(errors, [], f"{cand.kind}: {errors}")
                self.assertEqual(len(valid), 1)
                self.assertNotIn("_prediction", action)
                if action["type"] == "MOVE":
                    pred_res = pred.predict_move(
                        drone, action["x"], action["y"], state["tick"]
                    )
                    self.assertFalse(pred_res["crashed"])
                    self.assertFalse(pred_res["nfz_hit"])

    def test_wind_compensation_moves_toward_target(self) -> None:
        scenario = base_scenario()
        scenario["wind_schedule"] = [{"tick": 0, "vx": 20.0, "vy": 0.0}]
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        action = planner.plan_move(
            drone, 900.0, 500.0, state=state, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        result = pred.predict_move(drone, action["x"], action["y"], 0)
        self.assertFalse(result["crashed"])
        self.assertFalse(result["nfz_hit"])
        # Perpendicular displacement should be cancelled by wind compensation.
        self.assertAlmostEqual(result["y"], drone["y"], delta=1.0)
        self.assertGreater(result["x"], drone["x"] + 10.0)


if __name__ == "__main__":
    unittest.main()
