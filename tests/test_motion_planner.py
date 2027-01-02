from __future__ import annotations

import copy
import unittest

from skyfleet.engine import SimulationEngine
from skyfleet.validator import validate_tick_actions
from rl.candidates import CandidateGenerator
from rl.env import TrainingEnv, load_scenario
from rl.forward_model import WorldPredictor
from rl.motion_planner import MotionConfig, MotionPlanner
from rl.types import Candidate, TaskAssignment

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

    # ------------------------------------------------------------------ WP-20 v2
    def test_storm_over_hub_mission_leave_pickup_cross_alternate_pad(self) -> None:
        scenario = base_scenario(
            max_ticks=140,
            storms=[
                {
                    "id": "S1",
                    "x": 100.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 100.0,
                    "surges": [
                        {
                            "warn_tick": 0,
                            "start_tick": 20,
                            "end_tick": 80,
                            "surge_radius": 140.0,
                        }
                    ],
                }
            ],
        )
        env, state, pred = make_state_pred(scenario)
        drone = copy.deepcopy(state["drones"][0])
        drone["battery"] = 115.0
        planner = MotionPlanner()
        action = planner.plan_move(
            drone, 900.0, 500.0, state=state, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        self.assertEqual(action["type"], "MOVE")
        first = pred.predict_move(drone, action["x"], action["y"], tick=0)
        self.assertFalse(first["crashed"])
        self.assertFalse(first["nfz_hit"])
        self.assertGreater(
            ((first["x"] - drone["x"]) ** 2 + (first["y"] - drone["y"]) ** 2) ** 0.5,
            0.0,
        )
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=120,
            stop_radius=25.0,
        )
        self.assertTrue(route["feasible"], route)
        self.assertTrue(route["reached"], route)
        self.assertFalse(route["crashed"])
        self.assertEqual(route["nfz_hits"], 0)
        self.assertGreater(route["storm_ticks"], 0)
        mission = pred.simulate_route(
            drone,
            [(300.0, 500.0), (700.0, 500.0), (900.0, 500.0)],
            max_ticks=120,
            stop_radius=15.0,
            waypoint_tolerance=8.0,
            require_reserve=True,
            reserve_margin=1.0,
        )
        self.assertTrue(mission["feasible"], mission)
        self.assertTrue(mission["reached"], mission)
        self.assertFalse(mission["crashed"])
        self.assertEqual(mission["nfz_hits"], 0)
        self.assertGreater(mission["storm_ticks"], 0)

    def test_enroute_storm_continue_or_divert_depending_reserve(self) -> None:
        scenario = base_scenario(
            max_ticks=140,
            storms=[
                {
                    "id": "S1",
                    "x": 650.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 120.0,
                    "surges": [],
                }
            ],
        )
        env, state, pred = make_state_pred(scenario)
        base = state["drones"][0]
        planner = MotionPlanner()
        high = copy.deepcopy(base)
        high.update(x=350.0, y=500.0, battery=115.0, status="MOVING")
        route_high = planner.evaluate_route(
            high,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=100,
            stop_radius=10.0,
        )
        self.assertTrue(route_high["feasible"], route_high)
        self.assertTrue(route_high["reached"], route_high)
        self.assertFalse(route_high["crashed"])
        low = copy.deepcopy(base)
        low.update(x=350.0, y=500.0, battery=32.0, status="MOVING")
        state_low = copy.deepcopy(state)
        state_low["drones"] = [low]
        pred.update(state_low)
        route_low = planner.evaluate_route(
            low,
            900.0,
            500.0,
            state=state_low,
            predictor=pred,
            max_ticks=100,
            stop_radius=10.0,
        )
        self.assertFalse(route_low["feasible"], route_low)
        self.assertFalse(route_low["crashed"])
        action = planner.plan_move(
            low, 900.0, 500.0, state=state_low, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        self.assertEqual(action["type"], "MOVE")
        self.assertEqual(action.get("debug_label"), "divert_safe_pad")
        predicted = pred.predict_move(low, action["x"], action["y"], tick=0)
        self.assertFalse(predicted["crashed"])
        self.assertFalse(predicted["nfz_hit"])
        before_dist = ((low["x"] - 100.0) ** 2 + (low["y"] - 500.0) ** 2) ** 0.5
        after_dist = (
            (predicted["x"] - 100.0) ** 2 + (predicted["y"] - 500.0) ** 2
        ) ** 0.5
        self.assertLess(after_dist, before_dist)

    def test_expanding_surge_route_avoids_growing_storm(self) -> None:
        scenario = base_scenario(
            max_ticks=140,
            storms=[
                {
                    "id": "S1",
                    "x": 500.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 50.0,
                    "surges": [
                        {
                            "warn_tick": 0,
                            "start_tick": 5,
                            "end_tick": 60,
                            "surge_radius": 200.0,
                        }
                    ],
                }
            ],
        )
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=120,
            stop_radius=25.0,
        )
        self.assertTrue(route["feasible"], route)
        self.assertTrue(route["reached"], route)
        self.assertEqual(route["nfz_hits"], 0)
        self.assertFalse(route["crashed"])
        direct = pred.simulate_route(
            drone,
            [(900.0, 500.0)],
            max_ticks=120,
            stop_radius=25.0,
            require_reserve=False,
        )
        self.assertGreater(direct["storm_ticks"], 0)
        self.assertLessEqual(route["storm_ticks"], direct["storm_ticks"])

    def test_nfz_midroute_forward_correction_no_backtracking(self) -> None:
        scenario = base_scenario(
            max_ticks=160,
            no_fly_zones=[
                {
                    "id": "NFZ-1",
                    "x": 500.0,
                    "y": 500.0,
                    "radius": 100.0,
                    "warn_tick": 5,
                    "start_tick": 20,
                    "end_tick": 200,
                }
            ],
        )
        engine = SimulationEngine(copy.deepcopy(scenario), record_replay=False)
        state = engine.get_observation()
        pred = WorldPredictor(engine.get_init_config(), state)
        planner = MotionPlanner()
        did = state["drones"][0]["id"]
        warning_seen = False
        detour_seen = False
        tangent_side = 0.0
        reached = False
        prev_x: float | None = None
        max_x_drop = 0.0
        for _ in range(160):
            drone = next(d for d in state["drones"] if d["id"] == did)
            if ((drone["x"] - 900.0) ** 2 + (drone["y"] - 500.0) ** 2) ** 0.5 <= 25.0:
                reached = True
                break
            action = planner.plan_move(
                drone,
                900.0,
                500.0,
                state=state,
                predictor=pred,
                tick=state["tick"],
            )
            self.assertIsNotNone(action)
            if state.get("no_fly_zones"):
                warning_seen = True
                meta = planner.route_metadata(
                    drone, 900.0, 500.0, state, pred, allow_plan=False
                )
                if meta["nfz_detour_active"] > 0.5:
                    detour_seen = True
                    tangent_side = meta["nfz_tangent_side"]
            engine.step(
                [
                    {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": action["x"],
                        "y": action["y"],
                    }
                ]
            )
            state = engine.get_observation()
            pred.update(state)
            new_drone = next(d for d in state["drones"] if d["id"] == did)
            if warning_seen and prev_x is not None:
                max_x_drop = max(max_x_drop, prev_x - new_drone["x"])
            if warning_seen:
                prev_x = new_drone["x"]
        self.assertTrue(reached)
        self.assertTrue(warning_seen)
        self.assertTrue(detour_seen)
        self.assertIn(tangent_side, (-1.0, 1.0))
        self.assertLessEqual(max_x_drop, 5.0)
        score = engine.get_score()
        self.assertEqual(score["stats"]["nfz_violations"], 0)
        self.assertEqual(score["stats"]["crashed_drones"], 0)
        self.assertEqual(score["stats"]["invalid_actions"], 0)

    def test_storm_nfz_combination_avoids_nfz_and_no_crash(self) -> None:
        scenario = base_scenario(
            max_ticks=140,
            storms=[
                {
                    "id": "S1",
                    "x": 300.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 70.0,
                    "surges": [],
                }
            ],
            no_fly_zones=[
                {
                    "id": "NFZ-1",
                    "x": 600.0,
                    "y": 500.0,
                    "radius": 80.0,
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 200,
                }
            ],
        )
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=140,
            stop_radius=25.0,
        )
        self.assertTrue(route["feasible"], route)
        self.assertTrue(route["reached"], route)
        self.assertFalse(route["crashed"])
        self.assertEqual(route["nfz_hits"], 0)
        for step in route["path"]:
            dist_center = (
                (step["x"] - 600.0) ** 2 + (step["y"] - 500.0) ** 2
            ) ** 0.5
            self.assertGreaterEqual(dist_center, 80.0 - 1e-6)

    def test_storm_crossing_allowed_when_feasible_and_better(self) -> None:
        scenario = base_scenario(
            max_ticks=140,
            storms=[
                {
                    "id": "S1",
                    "x": 100.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 100.0,
                    "surges": [
                        {
                            "warn_tick": 0,
                            "start_tick": 20,
                            "end_tick": 80,
                            "surge_radius": 140.0,
                        }
                    ],
                }
            ],
        )
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        route = planner.evaluate_route(
            drone,
            900.0,
            500.0,
            state=state,
            predictor=pred,
            max_ticks=120,
            stop_radius=25.0,
        )
        self.assertTrue(route["feasible"], route)
        self.assertTrue(route["reached"], route)
        self.assertFalse(route["crashed"])
        self.assertEqual(route["route_name"], "direct")
        self.assertGreater(route["storm_ticks"], 0)

    def test_expand_candidate_fallback_diverts_to_safe_pad(self) -> None:
        scenario = base_scenario()
        env, state, pred = make_state_pred(scenario)
        drone = copy.deepcopy(state["drones"][0])
        drone.update(x=350.0, y=500.0, battery=25.0, status="MOVING")
        state_low = copy.deepcopy(state)
        state_low["drones"] = [drone]
        pred.update(state_low)
        planner = MotionPlanner()
        action = planner.plan_move(
            drone, 900.0, 500.0, state=state_low, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        self.assertEqual(action["type"], "MOVE")
        self.assertEqual(action.get("debug_label"), "divert_safe_pad")
        predicted = pred.predict_move(drone, action["x"], action["y"], tick=0)
        self.assertFalse(predicted["crashed"])
        self.assertFalse(predicted["nfz_hit"])
        self.assertLess(
            ((predicted["x"] - 100.0) ** 2 + (predicted["y"] - 500.0) ** 2) ** 0.5,
            ((350.0 - 100.0) ** 2 + (500.0 - 500.0) ** 2) ** 0.5,
        )
        candidate = Candidate(
            candidate_id="fallback_candidate",
            drone_id=drone["id"],
            kind="reposition",
            action={
                "type": "MOVE",
                "drone_id": drone["id"],
                "x": 900.0,
                "y": 500.0,
                "debug_label": "to_target",
            },
            target_point=(900.0, 500.0),
            valid=True,
        )
        expanded = planner.expand_candidate(candidate, state_low, pred)
        self.assertEqual(expanded["type"], "MOVE")
        self.assertNotIn(expanded["type"], ("IDLE", "CHARGE"))
        self.assertEqual(expanded.get("debug_label"), "divert_safe_pad")

    def test_planner_route_metadata_hooks_populated(self) -> None:
        scenario = base_scenario(
            no_fly_zones=[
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
        )
        env, state, pred = make_state_pred(scenario)
        drone = state["drones"][0]
        planner = MotionPlanner()
        candidate = Candidate(
            candidate_id="reposition_meta",
            drone_id=drone["id"],
            kind="reposition",
            action={
                "type": "MOVE",
                "drone_id": drone["id"],
                "x": 900.0,
                "y": 500.0,
            },
            target_point=(900.0, 500.0),
            valid=True,
        )
        task = TaskAssignment(
            drone_id=drone["id"], kind="reposition", hub_id=None
        )
        planner.annotate_candidate_metadata(
            [candidate], drone, state, pred, task
        )
        for key in (
            "route_progress_frac",
            "nfz_detour_active",
            "nfz_tangent_side",
            "route_forward_progress_frac",
        ):
            self.assertIn(key, candidate.metadata)
        self.assertEqual(candidate.metadata["nfz_detour_active"], 1.0)
        self.assertIn(candidate.metadata["nfz_tangent_side"], (-1.0, 1.0))
        action = planner.plan_move(
            drone, 900.0, 500.0, state=state, predictor=pred, tick=0
        )
        self.assertIsNotNone(action)
        predicted = pred.predict_move(drone, action["x"], action["y"], tick=0)
        moved = dict(drone)
        moved["x"] = predicted["x"]
        moved["y"] = predicted["y"]
        moved["battery"] = predicted["battery"]
        planner.annotate_candidate_metadata(
            [candidate], moved, state, pred, task
        )
        self.assertGreater(candidate.metadata["route_progress_frac"], 0.0)
        self.assertGreater(
            candidate.metadata["route_forward_progress_frac"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
