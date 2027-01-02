from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from skyfleet.engine import SimulationEngine
from rl.env import TrainingEnv
from rl.forward_model import (
    WorldPredictor,
    apply_battery_drain,
    charge_gain,
    deliver_drain,
    evaluate_safe_pads,
    freshness_at,
    hover_drain,
    move_drain,
    predict_deliver,
    predict_idle,
    predict_move,
)

ROOT = Path(__file__).resolve().parents[1]


def load_scenario(name: str) -> dict:
    with (ROOT / "scenarios" / f"{name}.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def route_scenario(**overrides) -> dict:
    scenario = {
        "id": "route_sim",
        "name": "Route Sim",
        "biome": "valley",
        "seed": 11,
        "max_ticks": 120,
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


class TestForwardModelHelpers(unittest.TestCase):
    def test_freshness(self) -> None:
        order = {"perishable": True, "decay_rate": 0.02, "first_loaded_tick": 10}
        self.assertEqual(freshness_at(order, 5), 1.0)
        self.assertAlmostEqual(freshness_at(order, 20), 0.8)
        self.assertAlmostEqual(freshness_at(order, 1000), 0.35)
        self.assertEqual(freshness_at({"perishable": False}, 50), 1.0)
        self.assertEqual(
            freshness_at({"perishable": True, "decay_rate": 0.02}, 50), 1.0
        )

    def test_drain_formulas(self) -> None:
        drone = {
            "drone_class": "RUNNER",
            "base_drain": 1.1,
            "payload_weight": 2.5,
        }
        expected = (1.1 + 0.035 * 10.0 + 0.12 * 2.5) * 2.4 + 6.0
        self.assertAlmostEqual(move_drain(drone, 10.0, True, True), expected)
        self.assertAlmostEqual(hover_drain(False, False), 0.6)
        self.assertAlmostEqual(hover_drain(True, False), 0.6 * 2.4)
        self.assertAlmostEqual(hover_drain(True, True), 0.6 * 2.4 + 6.0)
        self.assertEqual(deliver_drain(True, True, True), 0.0)
        self.assertAlmostEqual(deliver_drain(False, False, False), 0.3)
        self.assertAlmostEqual(deliver_drain(False, True, True), 0.3 * 2.4 + 6.0)
        self.assertEqual(charge_gain(50.0, 100.0, "ONLINE"), 59.0)
        self.assertEqual(charge_gain(95.0, 100.0, "WARNING"), 100.0)
        self.assertEqual(charge_gain(50.0, 100.0, "OUTAGE"), 50.0)

    def test_apply_battery_drain_strict_check(self) -> None:
        # Exactly enough battery survives.
        battery, crashed = apply_battery_drain(10.0, 10.0, at_hub_after=True)
        self.assertEqual(battery, 0.0)
        self.assertFalse(crashed)
        # Strict insufficient battery crashes even at a hub.
        battery, crashed = apply_battery_drain(9.999, 10.0, at_hub_after=True)
        self.assertEqual(battery, 0.0)
        self.assertTrue(crashed)
        # Hitting zero airborne crashes.
        battery, crashed = apply_battery_drain(10.0, 10.0, at_hub_after=False)
        self.assertTrue(crashed)

    def test_predict_move_and_hazards_synthetic(self) -> None:
        drone = {
            "drone_class": "SCOUT",
            "x": 100.0,
            "y": 100.0,
            "battery": 80.0,
            "max_speed": 42.0,
            "base_drain": 0.9,
            "payload_weight": 0.0,
        }
        storm = [{"x": 121.0, "y": 100.0, "radius": 10.0}]
        nfz = [{"id": "N1", "x": 121.0, "y": 100.0, "radius": 10.0, "status": "ACTIVE"}]
        res = predict_move(
            drone,
            1000.0,
            100.0,
            wind={"vx": 0.0, "vy": 0.0},
            storms=storm,
            active_nfzs=[],
            hubs=[],
        )
        self.assertTrue(res["storm_hit"])
        self.assertFalse(res["nfz_hit"])
        self.assertAlmostEqual(res["x"], 142.0)
        expected_drain = (0.9 + 0.035 * 42.0) * 2.4
        self.assertAlmostEqual(res["drain"], expected_drain)
        self.assertAlmostEqual(res["battery"], 80.0 - expected_drain)

        res_nfz = predict_move(
            drone,
            1000.0,
            100.0,
            wind={"vx": 0.0, "vy": 0.0},
            storms=[],
            active_nfzs=nfz,
            hubs=[],
        )
        self.assertTrue(res_nfz["nfz_hit"])
        self.assertAlmostEqual(
            res_nfz["drain"], 0.9 + 0.035 * 42.0 + 6.0
        )

    def test_predict_idle_and_deliver(self) -> None:
        hubs = [{"id": "H1", "x": 0.0, "y": 0.0}]
        docked = {
            "drone_class": "SCOUT",
            "x": 0.0,
            "y": 0.0,
            "battery": 50.0,
            "max_battery": 85.0,
            "max_speed": 42.0,
            "base_drain": 0.9,
        }
        idle_docked = predict_idle(docked, storms=[], active_nfzs=[], hubs=hubs)
        self.assertEqual(idle_docked["drain"], 0.0)
        self.assertEqual(idle_docked["status"], "DOCKED")

        airborne = dict(docked, x=500.0, y=500.0)
        idle_air = predict_idle(airborne, storms=[], active_nfzs=[], hubs=hubs)
        self.assertAlmostEqual(idle_air["drain"], 0.6)
        self.assertAlmostEqual(idle_air["battery"], 49.4)

        order = {"perishable": True, "decay_rate": 0.02, "first_loaded_tick": 10}
        at_hub = predict_deliver(
            docked, order, tick=20, storms=[], active_nfzs=[], hubs=hubs
        )
        self.assertTrue(at_hub["delivered"])
        self.assertEqual(at_hub["drain"], 0.0)
        self.assertAlmostEqual(at_hub["freshness"], 0.8)

        far = dict(docked, x=500.0, y=500.0)
        air = predict_deliver(
            far, order, tick=20, storms=[], active_nfzs=[], hubs=hubs
        )
        self.assertTrue(air["delivered"])
        self.assertAlmostEqual(air["drain"], 0.3)
        self.assertAlmostEqual(air["battery"], 49.7)

        # Too little battery to deliver airborne -> crashes, no delivery.
        low = dict(far, battery=0.1)
        crash = predict_deliver(
            low, order, tick=20, storms=[], active_nfzs=[], hubs=hubs
        )
        self.assertFalse(crash["delivered"])
        self.assertTrue(crash["crashed"])


class TestWorldPredictor(unittest.TestCase):
    def test_wind_forecast_and_persistence(self) -> None:
        config = {
            "hubs": [{"id": "H1", "x": 0.0, "y": 0.0, "charge_pads": 1}],
            "initial_wind_forecast": [
                {"tick": 0, "vx": 10.0, "vy": 2.0},
                {"tick": 10, "vx": -4.0, "vy": 3.0},
            ],
        }
        state = {
            "tick": 0,
            "wind": {"vx": 10.0, "vy": 2.0},
            "wind_forecast": [{"tick": 10, "vx": -4.0, "vy": 3.0}],
            "storms": [],
            "no_fly_zones": [],
            "hub_blackouts": [],
            "recon_zones": [],
            "hubs": [{"id": "H1", "x": 0.0, "y": 0.0, "charge_pads": 1}],
            "drones": [],
            "orders": [],
        }
        pred = WorldPredictor(config, state)
        self.assertEqual(pred.wind_at(5), {"vx": 10.0, "vy": 2.0})
        self.assertEqual(pred.wind_at(10), {"vx": -4.0, "vy": 3.0})
        self.assertEqual(pred.wind_at(50), {"vx": -4.0, "vy": 3.0})

    def test_storm_motion_and_surge_prediction_matches_engine(self) -> None:
        scenario = load_scenario("pub_02_gale_corridor")
        engine = SimulationEngine(scenario, record_replay=False)
        state0 = engine.get_observation()
        pred = WorldPredictor(engine.get_init_config(), state0)

        # Advance predictor online through tick 65 and engine to tick 65.
        for _ in range(65):
            engine.step([])
            state = engine.get_observation()
            pred.update(state)
        self.assertEqual(pred.tick, 65)

        # Predict storm states at surge start/ramp ticks before stepping engine.
        future = {t: pred.storms_at(t) for t in (70, 71, 75, 79)}
        for _ in range(15):
            engine.step([])
        # Advance engine to tick 79 and compare.
        # (The loop above stepped from 65 to 80; re-run cleanly for exact comparison.)
        engine2 = SimulationEngine(scenario, record_replay=False)
        for _ in range(65):
            engine2.step([])
        for t in range(66, 80):
            engine2.step([])
            if t in future:
                obs = {s["id"]: s for s in engine2.get_observation()["storms"]}
                prd = {s["id"]: s for s in future[t]}
                for sid in obs:
                    self.assertAlmostEqual(prd[sid]["x"], obs[sid]["x"], delta=0.05)
                    self.assertAlmostEqual(prd[sid]["y"], obs[sid]["y"], delta=0.05)
                    self.assertAlmostEqual(
                        prd[sid]["radius"], obs[sid]["radius"], delta=0.05
                    )
                self.assertEqual(obs["S1"]["surge_status"], "SURGE")
                self.assertEqual(prd["S1"]["surge_status"], "SURGE")

        # Storm positions also match over a short no-surge horizon from tick 0.
        engine3 = SimulationEngine(scenario, record_replay=False)
        state3 = engine3.get_observation()
        pred3 = WorldPredictor(engine3.get_init_config(), state3)
        predicted10 = {s["id"]: s for s in pred3.storms_at(10)}
        for _ in range(10):
            engine3.step([])
        obs10 = {s["id"]: s for s in engine3.get_observation()["storms"]}
        for sid in obs10:
            self.assertAlmostEqual(predicted10[sid]["x"], obs10[sid]["x"], delta=0.05)
            self.assertAlmostEqual(predicted10[sid]["y"], obs10[sid]["y"], delta=0.05)
            self.assertAlmostEqual(
                predicted10[sid]["radius"], obs10[sid]["radius"], delta=0.05
            )

    def test_nfz_and_blackout_windows(self) -> None:
        scenario = load_scenario("pub_03_cold_chain_surge")
        engine = SimulationEngine(scenario, record_replay=False)
        pred = WorldPredictor(engine.get_init_config(), engine.get_observation())
        for _ in range(80):
            engine.step([])
            pred.update(engine.get_observation())
        # NFZ-1: warn 50, start 65, end 130.
        self.assertEqual(pred.active_nfzs_at(64), [])
        self.assertEqual(len(pred.active_nfzs_at(65)), 1)
        self.assertEqual(len(pred.active_nfzs_at(130)), 1)
        self.assertEqual(pred.active_nfzs_at(131), [])
        # Blackout BO-1 on H1: warn 75, start 90, end 135.
        self.assertEqual(pred.hub_power_at("H1", 89)["power_status"], "WARNING")
        self.assertEqual(pred.hub_power_at("H1", 90)["power_status"], "OUTAGE")
        self.assertEqual(pred.hub_power_at("H1", 135)["power_status"], "OUTAGE")
        self.assertEqual(pred.hub_power_at("H1", 136)["power_status"], "ONLINE")

    def test_predict_move_and_idle_match_engine(self) -> None:
        scenario = load_scenario("pub_01_valley_ops")
        engine = SimulationEngine(scenario, record_replay=False)
        state = engine.get_observation()
        pred = WorldPredictor(engine.get_init_config(), state)
        drone = dict(state["drones"][0])
        did = drone["id"]
        res = pred.predict_move(drone, 600.0, 400.0)
        engine.step(
            [
                {
                    "type": "MOVE",
                    "drone_id": did,
                    "x": 600.0,
                    "y": 400.0,
                }
            ]
        )
        obs_state = engine.get_observation()
        obs = next(d for d in obs_state["drones"] if d["id"] == did)
        self.assertAlmostEqual(res["x"], obs["x"], delta=1e-2)
        self.assertAlmostEqual(res["y"], obs["y"], delta=1e-2)
        self.assertAlmostEqual(res["battery"], obs["battery"], delta=0.05)
        self.assertEqual(res["crashed"], obs["crashed"])

        pred.update(obs_state)
        idle_pred = pred.predict_idle(obs)
        engine.step([])
        obs2 = next(
            d
            for d in engine.get_observation()["drones"]
            if d["id"] == did
        )
        self.assertAlmostEqual(idle_pred["battery"], obs2["battery"], delta=0.05)
        self.assertEqual(idle_pred["crashed"], obs2["crashed"])

    def test_simulate_route_matches_engine_short_rollout(self) -> None:
        scenario = route_scenario(
            wind_schedule=[
                {"tick": 0, "vx": 8.0, "vy": -3.0},
                {"tick": 10, "vx": -5.0, "vy": 2.0},
            ],
            storms=[
                {
                    "id": "S1",
                    "x": 430.0,
                    "y": 470.0,
                    "vx": 1.2,
                    "vy": -0.4,
                    "radius": 40.0,
                    "surges": [
                        {
                            "warn_tick": 0,
                            "start_tick": 3,
                            "end_tick": 60,
                            "surge_radius": 75.0,
                        }
                    ],
                }
            ],
        )
        env = TrainingEnv(scenario)
        state = env.reset()
        pred = WorldPredictor(env.init_config, state)
        drone = state["drones"][0]
        rollout = pred.simulate_route(
            drone,
            [(300.0, 470.0), (380.0, 500.0)],
            max_ticks=10,
            stop_radius=2.0,
            require_reserve=False,
        )
        self.assertGreater(rollout["ticks"], 0)
        self.assertEqual(len(rollout["actions"]), len(rollout["path"]))
        engine = SimulationEngine(scenario, record_replay=False)
        did = drone["id"]
        for idx, action in enumerate(rollout["actions"]):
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
            obs = engine.get_observation()
            actual = next(d for d in obs["drones"] if d["id"] == did)
            step = rollout["path"][idx]
            self.assertEqual(step["tick"], idx + 1)
            self.assertAlmostEqual(step["x"], actual["x"], delta=1e-2)
            self.assertAlmostEqual(step["y"], actual["y"], delta=1e-2)
            self.assertAlmostEqual(
                step["battery"], actual["battery"], delta=0.05
            )
            self.assertEqual(step["crashed"], actual["crashed"])

    def test_route_reserve_safe_pad_and_per_tick_failure(self) -> None:
        scenario = route_scenario()
        env = TrainingEnv(scenario)
        state = env.reset()
        pred = WorldPredictor(env.init_config, state)
        base = state["drones"][0]

        # Mid-map with two reachable pads: alternate-pad reachability tracked.
        healthy = dict(base)
        healthy.update(x=500.0, y=500.0, battery=90.0, status="MOVING")
        pads = evaluate_safe_pads(healthy, tick=0, predictor=pred)
        self.assertTrue(pads["reserve_feasible"])
        self.assertTrue(pads["alternate_pad_reachable"])
        self.assertEqual(len(pads["reachable_ids"]), 2)
        route = pred.simulate_route(
            healthy,
            [(650.0, 500.0)],
            max_ticks=30,
            stop_radius=8.0,
            reserve_margin=1.0,
        )
        self.assertTrue(route["feasible"])
        self.assertTrue(route["reached"])
        self.assertFalse(route["crashed"])
        self.assertTrue(route["safe_pad_reachable"])
        self.assertTrue(route["alternate_pad_reachable"])
        self.assertFalse(route["reserve_failed"])

        # Per-tick reserve fails before a crash when moving away from pads.
        low = dict(base)
        low.update(x=350.0, y=500.0, battery=32.0, status="MOVING")
        failed = pred.simulate_route(
            low,
            [(900.0, 500.0)],
            max_ticks=80,
            stop_radius=8.0,
            reserve_margin=1.0,
        )
        self.assertTrue(failed["reserve_failed"])
        self.assertFalse(failed["feasible"])
        self.assertFalse(failed["crashed"])
        self.assertIsNotNone(failed["reserve_failed_tick"])
        self.assertGreater(failed["reserve_failed_tick"], 0)
        self.assertFalse(failed["reached"])

        # Initial reserve failure is detected without moving/crashing.
        starved = dict(base)
        starved.update(x=500.0, y=500.0, battery=20.0, status="MOVING")
        initial_fail = pred.simulate_route(
            starved,
            [(650.0, 500.0)],
            max_ticks=30,
            stop_radius=8.0,
            reserve_margin=1.0,
        )
        self.assertTrue(initial_fail["reserve_failed"])
        self.assertEqual(initial_fail["reserve_failed_tick"], 0)
        self.assertEqual(initial_fail["ticks"], 0)
        self.assertFalse(initial_fail["feasible"])
        self.assertFalse(initial_fail["crashed"])

    def test_expanding_storm_surge_increases_exposure(self) -> None:
        calm = route_scenario(
            storms=[
                {
                    "id": "S1",
                    "x": 500.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 50.0,
                    "surges": [],
                }
            ]
        )
        surged = route_scenario(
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
                            "surge_radius": 150.0,
                        }
                    ],
                }
            ]
        )
        results = []
        for scenario in (calm, surged):
            env = TrainingEnv(scenario)
            state = env.reset()
            pred = WorldPredictor(env.init_config, state)
            drone = dict(state["drones"][0])
            drone.update(x=300.0, y=500.0, battery=115.0, status="MOVING")
            if scenario is surged:
                self.assertEqual(pred.storms_at(0)[0]["radius"], 50.0)
                self.assertAlmostEqual(
                    pred.storms_at(20)[0]["radius"], 150.0, delta=0.1
                )
            rollout = pred.simulate_route(
                drone,
                [(900.0, 500.0)],
                max_ticks=18,
                stop_radius=2.0,
                require_reserve=False,
            )
            results.append(rollout)
        calm_r, surge_r = results
        self.assertGreater(surge_r["storm_ticks"], calm_r["storm_ticks"])
        self.assertGreater(surge_r["battery_used"], calm_r["battery_used"])
        self.assertFalse(calm_r["crashed"])
        self.assertFalse(surge_r["crashed"])

    def test_simulate_direct_move_matches_engine_trajectory(self) -> None:
        scenario = load_scenario("pub_01_valley_ops")
        engine = SimulationEngine(scenario, record_replay=False)
        state = engine.get_observation()
        pred = WorldPredictor(engine.get_init_config(), state)
        drone = dict(state["drones"][0])
        did = drone["id"]
        rollout = pred.simulate_direct_move(
            drone, 350.0, 300.0, max_ticks=12, stop_radius=2.0
        )
        # Replay the same MOVE-toward-target actions in the real engine.
        for _ in range(rollout["ticks"]):
            engine.step(
                [
                    {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": 350.0,
                        "y": 300.0,
                    }
                ]
            )
        obs = next(
            d
            for d in engine.get_observation()["drones"]
            if d["id"] == did
        )
        self.assertAlmostEqual(rollout["x"], obs["x"], delta=0.05)
        self.assertAlmostEqual(rollout["y"], obs["y"], delta=0.05)
        self.assertAlmostEqual(rollout["final_battery"], obs["battery"], delta=0.1)
        self.assertEqual(rollout["crashed"], obs["crashed"])


if __name__ == "__main__":
    unittest.main()
