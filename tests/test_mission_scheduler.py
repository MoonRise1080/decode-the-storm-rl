from __future__ import annotations

import contextlib
import copy
import unittest
from pathlib import Path
from unittest import mock

from rl import controller as controller_module
from rl.candidates import CandidateGenerator
from rl.controller import SkyFleetController
from rl.env import TrainingEnv
from rl.forward_model import WorldPredictor
from rl.motion_planner import MotionPlanner
from rl.scheduler import SchedulerConfig, TaskScheduler

MISSING_POLICY_PATH = Path(__file__).resolve().parent / "missing_policy_weights.npz"


def _hub(
    hub_id: str = "H1",
    x: float = 100.0,
    y: float = 100.0,
    pads: int = 2,
) -> dict:
    return {
        "id": hub_id,
        "name": hub_id,
        "x": float(x),
        "y": float(y),
        "charge_pads": int(pads),
    }


def _order(
    oid: str = "O1",
    x: float = 140.0,
    y: float = 100.0,
    *,
    hub_id: str = "H1",
    weight: float = 1.0,
    priority: str = "STANDARD",
    spawn_tick: int = 0,
    deadline_tick: int = 80,
    expire_tick: int = 110,
    base_reward: float = 100.0,
    perishable: bool = False,
    decay_rate: float = 0.0,
) -> dict:
    return {
        "id": oid,
        "x": float(x),
        "y": float(y),
        "hub_id": hub_id,
        "origin_hub_id": hub_id,
        "weight": float(weight),
        "priority": priority,
        "spawn_tick": int(spawn_tick),
        "deadline_tick": int(deadline_tick),
        "expire_tick": int(expire_tick),
        "base_reward": float(base_reward),
        "perishable": bool(perishable),
        "decay_rate": float(decay_rate),
    }


def _scenario(
    scenario_id: str,
    *,
    max_ticks: int = 80,
    hubs: list[dict] | None = None,
    orders: list[dict] | None = None,
    hidden_orders: list[dict] | None = None,
    storms: list[dict] | None = None,
    no_fly_zones: list[dict] | None = None,
    hub_blackouts: list[dict] | None = None,
    recon_zones: list[dict] | None = None,
    default_fleet: list[dict] | None = None,
    drones: list[dict] | None = None,
    fleet_budget: int = 2000,
    max_fleet_size: int = 10,
) -> dict:
    hubs = hubs or [_hub()]
    scenario = {
        "id": scenario_id,
        "name": scenario_id,
        "biome": "valley",
        "seed": 11,
        "max_ticks": int(max_ticks),
        "fleet_budget": int(fleet_budget),
        "max_fleet_size": int(max_fleet_size),
        "default_fleet": default_fleet
        or [{"drone_class": "SCOUT", "home_hub": hubs[0]["id"]}],
        "hubs": hubs,
        "storms": storms or [],
        "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
        "no_fly_zones": no_fly_zones or [],
        "hub_blackouts": hub_blackouts or [],
        "recon_zones": recon_zones or [],
        "orders": orders or [],
        "hidden_orders": hidden_orders or [],
    }
    if drones is not None:
        scenario["drones"] = drones
    return scenario


def _scheduler_state(scenario: dict):
    env = TrainingEnv(scenario)
    state = env.reset()
    pred = WorldPredictor(env.init_config, state)
    return env, state, pred


def _run_episode(
    scenario: dict,
    *,
    draft: list[dict] | str = "recruiter",
    missing_policy: bool = True,
):
    env = TrainingEnv(scenario)
    env.reset()
    config = env.init_config
    patch = (
        mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        )
        if missing_policy
        else contextlib.nullcontext()
    )
    with patch:
        controller = SkyFleetController(config)
        if draft == "recruiter":
            fleet_draft = controller.select_fleet(config)
        elif draft == "none":
            fleet_draft = None
        else:
            fleet_draft = draft
        obs = env.reset(fleet_draft=fleet_draft)
        while not env.done:
            actions = controller.decide(obs)
            assert type(actions) is list
            obs, _info = env.step(actions)
    return env, controller


class TestMissionScheduler(unittest.TestCase):
    def assert_safe(self, score: dict) -> None:
        stats = score["stats"]
        self.assertEqual(stats["crashed_drones"], 0)
        self.assertEqual(stats["nfz_violations"], 0)
        self.assertEqual(stats["invalid_actions"], 0)

    # ------------------------------------------------------------------ storm chains
    def test_storm_over_hub_mission_loads_and_delivers(self) -> None:
        scenario = _scenario(
            "wp21_storm_hub",
            max_ticks=50,
            storms=[
                {
                    "id": "S1",
                    "x": 100.0,
                    "y": 100.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 60.0,
                    "base_radius": 60.0,
                    "surges": [],
                }
            ],
            orders=[_order("O1", 140.0, 100.0, deadline_tick=30, expire_tick=45)],
            default_fleet=[{"drone_class": "RUNNER", "home_hub": "H1"}],
        )
        env, state, pred = _scheduler_state(scenario)
        scheduler = TaskScheduler()
        tasks = scheduler.schedule(state, pred, MotionPlanner())
        self.assertEqual(tasks[0].kind, "load")
        self.assertEqual(tasks[0].order_ids, ["O1"])
        self.assertTrue(tasks[0].metadata.get("mission_chain", False))
        self.assertTrue(tasks[0].metadata.get("full_validated", False))
        env, _ = _run_episode(
            scenario, draft=[{"drone_class": "RUNNER", "home_hub": "H1"}]
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["delivered_orders"], 1)

    def test_en_route_storm_continues_mission_with_feasible_reserve(self) -> None:
        scenario = _scenario(
            "wp21_enroute_storm_continue",
            max_ticks=80,
            hubs=[_hub("H1", 100.0, 500.0)],
            storms=[
                {
                    "id": "S1",
                    "x": 400.0,
                    "y": 500.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 70.0,
                    "base_radius": 70.0,
                    "surges": [],
                }
            ],
            orders=[_order("O1", 500.0, 500.0, weight=2.0, deadline_tick=70, expire_tick=79)],
            drones=[
                {
                    "drone_class": "RUNNER",
                    "home_hub": "H1",
                    "x": 300.0,
                    "y": 500.0,
                    "battery": 115.0,
                }
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        state = copy.deepcopy(state)
        state["drones"][0]["cargo"] = ["O1"]
        state["drones"][0]["payload_weight"] = 2.0
        state["orders"][0]["status"] = "LOADED"
        state["orders"][0]["assigned_drone"] = "D01_R"
        state["orders"][0]["first_loaded_tick"] = 0
        pred.update(state)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        self.assertEqual(task.kind, "deliver")
        self.assertEqual(task.order_ids, ["O1"])
        self.assertTrue(task.metadata.get("mission_chain", False))
        self.assertGreater(task.priority, 0.0)

    def test_en_route_low_reserve_diverts_to_safe_pad(self) -> None:
        scenario = _scenario(
            "wp21_divert",
            max_ticks=80,
            hubs=[_hub("H1", 700.0, 500.0)],
            orders=[_order("O1", 100.0, 500.0, weight=2.0, priority="CRITICAL", base_reward=200.0)],
            drones=[
                {
                    "drone_class": "RUNNER",
                    "home_hub": "H1",
                    "x": 650.0,
                    "y": 500.0,
                    "battery": 40.0,
                }
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        state = copy.deepcopy(state)
        state["drones"][0]["cargo"] = ["O1"]
        state["drones"][0]["payload_weight"] = 2.0
        state["orders"][0]["status"] = "LOADED"
        state["orders"][0]["assigned_drone"] = "D01_R"
        state["orders"][0]["first_loaded_tick"] = 0
        pred.update(state)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        self.assertEqual(task.kind, "charge")
        self.assertEqual(task.hub_id, "H1")
        self.assertTrue(
            task.metadata.get("cargo_reserve_failed", False)
            or task.metadata.get("battery_blocked", False)
        )

    # ------------------------------------------------------------------ recon continuation
    def test_recon_scan_picks_new_order_before_charging(self) -> None:
        scenario = _scenario(
            "wp21_recon_continue",
            max_ticks=70,
            hubs=[_hub("H1", 500.0, 500.0, 2)],
            recon_zones=[
                {
                    "id": "RZ1",
                    "x": 530.0,
                    "y": 500.0,
                    "radius": 20.0,
                    "active_tick": 0,
                    "expire_tick": 69,
                    "hidden_order_count": 1,
                }
            ],
            hidden_orders=[
                {
                    "id": "HO1",
                    "recon_zone_id": "RZ1",
                    "x": 560.0,
                    "y": 500.0,
                    "hub_id": "H1",
                    "origin_hub_id": "H1",
                    "weight": 2.0,
                    "priority": "CRITICAL",
                    "rel_deadline": 40,
                    "rel_expire": 60,
                    "base_reward": 180.0,
                    "perishable": False,
                    "decay_rate": 0.0,
                }
            ],
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 520.0,
                    "y": 500.0,
                    "battery": 30.0,
                }
            ],
        )
        env = TrainingEnv(scenario)
        obs = env.reset()
        config = env.init_config
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(config)
        first_actions = controller.decide(obs)
        self.assertEqual(first_actions[0]["type"], "MOVE")
        obs, info = env.step(first_actions)
        self.assertEqual(info.invalid_errors, [])
        self.assertTrue(
            any(o["id"] == "HO1" and o["status"] == "AVAILABLE" for o in obs["orders"])
        )
        controller.predictor.update(obs)
        tasks = controller.scheduler.schedule(
            obs, controller.predictor, controller.planner
        )
        task = tasks[0]
        self.assertIn(task.kind, ("pickup", "load"))
        self.assertIn("HO1", task.order_ids)
        # Battery is below charge_threshold, yet the feasible recon mission
        # must take precedence over an automatic charge/return.
        self.assertGreater(task.metadata.get("reserve_margin", 0.0), 0.0)
        self.assertTrue(task.metadata.get("mission_chain", False))

        # Deterministic controller/scheduler/planner continuation (heuristic
        # candidate selection) after the recon scan picks up and delivers the
        # revealed order before charging/returning.
        env2, _ = _run_episode(
            scenario,
            draft="none",
            missing_policy=True,
        )
        score = env2.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["recon_scanned"], 1)
        self.assertEqual(score["stats"]["delivered_orders"], 1)

    def test_recon_heavy_hidden_order_delegated_to_heavy(self) -> None:
        scenario = _scenario(
            "wp21_recon_heavy",
            max_ticks=40,
            hubs=[_hub("H1", 500.0, 500.0, 2)],
            recon_zones=[
                {
                    "id": "RZ1",
                    "x": 530.0,
                    "y": 500.0,
                    "radius": 20.0,
                    "active_tick": 0,
                    "expire_tick": 39,
                    "hidden_order_count": 1,
                }
            ],
            hidden_orders=[
                {
                    "id": "HO1",
                    "recon_zone_id": "RZ1",
                    "x": 600.0,
                    "y": 500.0,
                    "hub_id": "H1",
                    "origin_hub_id": "H1",
                    "weight": 10.0,
                    "priority": "CRITICAL",
                    "rel_deadline": 35,
                    "rel_expire": 39,
                    "base_reward": 200.0,
                    "perishable": False,
                    "decay_rate": 0.0,
                }
            ],
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 520.0,
                    "y": 500.0,
                    "battery": 85.0,
                },
                {
                    "drone_class": "HEAVY",
                    "home_hub": "H1",
                    "x": 500.0,
                    "y": 500.0,
                    "battery": 155.0,
                },
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        # Trigger scan directly with a MOVE inside the sensor/zone area.
        state, info = env.step(
            [
                {
                    "type": "MOVE",
                    "drone_id": "D01_S",
                    "x": 530.0,
                    "y": 500.0,
                }
            ]
        )
        self.assertEqual(info.invalid_errors, [])
        pred.update(state)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        scout_task = scheduler.task_for_drone("D01_S")
        heavy_task = scheduler.task_for_drone("D02_H")
        self.assertEqual(heavy_task.kind, "load")
        self.assertIn("HO1", heavy_task.order_ids)
        self.assertNotIn("HO1", scout_task.order_ids)
        # Scout payload cannot fit the heavy order at all.
        scout = next(d for d in state["drones"] if d["id"] == "D01_S")
        hub = next(h for h in state["hubs"] if h["id"] == "H1")
        hidden_order = next(o for o in state["orders"] if o["id"] == "HO1")
        result = scheduler.missions.evaluate_pickup_fast(
            scout, hub, [hidden_order], int(state["tick"]), pred, scheduler.config
        )
        self.assertFalse(result.feasible)
        self.assertEqual(result.failure_reason, "payload_limit")

    # ------------------------------------------------------------------ role / payload
    def test_heavy_order_assignment_payload_limits_and_role_separation(self) -> None:
        scenario = _scenario(
            "wp21_heavy",
            max_ticks=120,
            hubs=[_hub("H1", 500.0, 500.0, 2)],
            orders=[
                _order("OH", 600.0, 500.0, weight=10.0, priority="URGENT", base_reward=180.0),
                _order("OL", 510.0, 500.0, weight=1.0, priority="STANDARD", base_reward=80.0),
            ],
            drones=[
                {"drone_class": "SCOUT", "home_hub": "H1", "x": 500.0, "y": 500.0, "battery": 85.0},
                {"drone_class": "RUNNER", "home_hub": "H1", "x": 500.0, "y": 500.0, "battery": 115.0},
                {"drone_class": "HEAVY", "home_hub": "H1", "x": 500.0, "y": 500.0, "battery": 155.0},
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        tasks = {did: scheduler.task_for_drone(did) for did in ("D01_S", "D02_R", "D03_H")}
        self.assertIn("OH", tasks["D03_H"].order_ids)
        self.assertNotIn("OH", tasks["D01_S"].order_ids)
        self.assertNotIn("OH", tasks["D02_R"].order_ids)
        light_assignee = [
            t for t in tasks.values() if "OL" in t.order_ids
        ]
        self.assertTrue(light_assignee)
        self.assertNotEqual(light_assignee[0].drone_id, "D03_H")
        # Payload fit is enforced on every generated load candidate.
        generator = CandidateGenerator()
        for drone in state["drones"]:
            cands = generator.generate(state, drone, pred)
            for cand in cands:
                if cand.kind in ("load", "pickup"):
                    self.assertLessEqual(
                        float(cand.metadata.get("batch_weight", 0.0)),
                        float(drone["max_payload"]) + 1e-6,
                    )
                    if (
                        cand.target_order_ids
                        and drone["drone_class"] != "HEAVY"
                    ):
                        self.assertNotIn("OH", cand.target_order_ids)
        # With only a small/fast light order, HEAVY should not take it over SCOUT.
        light_only = _scenario(
            "wp21_light_only",
            max_ticks=120,
            hubs=[_hub("H1", 500.0, 500.0, 2)],
            orders=[_order("OL", 700.0, 500.0, weight=1.0, base_reward=80.0)],
            drones=[
                {"drone_class": "SCOUT", "home_hub": "H1", "x": 500.0, "y": 500.0, "battery": 85.0},
                {"drone_class": "HEAVY", "home_hub": "H1", "x": 500.0, "y": 500.0, "battery": 155.0},
            ],
        )
        env2, state2, pred2 = _scheduler_state(light_only)
        scheduler2 = TaskScheduler()
        scheduler2.schedule(state2, pred2, MotionPlanner())
        self.assertIn("OL", scheduler2.task_for_drone("D01_S").order_ids)
        self.assertNotIn("OL", scheduler2.task_for_drone("D02_H").order_ids)

    # ------------------------------------------------------------------ charge / pads
    def test_charge_under_storm_is_allowed(self) -> None:
        scenario = _scenario(
            "wp21_storm_charge",
            max_ticks=20,
            storms=[
                {
                    "id": "S1",
                    "x": 100.0,
                    "y": 100.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 60.0,
                    "base_radius": 60.0,
                    "surges": [],
                }
            ],
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 15.0,
                }
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_S")
        self.assertEqual(task.kind, "charge")
        self.assertEqual(task.hub_id, "H1")
        env, _ = _run_episode(scenario, draft="none")
        self.assert_safe(env.engine.get_score())
        self.assertGreater(env.engine.drones[0]["battery"], 15.0)

    def test_outage_chooses_alternate_powered_pad(self) -> None:
        scenario = _scenario(
            "wp21_alt_pad",
            max_ticks=70,
            hubs=[_hub("H1", 100.0, 100.0, 1), _hub("H2", 250.0, 100.0, 2)],
            hub_blackouts=[
                {
                    "id": "BO1",
                    "hub_id": "H1",
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 100,
                }
            ],
            drones=[
                {
                    "drone_class": "RUNNER",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 35.0,
                }
            ],
        )
        env, state, pred = _scheduler_state(scenario)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        self.assertEqual(task.kind, "charge")
        self.assertEqual(task.hub_id, "H2")
        env, _ = _run_episode(scenario, draft="none")
        score = env.engine.get_score()
        self.assert_safe(score)
        drone = env.engine.drones[0]
        self.assertGreater(drone["battery"], 35.0)
        self.assertGreater(drone["x"], 100.0)

    def test_pad_shortage_limits_charge_requests_with_mission_scheduler(self) -> None:
        scenario = _scenario(
            "wp21_pad_shortage",
            max_ticks=20,
            hubs=[_hub("H1", 100.0, 100.0, 1)],
            default_fleet=[
                {"drone_class": "SCOUT", "home_hub": "H1"},
                {"drone_class": "SCOUT", "home_hub": "H1"},
            ],
            drones=[
                {"drone_class": "SCOUT", "home_hub": "H1", "x": 100.0, "y": 100.0, "battery": 10.0},
                {"drone_class": "SCOUT", "home_hub": "H1", "x": 100.0, "y": 100.0, "battery": 12.0},
            ],
        )

        env = TrainingEnv(scenario)
        env.reset()
        config = env.init_config
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(config)
        obs = env.reset()
        while not env.done:
            actions = controller.decide(obs)
            charge_count = sum(
                1
                for a in actions
                if a.get("type") == "CHARGE" and a.get("hub_id") == "H1"
            )
            self.assertLessEqual(charge_count, 1)
            obs, _info = env.step(actions)
        self.assert_safe(env.engine.get_score())

    # ------------------------------------------------------------------ reserve / hysteresis
    def test_conservative_reserve_with_surge_uncertainty(self) -> None:
        def build(surge_radius: float) -> dict:
            return _scenario(
                f"wp21_surge_{int(surge_radius)}",
                max_ticks=80,
                hubs=[_hub("H1", 100.0, 500.0, 2)],
                storms=[
                    {
                        "id": "S1",
                        "x": 300.0,
                        "y": 500.0,
                        "vx": 0.0,
                        "vy": 0.0,
                        "radius": 40.0,
                        "base_radius": 40.0,
                        "surges": [
                            {
                                "warn_tick": 0,
                                "start_tick": 5,
                                "end_tick": 60,
                                "surge_radius": surge_radius,
                            }
                        ],
                    }
                ],
                orders=[
                    _order(
                        "O1",
                        500.0,
                        500.0,
                        weight=2.0,
                        priority="URGENT",
                        deadline_tick=70,
                        expire_tick=79,
                        base_reward=180.0,
                    )
                ],
                drones=[
                    {
                        "drone_class": "RUNNER",
                        "home_hub": "H1",
                        "x": 100.0,
                        "y": 500.0,
                        "battery": 110.0,
                    }
                ],
            )

        results = {}
        for surge_radius in (50.0, 160.0):
            env, state, pred = _scheduler_state(build(surge_radius))
            state = copy.deepcopy(state)
            state["drones"][0]["battery"] = 110.0
            pred.update(state)
            scheduler = TaskScheduler()
            drone = state["drones"][0]
            hub = state["hubs"][0]
            order = state["orders"][0]
            result = scheduler.missions.evaluate_pickup_fast(
                drone, hub, [order], 0, pred, scheduler.config
            )
            results[surge_radius] = result
            scheduler.schedule(state, pred, MotionPlanner())
            task = scheduler.task_for_drone("D01_R")
            if surge_radius == 160.0:
                self.assertFalse(result.feasible)
                self.assertEqual(result.failure_reason, "reserve_failed")
                self.assertNotIn(task.kind, ("load", "pickup"))
            else:
                self.assertTrue(result.feasible)
                self.assertEqual(task.kind, "load")
        self.assertTrue(results[50.0].feasible)
        self.assertFalse(results[160.0].feasible)

    def test_mission_continuation_hysteresis_and_repeatability(self) -> None:
        scenario = _scenario(
            "wp21_continuation",
            max_ticks=80,
            hubs=[_hub("H1", 500.0, 500.0, 2)],
            orders=[_order("O1", 600.0, 500.0, weight=1.0, deadline_tick=70, expire_tick=79)],
        )
        env, state, pred = _scheduler_state(scenario)
        scheduler = TaskScheduler(SchedulerConfig())
        scheduler.schedule(state, pred, MotionPlanner())
        first = scheduler.task_for_drone("D01_S")
        self.assertEqual(first.kind, "load")
        self.assertIn("O1", first.order_ids)

        state2 = copy.deepcopy(state)
        state2["tick"] = 1
        pred.update(state2)
        scheduler.schedule(state2, pred, MotionPlanner())
        second = scheduler.task_for_drone("D01_S")
        self.assertEqual(second.kind, "load")
        self.assertIn("O1", second.order_ids)
        self.assertGreater(second.priority, first.priority)
        # Repeated scheduling of the same state is stable / non-compounding.
        tasks_a = scheduler.schedule(state2, pred, MotionPlanner())
        tasks_b = scheduler.schedule(state2, pred, MotionPlanner())
        self.assertEqual(tasks_a, tasks_b)
        self.assertEqual(tasks_b[0].priority, second.priority)


if __name__ == "__main__":
    unittest.main()
