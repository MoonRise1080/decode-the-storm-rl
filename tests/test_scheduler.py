from __future__ import annotations

import copy
import time
import unittest
from pathlib import Path

from rl.candidates import CandidateGenerator, ReservationState
from rl.env import TrainingEnv, load_scenario
from rl.forward_model import WorldPredictor
from rl.motion_planner import MotionPlanner
from rl.scheduler import SchedulerConfig, TaskScheduler

ROOT = Path(__file__).resolve().parents[1]


def custom_scenario(**overrides) -> dict:
    scenario = {
        "id": "sched_tiny",
        "name": "Sched Tiny",
        "biome": "valley",
        "seed": 21,
        "max_ticks": 240,
        "fleet_budget": 1000,
        "max_fleet_size": 4,
        "default_fleet": [{"drone_class": "RUNNER", "home_hub": "H1"}],
        "hubs": [
            {"id": "H1", "name": "H1", "x": 100.0, "y": 500.0, "charge_pads": 2}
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


def make_order(oid: str, x: float, y: float, **overrides) -> dict:
    order = {
        "id": oid,
        "x": x,
        "y": y,
        "hub_id": "H1",
        "origin_hub_id": "H1",
        "weight": 1.0,
        "priority": "STANDARD",
        "spawn_tick": 0,
        "deadline_tick": 200,
        "expire_tick": 230,
        "base_reward": 100.0,
        "perishable": False,
        "decay_rate": 0.0,
        "status": "AVAILABLE",
    }
    order.update(overrides)
    return order


def setup(scenario: dict):
    env = TrainingEnv(scenario)
    state = env.reset()
    pred = WorldPredictor(env.init_config, state)
    return env, state, pred


class TestScheduler(unittest.TestCase):
    def test_no_order_double_assignment_and_idle_fallback(self) -> None:
        scenario = load_scenario(ROOT / "scenarios" / "pub_01_valley_ops.json")
        env, state, pred = setup(scenario)
        scheduler = TaskScheduler()
        tasks = scheduler.schedule(state, pred, MotionPlanner())
        self.assertEqual(len(tasks), len(state["drones"]))
        self.assertEqual(
            [t.drone_id for t in tasks],
            [d["id"] for d in state["drones"]],
        )
        claimed_orders: list[str] = []
        for t in tasks:
            self.assertIn(
                t.kind,
                {
                    "deliver",
                    "load",
                    "pickup",
                    "charge",
                    "scan",
                    "unload",
                    "evade",
                    "reposition",
                    "idle",
                },
            )
            if t.kind in ("load", "pickup"):
                claimed_orders.extend(t.order_ids)
        self.assertEqual(len(claimed_orders), len(set(claimed_orders)))

    def test_deterministic_output(self) -> None:
        scenario = load_scenario(ROOT / "scenarios" / "pub_02_gale_corridor.json")
        env, state, pred = setup(scenario)
        s1 = TaskScheduler()
        s2 = TaskScheduler()
        tasks1 = s1.schedule(state, pred, MotionPlanner())
        tasks2 = s2.schedule(state, pred, MotionPlanner())
        self.assertEqual(tasks1, tasks2)
        # Repeated scheduling on same state with same scheduler is stable.
        tasks1b = s1.schedule(state, pred, MotionPlanner())
        self.assertEqual(tasks1b, tasks1)

    def test_replans_for_new_high_priority_order(self) -> None:
        old_order = make_order(
            "O1", 500.0, 500.0, weight=7.0, base_reward=100.0
        )
        scenario = custom_scenario(orders=[old_order])
        env, state, pred = setup(scenario)
        scheduler = TaskScheduler()
        tasks = scheduler.schedule(state, pred, MotionPlanner())
        assigned = scheduler.task_for_drone("D01_R")
        self.assertIn("O1", assigned.order_ids)

        # Add a higher-priority order that competes for the same payload.
        new_order = make_order(
            "O2",
            600.0,
            500.0,
            weight=7.0,
            priority="CRITICAL",
            base_reward=200.0,
        )
        state2 = copy.deepcopy(state)
        state2["orders"].append(new_order)
        pred.update(state2)
        tasks2 = scheduler.schedule(state2, pred, MotionPlanner())
        assigned2 = scheduler.task_for_drone("D01_R")
        self.assertIn("O2", assigned2.order_ids)
        self.assertNotIn("O1", assigned2.order_ids)

    def test_replans_away_from_new_nfz(self) -> None:
        order_a = make_order(
            "OA",
            900.0,
            500.0,
            priority="CRITICAL",
            base_reward=200.0,
        )
        order_b = make_order(
            "OB", 250.0, 500.0, priority="STANDARD", base_reward=100.0
        )
        scenario = custom_scenario(orders=[order_a, order_b])
        env, state, pred = setup(scenario)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        assigned = scheduler.task_for_drone("D01_R")
        self.assertIn("OA", assigned.order_ids)

        # Add active NFZ blocking the path from hub to OA's drop point.
        state2 = copy.deepcopy(state)
        state2["no_fly_zones"] = [
            {
                "id": "NFZ-1",
                "x": 500.0,
                "y": 500.0,
                "radius": 100.0,
                "warn_tick": 0,
                "start_tick": 0,
                "end_tick": 200,
                "status": "ACTIVE",
            }
        ]
        pred.update(state2)
        scheduler = TaskScheduler(SchedulerConfig(nfz_route_penalty=2.0))
        scheduler.schedule(state2, pred, MotionPlanner())
        assigned2 = scheduler.task_for_drone("D01_R")
        self.assertIn("OB", assigned2.order_ids)
        self.assertNotIn("OA", assigned2.order_ids)

    def test_low_battery_prioritizes_charge(self) -> None:
        scenario = custom_scenario(orders=[make_order("O1", 500.0, 500.0)])
        env, state, pred = setup(scenario)
        state = copy.deepcopy(state)
        state["drones"][0]["battery"] = 12.0  # 12/115 ~ 10%
        pred.update(state)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        self.assertEqual(task.kind, "charge")
        self.assertEqual(task.hub_id, "H1")

    def test_hazard_inside_triggers_evade(self) -> None:
        scenario = custom_scenario(
            no_fly_zones=[
                {
                    "id": "NFZ-1",
                    "x": 100.0,
                    "y": 500.0,
                    "radius": 200.0,
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 100,
                }
            ]
        )
        env, state, pred = setup(scenario)
        # Put drone airborne inside the active NFZ (outside hub dock radius).
        state = copy.deepcopy(state)
        state["drones"][0]["x"] = 180.0
        state["drones"][0]["y"] = 500.0
        pred.update(state)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        self.assertEqual(task.kind, "evade")

    def test_candidates_for_task_compatible(self) -> None:
        scenario = custom_scenario(orders=[make_order("O1", 500.0, 500.0)])
        env, state, pred = setup(scenario)
        scheduler = TaskScheduler()
        scheduler.schedule(state, pred, MotionPlanner())
        task = scheduler.task_for_drone("D01_R")
        gen = CandidateGenerator()
        cands = scheduler.candidates_for_task(
            task,
            state,
            state["drones"][0],
            pred,
            gen,
            ReservationState(),
        )
        self.assertTrue(cands)
        self.assertTrue(all(isinstance(c.kind, str) for c in cands))

    def test_cpu_budget_sample_scenario(self) -> None:
        scenario = load_scenario(ROOT / "scenarios" / "pub_04_frontier_relay.json")
        env, state, pred = setup(scenario)
        scheduler = TaskScheduler()
        planner = MotionPlanner()
        # Warmup then measure several schedules.
        scheduler.schedule(state, pred, planner)
        t0 = time.perf_counter()
        runs = 5
        for _ in range(runs):
            scheduler.schedule(state, pred, planner)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
        self.assertLess(elapsed_ms, 60.0, f"schedule took {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
