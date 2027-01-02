from __future__ import annotations

import builtins
import contextlib
import json
import pathlib
import unittest
from pathlib import Path
from unittest import mock

from rl import controller as controller_module
from rl.controller import SkyFleetController
from rl.env import TrainingEnv
from rl.eval import audit_runtime_dependencies

MISSING_POLICY_PATH = Path(__file__).resolve().parent / "missing_policy_weights.npz"


def _hub(hub_id: str = "H1", x: float = 100.0, y: float = 100.0, pads: int = 2) -> dict:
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
    deadline_tick: int = 40,
    expire_tick: int = 60,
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
    max_ticks: int = 60,
    hubs: list[dict] | None = None,
    orders: list[dict] | None = None,
    hidden_orders: list[dict] | None = None,
    storms: list[dict] | None = None,
    no_fly_zones: list[dict] | None = None,
    hub_blackouts: list[dict] | None = None,
    recon_zones: list[dict] | None = None,
    default_fleet: list[dict] | None = None,
    drones: list[dict] | None = None,
    fleet_budget: int = 1000,
    max_fleet_size: int = 6,
) -> dict:
    hubs = hubs or [_hub()]
    scenario = {
        "id": scenario_id,
        "name": scenario_id,
        "biome": "valley",
        "seed": 7,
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


def _run_episode(
    scenario: dict,
    *,
    draft: str | list[dict] | None = "recruiter",
    missing_policy: bool = False,
    observer=None,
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
        actions_log: list[list[dict]] = []
        while not env.done:
            actions = controller.decide(obs)
            if type(actions) is not list:
                raise AssertionError("decide() must return a plain list")
            actions_log.append(actions)
            if observer is not None:
                observer(obs, actions)
            obs, _info = env.step(actions)
    return env, actions_log


class TestEdgeCases(unittest.TestCase):
    def assert_safe(self, score: dict) -> None:
        stats = score["stats"]
        self.assertEqual(stats["crashed_drones"], 0)
        self.assertEqual(stats["nfz_violations"], 0)
        self.assertEqual(stats["invalid_actions"], 0)

    def test_recon_zone_hidden_order_unlocks_and_delivers(self) -> None:
        scenario = _scenario(
            "edge_recon",
            max_ticks=50,
            recon_zones=[
                {
                    "id": "RZ1",
                    "x": 120.0,
                    "y": 100.0,
                    "radius": 50.0,
                    "active_tick": 0,
                    "expire_tick": 49,
                    "hidden_order_count": 1,
                }
            ],
            hidden_orders=[
                {
                    "id": "HO1",
                    "recon_zone_id": "RZ1",
                    "x": 150.0,
                    "y": 100.0,
                    "hub_id": "H1",
                    "origin_hub_id": "H1",
                    "weight": 2.0,
                    "priority": "CRITICAL",
                    "rel_deadline": 35,
                    "rel_expire": 55,
                    "base_reward": 180.0,
                    "perishable": False,
                    "decay_rate": 0.0,
                }
            ],
        )
        env, _actions = _run_episode(
            scenario, draft=[{"drone_class": "SCOUT", "home_hub": "H1"}]
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["recon_total"], 1)
        self.assertEqual(score["stats"]["recon_scanned"], 1)
        self.assertEqual(score["stats"]["delivered_orders"], 1)
        hidden = env.engine._all_orders[0]
        self.assertEqual(hidden["status"], "DELIVERED")
        self.assertIsNotNone(hidden["delivered_tick"])

    def test_relay_unload_and_same_tick_load_handoff(self) -> None:
        scenario = _scenario(
            "edge_relay",
            max_ticks=30,
            default_fleet=[
                {"drone_class": "SCOUT", "home_hub": "H1"},
                {"drone_class": "SCOUT", "home_hub": "H1"},
            ],
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 20.0,
                },
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 80.0,
                },
            ],
            orders=[_order("O1", 140.0, 100.0)],
        )
        env = TrainingEnv(scenario)
        obs = env.reset()
        obs, info = env.step(
            [
                {
                    "type": "LOAD",
                    "drone_id": "D01_S",
                    "hub_id": "H1",
                    "order_ids": ["O1"],
                }
            ]
        )
        self.assertEqual(info.invalid_errors, [])
        self.assertEqual(obs["drones"][0]["cargo"], ["O1"])

        # Low-battery loaded drone docked with a stronger helper triggers the
        # relay unload plan; heuristic fallback selects it deterministically.
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            controller = SkyFleetController(env.init_config)
        self.assertIsNotNone(controller.predictor)
        actions = controller.decide(obs)
        d01_action = next(a for a in actions if a["drone_id"] == "D01_S")
        self.assertEqual(d01_action["type"], "UNLOAD")
        self.assertEqual(d01_action["order_ids"], ["O1"])
        self.assertEqual(d01_action["hub_id"], "H1")

        # Engine execution order supports a same-tick UNLOAD -> LOAD handoff
        # when the unloading drone precedes the loading drone in draft order.
        env2 = TrainingEnv(scenario)
        obs2 = env2.reset()
        _obs, info2 = env2.step(
            [
                {
                    "type": "LOAD",
                    "drone_id": "D01_S",
                    "hub_id": "H1",
                    "order_ids": ["O1"],
                }
            ]
        )
        self.assertEqual(info2.invalid_errors, [])
        obs3, info3 = env2.step(
            [
                {
                    "type": "UNLOAD",
                    "drone_id": "D01_S",
                    "hub_id": "H1",
                    "order_ids": ["O1"],
                },
                {
                    "type": "LOAD",
                    "drone_id": "D02_S",
                    "hub_id": "H1",
                    "order_ids": ["O1"],
                },
            ]
        )
        self.assertEqual(info3.invalid_errors, [])
        self.assertEqual(obs3["drones"][0]["cargo"], [])
        self.assertEqual(obs3["drones"][1]["cargo"], ["O1"])
        self.assertTrue(any(e["type"] == "UNLOAD" for e in info3.events))

    def test_blackout_diversion_to_online_hub(self) -> None:
        scenario = _scenario(
            "edge_blackout",
            max_ticks=45,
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
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 150.0,
                    "y": 100.0,
                    "battery": 25.0,
                }
            ],
        )
        start_battery = 25.0
        # Heuristic fallback path deterministically exercises the scheduler /
        # planner blackout diversion and recharge at the online hub.
        env, _actions = _run_episode(
            scenario, draft="none", missing_policy=True
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        drone = env.engine.drones[0]
        self.assertGreater(drone["battery"], start_battery + 1.0)
        self.assertFalse(drone["crashed"])
        self.assertIn(drone["status"], ("CHARGING", "DOCKED"))
        self.assertGreater(drone["x"], 150.0)

        # Runtime policy path must stay safe under any trained weights.
        env_policy, _ = _run_episode(
            scenario, draft="none", missing_policy=False
        )
        self.assert_safe(env_policy.engine.get_score())
        self.assertFalse(env_policy.engine.drones[0]["crashed"])

    def test_pad_shortage_limits_charge_requests(self) -> None:
        scenario = _scenario(
            "edge_pad",
            max_ticks=20,
            hubs=[_hub("H1", 100.0, 100.0, 1)],
            default_fleet=[
                {"drone_class": "SCOUT", "home_hub": "H1"},
                {"drone_class": "SCOUT", "home_hub": "H1"},
            ],
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 10.0,
                },
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 12.0,
                },
            ],
        )

        def observe(_obs, actions):
            charge_at_h1 = sum(
                1
                for action in actions
                if action.get("type") == "CHARGE"
                and action.get("hub_id") == "H1"
            )
            self.assertLessEqual(charge_at_h1, 1)

        env, actions_log = _run_episode(
            scenario, draft="none", observer=observe
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(len(actions_log), 20)
        self.assertTrue(
            any(
                d["battery"] > (10.0 if idx == 0 else 12.0)
                for idx, d in enumerate(env.engine.drones)
            )
        )

    def test_perishable_order_delivery_freshness(self) -> None:
        scenario = _scenario(
            "edge_perishable",
            max_ticks=50,
            orders=[
                _order(
                    "O1",
                    140.0,
                    100.0,
                    weight=2.0,
                    priority="CRITICAL",
                    deadline_tick=35,
                    expire_tick=55,
                    base_reward=200.0,
                    perishable=True,
                    decay_rate=0.04,
                )
            ],
        )
        env, _actions = _run_episode(
            scenario, draft=[{"drone_class": "SCOUT", "home_hub": "H1"}]
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["delivered_orders"], 1)
        order = env.engine._all_orders[0]
        self.assertEqual(order["status"], "DELIVERED")
        freshness = float(order["delivered_freshness"])
        self.assertLess(freshness, 1.0)
        self.assertGreaterEqual(freshness, 0.35)
        self.assertGreater(score["total_score"], 0.0)

    def test_storm_surge_safety_and_delivery(self) -> None:
        scenario = _scenario(
            "edge_storm_surge",
            max_ticks=70,
            storms=[
                {
                    "id": "S1",
                    "x": 300.0,
                    "y": 300.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "radius": 60.0,
                    "base_radius": 60.0,
                    "surges": [
                        {
                            "warn_tick": 0,
                            "start_tick": 10,
                            "end_tick": 40,
                            "surge_radius": 100.0,
                        }
                    ],
                }
            ],
            orders=[_order("O1", 280.0, 100.0, deadline_tick=55, expire_tick=65)],
        )
        surge_ticks: list[int] = []

        def observe(obs, _actions):
            if any(s.get("surge_status") == "SURGE" for s in obs["storms"]):
                surge_ticks.append(int(obs["tick"]))

        env, _actions = _run_episode(
            scenario,
            draft=[{"drone_class": "RUNNER", "home_hub": "H1"}],
            observer=observe,
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertTrue(surge_ticks)
        self.assertGreaterEqual(min(surge_ticks), 10)
        self.assertEqual(score["stats"]["delivered_orders"], 1)

    def test_nfz_warning_avoidance_and_delivery(self) -> None:
        scenario = _scenario(
            "edge_nfz_warning",
            max_ticks=70,
            no_fly_zones=[
                {
                    "id": "NFZ1",
                    "x": 220.0,
                    "y": 100.0,
                    "radius": 55.0,
                    "warn_tick": 0,
                    "start_tick": 15,
                    "end_tick": 45,
                }
            ],
            orders=[_order("O1", 350.0, 100.0, deadline_tick=55, expire_tick=65)],
        )
        warning_ticks: list[int] = []

        def observe(obs, _actions):
            if any(z.get("status") == "WARNING" for z in obs["no_fly_zones"]):
                warning_ticks.append(int(obs["tick"]))

        env, _actions = _run_episode(
            scenario,
            draft=[{"drone_class": "RUNNER", "home_hub": "H1"}],
            observer=observe,
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertTrue(warning_ticks)
        self.assertEqual(score["stats"]["nfz_violations"], 0)
        self.assertEqual(score["stats"]["delivered_orders"], 1)

    def test_no_order_degenerate_episode(self) -> None:
        scenario = _scenario(
            "edge_no_orders",
            max_ticks=20,
            drones=[
                {
                    "drone_class": "SCOUT",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 85.0,
                }
            ],
        )

        def observe(obs, _actions):
            self.assertEqual(obs["orders"], [])

        env, actions_log = _run_episode(
            scenario,
            draft=[{"drone_class": "SCOUT", "home_hub": "H1"}],
            observer=observe,
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["total_orders"], 0)
        self.assertEqual(score["total_score"], 0.0)
        self.assertEqual(len(actions_log), 20)
        for actions in actions_log:
            self.assertTrue(all(a.get("type") in ("IDLE", "CHARGE") for a in actions))

    def test_late_expiring_order_expires_safely(self) -> None:
        scenario = _scenario(
            "edge_late_expire",
            max_ticks=30,
            orders=[
                _order(
                    "O1",
                    900.0,
                    900.0,
                    deadline_tick=2,
                    expire_tick=4,
                )
            ],
        )
        env, _actions = _run_episode(
            scenario, draft=[{"drone_class": "SCOUT", "home_hub": "H1"}]
        )
        score = env.engine.get_score()
        self.assert_safe(score)
        self.assertEqual(score["stats"]["delivered_orders"], 0)
        self.assertEqual(env.engine._all_orders[0]["status"], "EXPIRED")
        self.assertEqual(score["total_score"], 0.0)

    def test_deterministic_repeated_edge_episode(self) -> None:
        scenario = _scenario(
            "edge_determinism",
            max_ticks=70,
            no_fly_zones=[
                {
                    "id": "NFZ1",
                    "x": 220.0,
                    "y": 100.0,
                    "radius": 55.0,
                    "warn_tick": 0,
                    "start_tick": 15,
                    "end_tick": 45,
                }
            ],
            orders=[_order("O1", 350.0, 100.0, deadline_tick=55, expire_tick=65)],
        )
        draft = [{"drone_class": "RUNNER", "home_hub": "H1"}]
        env_a, actions_a = _run_episode(scenario, draft=draft)
        env_b, actions_b = _run_episode(scenario, draft=draft)
        score_a = env_a.engine.get_score()
        score_b = env_b.engine.get_score()
        self.assertEqual(actions_a, actions_b)
        self.assertEqual(score_a, score_b)
        self.assert_safe(score_a)

    def test_runtime_no_scenario_json_reads_and_audit(self) -> None:
        audit = audit_runtime_dependencies("bot.py")
        self.assertTrue(audit["ok"], audit["violations"])
        checked = [str(path) for path in audit["checked_files"]]
        self.assertTrue(any(path.endswith("rl/recruiter.py") for path in checked))

        scenario = _scenario("edge_no_io", max_ticks=5)
        env = TrainingEnv(scenario)
        obs = env.reset()
        controller = SkyFleetController(env.init_config)

        def fail(*_args, **_kwargs):
            raise AssertionError("runtime controller attempted file/JSON read")

        with (
            mock.patch.object(builtins, "open", side_effect=fail),
            mock.patch.object(pathlib.Path, "open", side_effect=fail),
            mock.patch.object(pathlib.Path, "read_text", side_effect=fail),
            mock.patch.object(json, "load", side_effect=fail),
            mock.patch.object(json, "loads", side_effect=fail),
        ):
            draft = controller.select_fleet(env.init_config)
            self.assertIs(type(draft), list)
            actions = controller.decide(obs)
            self.assertIs(type(actions), list)
            self.assertTrue(actions)


if __name__ == "__main__":
    unittest.main()
