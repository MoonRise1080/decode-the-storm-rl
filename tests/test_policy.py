from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rl import controller as controller_module
from rl.candidates import CandidateGenerator, ReservationState, valid_mask
from rl.controller import SkyFleetController
from rl.env import TrainingEnv, list_public_scenario_paths, load_scenario
from rl.eval import audit_runtime_dependencies
from rl.features import (
    CANDIDATE_DIM,
    CANDIDATE_FEATURE_NAMES,
    CANDIDATE_V2_FEATURE_NAMES,
    DRONE_DIM,
    DRONE_FEATURE_NAMES,
    DRONE_V2_FEATURE_NAMES,
    FEATURE_SCHEMA,
    FEATURE_VERSION,
    GLOBAL_DIM,
    GLOBAL_FEATURE_NAMES,
    GLOBAL_V2_FEATURE_NAMES,
    HEAVY_ORDER_WEIGHT_THRESHOLD,
    DecisionFeatures,
    candidate_matches_task,
    coerce_mask,
    extract_candidate_features,
    extract_decision_features,
    extract_drone_features,
    extract_global_features,
)
from rl.forward_model import WorldPredictor
from rl.motion_planner import MotionPlanner
from rl.policy import (
    POLICY_ARCH,
    POLICY_FORMAT_VERSION,
    Policy,
    PolicyConfig,
    masked_argmax,
    masked_softmax,
)
from rl.scheduler import TaskScheduler
from rl.types import Candidate, TaskAssignment
from rl.weights import (
    load_python_module,
    load_weight_dict,
    save_weight_dict,
)


def _synthetic_state(scale: float = 1.0) -> dict:
    """Minimal state dict with geometry scaled by `scale` for invariance tests."""
    s = float(scale)
    return {
        "tick": 12,
        "max_ticks": 240,
        "map_size": 1000.0 * s,
        "wind": {"vx": 5.0, "vy": -2.0},
        "wind_forecast": [
            {"tick": 25, "vx": -3.0, "vy": 4.0},
            {"tick": 18, "vx": 1.0, "vy": 0.0},
        ],
        "storms": [
            {
                "id": "S1",
                "x": 500.0 * s,
                "y": 400.0 * s,
                "vx": 1.0,
                "vy": 0.0,
                "radius": 80.0 * s,
                "base_radius": 80.0 * s,
                "surge_status": "CALM",
                "target_radius": 80.0 * s,
            }
        ],
        "no_fly_zones": [
            {
                "id": "NFZ1",
                "x": 300.0 * s,
                "y": 600.0 * s,
                "radius": 50.0 * s,
                "warn_tick": 5,
                "start_tick": 20,
                "end_tick": 80,
                "status": "WARNING",
            }
        ],
        "hub_blackouts": [],
        "recon_zones": [
            {
                "id": "RZ1",
                "x": 700.0 * s,
                "y": 200.0 * s,
                "radius": 60.0 * s,
                "active_tick": 0,
                "expire_tick": 200,
                "scanned": False,
                "hidden_order_count": 5,
            }
        ],
        "hubs": [
            {
                "id": "H1",
                "name": "H1",
                "x": 150.0 * s,
                "y": 150.0 * s,
                "charge_pads": 2,
                "occupied_pads": 1,
                "waiting_orders": 3,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            }
        ],
        "drones": [
            {
                "id": "D01_R",
                "drone_class": "RUNNER",
                "x": 150.0 * s,
                "y": 150.0 * s,
                "battery": 80.0,
                "max_battery": 115.0,
                "max_speed": 32.0,
                "max_payload": 7.5,
                "sensor_radius": 100.0,
                "payload_weight": 0.0,
                "cargo": [],
                "status": "DOCKED",
                "crashed": False,
            }
        ],
        "orders": [
            {
                "id": "O1",
                "x": 400.0 * s,
                "y": 400.0 * s,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": 2.0,
                "priority": "URGENT",
                "spawn_tick": 0,
                "deadline_tick": 60,
                "expire_tick": 90,
                "base_reward": 120.0,
                "perishable": True,
                "decay_rate": 0.02,
                "first_loaded_tick": None,
                "status": "AVAILABLE",
                "assigned_drone": None,
            }
        ],
    }


def _feature_index(names: tuple[str, ...], name: str) -> int:
    return names.index(name)


class TestFeatures(unittest.TestCase):
    def test_dims_and_public_state_extraction(self) -> None:
        self.assertEqual(GLOBAL_DIM, len(GLOBAL_FEATURE_NAMES))
        self.assertEqual(DRONE_DIM, len(DRONE_FEATURE_NAMES))
        self.assertEqual(CANDIDATE_DIM, len(CANDIDATE_FEATURE_NAMES))
        self.assertEqual(FEATURE_VERSION, 3)
        self.assertEqual(FEATURE_SCHEMA, "v2")
        self.assertEqual(
            GLOBAL_FEATURE_NAMES[-len(GLOBAL_V2_FEATURE_NAMES):],
            GLOBAL_V2_FEATURE_NAMES,
        )
        self.assertEqual(
            DRONE_FEATURE_NAMES[-len(DRONE_V2_FEATURE_NAMES):],
            DRONE_V2_FEATURE_NAMES,
        )
        self.assertTrue(
            set(CANDIDATE_V2_FEATURE_NAMES).issubset(CANDIDATE_FEATURE_NAMES)
        )
        for path in list_public_scenario_paths():
            scenario = load_scenario(path)
            env = TrainingEnv(scenario)
            state = env.reset()
            pred = WorldPredictor(env.init_config, state)
            gen = CandidateGenerator()
            planner = MotionPlanner()
            scheduler = TaskScheduler()
            tasks = scheduler.schedule(state, pred, planner)
            tasks_by_drone = {t.drone_id: t for t in tasks}
            reservations = ReservationState()
            checked_candidates = 0
            for drone in state["drones"]:
                candidates = gen.generate(state, drone, pred, reservations)
                mask = valid_mask(candidates, reservations, state)
                decision = extract_decision_features(
                    state,
                    drone,
                    candidates,
                    mask,
                    tasks_by_drone.get(drone["id"]),
                )
                self.assertEqual(
                    decision.global_features.shape, (GLOBAL_DIM,)
                )
                self.assertEqual(
                    decision.drone_features.shape, (DRONE_DIM,)
                )
                self.assertEqual(
                    decision.candidate_features.shape,
                    (len(candidates), CANDIDATE_DIM),
                )
                self.assertEqual(decision.mask.shape, (len(candidates),))
                self.assertEqual(decision.mask.dtype, bool)
                for arr in (
                    decision.global_features,
                    decision.drone_features,
                    decision.candidate_features,
                ):
                    self.assertEqual(arr.dtype, np.float32)
                    self.assertTrue(bool(np.all(np.isfinite(arr))))
                    self.assertLessEqual(float(np.max(np.abs(arr))), 2.0)
                checked_candidates += len(candidates)
            self.assertGreater(checked_candidates, 0)

    def test_deterministic_extraction_and_mask_semantics(self) -> None:
        env = TrainingEnv(load_scenario(list_public_scenario_paths()[0]))
        state = env.reset()
        pred = WorldPredictor(env.init_config, state)
        drone = state["drones"][0]
        candidates = CandidateGenerator().generate(state, drone, pred)
        task = TaskScheduler().schedule(state, pred, MotionPlanner())[0]
        kwargs = dict(state=state, drone=drone, candidates=candidates)
        first = extract_decision_features(**kwargs, mask=None, task=task)
        second = extract_decision_features(**kwargs, mask=None, task=task)
        for arr1, arr2 in (
            (first.global_features, second.global_features),
            (first.drone_features, second.drone_features),
            (first.candidate_features, second.candidate_features),
            (first.mask, second.mask),
        ):
            self.assertTrue(np.array_equal(arr1, arr2))
        self.assertTrue(bool(np.all(first.mask)))
        self.assertEqual(
            first.global_features.shape,
            extract_global_features(state).shape,
        )
        self.assertEqual(
            first.drone_features.shape,
            extract_drone_features(state, drone).shape,
        )

        mask = [i % 2 == 0 for i in range(len(candidates))]
        coerced = coerce_mask(mask, len(candidates))
        self.assertEqual(coerced.dtype, bool)
        self.assertEqual(coerced.tolist(), mask)
        with self.assertRaises(ValueError):
            coerce_mask([True], len(candidates))

        empty = extract_decision_features(state, drone, [], mask=None)
        self.assertEqual(empty.candidate_features.shape, (0, CANDIDATE_DIM))
        self.assertEqual(empty.mask.shape, (0,))
        self.assertEqual(empty.global_features.shape, (GLOBAL_DIM,))
        self.assertEqual(empty.drone_features.shape, (DRONE_DIM,))

    def test_scale_invariance_and_fixed_dimensions(self) -> None:
        base_state = _synthetic_state(1.0)
        base_global = extract_global_features(base_state)
        base_drone = extract_drone_features(
            base_state, base_state["drones"][0]
        )
        for scale in (0.5, 2.0):
            scaled = _synthetic_state(scale)
            scaled_global = extract_global_features(scaled)
            scaled_drone = extract_drone_features(
                scaled, scaled["drones"][0]
            )
            self.assertEqual(scaled_global.shape, (GLOBAL_DIM,))
            self.assertEqual(scaled_drone.shape, (DRONE_DIM,))
            self.assertTrue(
                np.allclose(base_global, scaled_global, atol=1e-5),
                np.max(np.abs(base_global - scaled_global)),
            )
            self.assertTrue(
                np.allclose(base_drone, scaled_drone, atol=1e-5),
                np.max(np.abs(base_drone - scaled_drone)),
            )
        # Adding many orders keeps fixed feature dimension and bounded values.
        extra = dict(base_state)
        orders = list(base_state["orders"])
        for i in range(25):
            cloned = dict(base_state["orders"][0])
            cloned["id"] = f"O_extra_{i}"
            orders.append(cloned)
        extra["orders"] = orders
        extra_global = extract_global_features(extra)
        self.assertEqual(extra_global.shape, (GLOBAL_DIM,))
        self.assertTrue(bool(np.all(np.isfinite(extra_global))))
        self.assertLessEqual(float(np.max(np.abs(extra_global))), 2.0)

    def test_task_context_features_and_matching(self) -> None:
        state = _synthetic_state()
        drone = state["drones"][0]
        candidate = Candidate(
            candidate_id="D01_R:pickup:H1",
            drone_id="D01_R",
            kind="pickup",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 150.0,
                "y": 150.0,
            },
            target_order_ids=["O1"],
            target_hub_id="H1",
            target_point=(150.0, 150.0),
            valid=True,
            estimated_value=0.5,
            eta_ticks=4,
            metadata={
                "dist": 0.0,
                "at_hub": True,
                "batch_size": 1,
                "batch_weight": 2.0,
                "predicted_drain": 0.0,
                "predicted_battery": 80.0,
                "nfz_hit": False,
                "storm_hit": False,
                "crashed": False,
            },
        )
        without_task = extract_candidate_features(state, drone, candidate, None)
        task_start = _feature_index(CANDIDATE_FEATURE_NAMES, "task_present")
        self.assertTrue(
            bool(np.all(without_task[task_start:] == 0.0))
        )
        task = TaskAssignment(
            drone_id="D01_R",
            kind="pickup",
            order_ids=["O1"],
            hub_id="H1",
            point=(150.0, 150.0),
            priority=0.8,
            sequence=2,
            metadata={"eta_ticks": 5},
        )
        with_task = extract_candidate_features(state, drone, candidate, task)
        present = with_task[
            _feature_index(CANDIDATE_FEATURE_NAMES, "task_present")
        ]
        matched = with_task[
            _feature_index(CANDIDATE_FEATURE_NAMES, "task_match")
        ]
        self.assertAlmostEqual(float(present), 1.0)
        self.assertAlmostEqual(float(matched), 1.0)
        self.assertAlmostEqual(
            float(
                with_task[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "task_kind_pickup"
                    )
                ]
            ),
            1.0,
        )
        self.assertAlmostEqual(
            float(
                with_task[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "task_priority_sat"
                    )
                ]
            ),
            float(np.tanh(0.8)),
            places=6,
        )
        self.assertAlmostEqual(
            float(
                with_task[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "task_eta_frac"
                    )
                ]
            ),
            5.0 / 240.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(
                with_task[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "task_sequence_frac"
                    )
                ]
            ),
            2.0 / 14.0,
            places=6,
        )
        self.assertTrue(candidate_matches_task(candidate, task))
        other = Candidate(
            candidate_id="D01_R:charge:H1",
            drone_id="D01_R",
            kind="charge",
            action={
                "type": "CHARGE",
                "drone_id": "D01_R",
                "hub_id": "H1",
            },
            target_hub_id="H1",
        )
        self.assertFalse(candidate_matches_task(other, task))
        other_features = extract_candidate_features(state, drone, other, task)
        self.assertAlmostEqual(
            float(
                other_features[
                    _feature_index(CANDIDATE_FEATURE_NAMES, "task_match")
                ]
            ),
            0.0,
        )
        self.assertAlmostEqual(
            float(
                other_features[
                    _feature_index(CANDIDATE_FEATURE_NAMES, "task_present")
                ]
            ),
            1.0,
        )

    def test_v2_storm_surge_reserve_and_nfz_features(self) -> None:
        state = _synthetic_state()
        state["storms"] = [
            {
                "id": "S1",
                "x": 500.0,
                "y": 500.0,
                "vx": 1.0,
                "vy": 0.0,
                "radius": 50.0,
                "base_radius": 50.0,
                "surge_status": "WARNING",
                "target_radius": 120.0,
            }
        ]
        state["no_fly_zones"] = []
        state["hubs"] = [
            {
                "id": "H1",
                "name": "H1",
                "x": 150.0,
                "y": 150.0,
                "charge_pads": 2,
                "occupied_pads": 0,
                "waiting_orders": 2,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            },
            {
                "id": "H2",
                "name": "H2",
                "x": 170.0,
                "y": 160.0,
                "charge_pads": 2,
                "occupied_pads": 0,
                "waiting_orders": 0,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            },
        ]
        state["drones"][0]["x"] = 100.0
        state["drones"][0]["y"] = 500.0
        state["drones"][0]["battery"] = 80.0
        drone = state["drones"][0]
        candidate = Candidate(
            candidate_id="D01_R:move:surge",
            drone_id="D01_R",
            kind="deliver",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 500.0,
                "y": 610.0,
            },
            target_point=(500.0, 610.0),
            eta_ticks=16,
            valid=True,
            metadata={"predicted_drain": 30.0, "predicted_battery": 50.0},
        )
        c_feat = extract_candidate_features(state, drone, candidate)
        def c_val(name: str) -> float:
            return float(c_feat[_feature_index(CANDIDATE_FEATURE_NAMES, name)])

        self.assertEqual(c_val("target_in_storm"), 0.0)
        self.assertEqual(c_val("target_in_surge_envelope"), 1.0)
        self.assertEqual(c_val("route_storm_crossing"), 0.0)
        self.assertEqual(c_val("route_surge_crossing"), 1.0)
        self.assertGreater(c_val("route_surge_exposure_frac"), 0.0)
        self.assertLess(c_val("route_storm_clearance_frac"), 1.0)
        self.assertLess(c_val("route_surge_clearance_frac"), 1.0)
        self.assertTrue(0.0 <= c_val("reserve_margin_ratio") <= 2.0)
        self.assertTrue(0.0 <= c_val("route_energy_ratio") <= 1.0)

        # Storm directly over a hub -> no safe hubs, drone in surge envelope.
        state["storms"][0]["x"] = 150.0
        state["storms"][0]["y"] = 150.0
        state["storms"][0]["radius"] = 80.0
        state["storms"][0]["base_radius"] = 80.0
        state["storms"][0]["target_radius"] = 80.0
        g = extract_global_features(state)
        d = extract_drone_features(state, drone)
        def g_val(name: str) -> float:
            return float(g[_feature_index(GLOBAL_FEATURE_NAMES, name)])
        def d_val(name: str) -> float:
            return float(d[_feature_index(DRONE_FEATURE_NAMES, name)])

        self.assertEqual(g_val("storm_covering_hub_frac"), 1.0)
        self.assertEqual(g_val("storm_surge_covering_hub_frac"), 1.0)
        self.assertEqual(g_val("safe_hub_count_frac"), 0.0)
        self.assertEqual(g_val("storm_surge_growth_frac"), 0.0)
        self.assertEqual(d_val("in_surge_envelope"), 0.0)

        # Point inside hub while hub is inside storm envelope.
        state["drones"][0]["x"] = 150.0
        state["drones"][0]["y"] = 150.0
        d_inside = extract_drone_features(state, state["drones"][0])
        self.assertEqual(
            float(
                d_inside[_feature_index(DRONE_FEATURE_NAMES, "in_surge_envelope")]
            ),
            1.0,
        )

        # Safe alternate pads: two hubs far away become safe/reachable.
        state["hubs"] = [
            {
                "id": "H1",
                "name": "H1",
                "x": 120.0,
                "y": 500.0,
                "charge_pads": 1,
                "occupied_pads": 0,
                "waiting_orders": 1,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            },
            {
                "id": "H2",
                "name": "H2",
                "x": 130.0,
                "y": 520.0,
                "charge_pads": 1,
                "occupied_pads": 0,
                "waiting_orders": 0,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            },
        ]
        state["drones"][0]["x"] = 100.0
        state["drones"][0]["y"] = 500.0
        state["drones"][0]["battery"] = 80.0
        d_safe = extract_drone_features(state, state["drones"][0])
        self.assertGreater(
            float(
                d_safe[_feature_index(DRONE_FEATURE_NAMES, "safe_hub_count_frac")]
            ),
            0.0,
        )
        self.assertEqual(
            float(
                d_safe[_feature_index(DRONE_FEATURE_NAMES, "safe_hub_reachable")]
            ),
            1.0,
        )
        self.assertEqual(
            float(
                d_safe[
                    _feature_index(
                        DRONE_FEATURE_NAMES, "alternate_safe_hub_reachable"
                    )
                ]
            ),
            1.0,
        )

        # Active vs warning NFZ route signals + route metadata hooks.
        state["no_fly_zones"] = [
            {
                "id": "NFZ1",
                "x": 300.0,
                "y": 500.0,
                "radius": 50.0,
                "warn_tick": 5,
                "start_tick": 20,
                "end_tick": 80,
                "status": "ACTIVE",
            }
        ]
        nfz_candidate = Candidate(
            candidate_id="D01_R:deliver:nfz",
            drone_id="D01_R",
            kind="deliver",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 500.0,
                "y": 500.0,
            },
            target_point=(500.0, 500.0),
            eta_ticks=20,
            valid=True,
            metadata={
                "route_progress_frac": 0.4,
                "nfz_detour_active": True,
                "nfz_tangent_side": -1.0,
                "route_forward_progress_frac": 0.25,
            },
        )
        nfz_feat = extract_candidate_features(state, drone, nfz_candidate)
        def nfz_val(name: str) -> float:
            return float(nfz_feat[_feature_index(CANDIDATE_FEATURE_NAMES, name)])

        self.assertEqual(nfz_val("route_nfz_blocked"), 1.0)
        self.assertEqual(nfz_val("route_active_nfz_blocked"), 1.0)
        self.assertEqual(nfz_val("route_warning_nfz_blocked"), 0.0)
        self.assertAlmostEqual(nfz_val("route_progress_frac"), 0.4, places=6)
        self.assertEqual(nfz_val("nfz_detour_active"), 1.0)
        self.assertEqual(nfz_val("nfz_tangent_side"), -1.0)
        self.assertAlmostEqual(
            nfz_val("route_forward_progress_frac"), 0.25, places=6
        )
        state["no_fly_zones"][0]["status"] = "WARNING"
        state["no_fly_zones"][0]["start_tick"] = 30
        warning_feat = extract_candidate_features(state, drone, nfz_candidate)
        self.assertEqual(
            float(
                warning_feat[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "route_warning_nfz_blocked"
                    )
                ]
            ),
            1.0,
        )
        self.assertEqual(
            float(
                warning_feat[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES, "route_active_nfz_blocked"
                    )
                ]
            ),
            0.0,
        )
        self.assertGreater(
            float(
                warning_feat[
                    _feature_index(
                        CANDIDATE_FEATURE_NAMES,
                        "crossed_nfz_time_to_activation_frac",
                    )
                ]
            ),
            0.0,
        )

    def test_v2_payload_heavy_and_recon_post_scan_features(self) -> None:
        state = _synthetic_state()
        state["storms"] = []
        state["no_fly_zones"] = []
        state["hubs"] = [
            {
                "id": "H1",
                "name": "H1",
                "x": 150.0,
                "y": 150.0,
                "charge_pads": 2,
                "occupied_pads": 0,
                "waiting_orders": 2,
                "power_status": "ONLINE",
                "blackout_in": None,
                "blackout_end": None,
            }
        ]
        state["orders"][0]["status"] = "AVAILABLE"
        state["orders"][0]["weight"] = 10.0
        state["recon_zones"][0]["active_tick"] = 0
        scout = state["drones"][0]
        heavy = dict(scout)
        heavy["id"] = "D02_H"
        heavy["drone_class"] = "HEAVY"
        heavy["max_payload"] = 16.0
        heavy["max_battery"] = 155.0
        heavy["battery"] = 150.0
        heavy["x"] = 150.0
        heavy["y"] = 150.0
        heavy["payload_weight"] = 0.0
        heavy["status"] = "DOCKED"
        scout["x"] = 150.0
        scout["y"] = 150.0
        scout["battery"] = 80.0
        scout["max_battery"] = 85.0
        scout["max_payload"] = 4.0
        scout["payload_weight"] = 0.0
        scout["status"] = "DOCKED"
        state["drones"] = [scout, heavy]
        self.assertGreater(HEAVY_ORDER_WEIGHT_THRESHOLD, 4.0)

        load_candidate = Candidate(
            candidate_id="load:heavy",
            drone_id="D01_R",
            kind="load",
            action={
                "type": "LOAD",
                "drone_id": "D01_R",
                "hub_id": "H1",
                "order_ids": ["O1"],
            },
            target_order_ids=["O1"],
            target_hub_id="H1",
            target_point=(150.0, 150.0),
            valid=True,
            metadata={
                "at_hub": True,
                "batch_size": 1,
                "batch_weight": 10.0,
                "predicted_drain": 0.0,
                "predicted_battery": 80.0,
            },
        )
        scout_feat = extract_candidate_features(state, scout, load_candidate)
        heavy_cand = Candidate(**{**load_candidate.__dict__, "candidate_id": "load:heavy2", "drone_id": "D02_H"})
        heavy_feat = extract_candidate_features(state, heavy, heavy_cand)
        def val(arr: np.ndarray, name: str) -> float:
            return float(arr[_feature_index(CANDIDATE_FEATURE_NAMES, name)])

        self.assertEqual(val(scout_feat, "batch_is_heavy"), 1.0)
        self.assertEqual(val(scout_feat, "batch_feasible_payload"), 0.0)
        self.assertEqual(val(scout_feat, "heavy_delegation_needed"), 1.0)
        self.assertEqual(val(scout_feat, "heavy_role_match"), 0.0)
        self.assertEqual(val(heavy_feat, "batch_feasible_payload"), 1.0)
        self.assertEqual(val(heavy_feat, "heavy_role_match"), 1.0)
        self.assertEqual(val(heavy_feat, "heavy_delegation_needed"), 0.0)
        self.assertGreater(val(heavy_feat, "batch_remaining_fill_ratio"), 0.0)
        heavy_d = extract_drone_features(state, heavy)
        self.assertEqual(
            float(
                heavy_d[
                    _feature_index(DRONE_FEATURE_NAMES, "fits_heavy_order")
                ]
            ),
            1.0,
        )
        self.assertEqual(
            float(
                heavy_d[
                    _feature_index(DRONE_FEATURE_NAMES, "heavy_order_capable")
                ]
            ),
            1.0,
        )
        self.assertEqual(
            float(
                heavy_d[
                    _feature_index(DRONE_FEATURE_NAMES, "can_load_available_order")
                ]
            ),
            1.0,
        )

        scan_candidate = Candidate(
            candidate_id="D01_R:scan:RZ1",
            drone_id="D01_R",
            kind="scan",
            action={
                "type": "MOVE",
                "drone_id": "D01_R",
                "x": 300.0,
                "y": 150.0,
            },
            target_point=(300.0, 150.0),
            eta_ticks=4,
            valid=True,
            metadata={
                "zone_id": "RZ1",
                "dist": 150.0,
                "sensor_radius": 100.0,
                "hidden_order_count": 5,
            },
        )
        scan_feat = extract_candidate_features(state, scout, scan_candidate)
        self.assertEqual(val(scan_feat, "post_scan_pickup_feasible"), 1.0)
        self.assertGreater(val(scan_feat, "post_scan_pickup_fit_frac"), 0.0)
        low_battery_scout = dict(scout)
        low_battery_scout["battery"] = 1.0
        low_feat = extract_candidate_features(
            state, low_battery_scout, scan_candidate
        )
        self.assertEqual(val(low_feat, "post_scan_pickup_feasible"), 0.0)

    def test_heuristic_score_feature_populated(self) -> None:
        state = _synthetic_state()
        drone = state["drones"][0]
        candidate = Candidate(
            candidate_id="D01_R:idle:",
            drone_id="D01_R",
            kind="idle",
            action={"type": "IDLE", "drone_id": "D01_R"},
        )
        score_idx = _feature_index(
            CANDIDATE_FEATURE_NAMES, "heuristic_score_sat"
        )
        baseline = extract_candidate_features(state, drone, candidate, None)
        self.assertAlmostEqual(float(baseline[score_idx]), 0.0, places=6)
        candidate.score = 0.75
        populated = extract_candidate_features(state, drone, candidate, None)
        self.assertAlmostEqual(
            float(populated[score_idx]), float(np.tanh(0.75)), places=6
        )
        candidate.score = 50.0
        saturated = extract_candidate_features(state, drone, candidate, None)
        self.assertAlmostEqual(float(saturated[score_idx]), 1.0, places=6)
        candidate.score = -50.0
        negative = extract_candidate_features(state, drone, candidate, None)
        self.assertAlmostEqual(float(negative[score_idx]), -1.0, places=6)


class TestPolicyMasksAndNetwork(unittest.TestCase):
    def test_masked_softmax_and_argmax(self) -> None:
        logits = np.array([1.0, 7.0, 3.0, -2.0, 3.0], dtype=np.float32)
        mask = np.array([True, False, True, False, True], dtype=bool)
        probs = masked_softmax(logits, mask)
        self.assertAlmostEqual(float(probs[1]), 0.0)
        self.assertAlmostEqual(float(probs[3]), 0.0)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)
        self.assertTrue(bool(np.all(probs >= 0.0)))
        self.assertEqual(masked_argmax(logits, mask), 2)
        self.assertEqual(
            masked_argmax(np.array([1.0, 5.0, 5.0]), [True, False, True]),
            2,
        )
        self.assertEqual(
            masked_argmax(np.array([2.0, 2.0, 1.0]), [True, True, True]), 0
        )
        all_masked = masked_softmax(logits, [False] * 5)
        self.assertTrue(bool(np.all(all_masked == 0.0)))
        self.assertIsNone(masked_argmax(logits, [False] * 5))
        empty = masked_softmax(np.zeros(0), [])
        self.assertEqual(empty.shape, (0,))
        self.assertIsNone(masked_argmax(np.zeros(0), []))
        with self.assertRaises(ValueError):
            masked_softmax(logits, [True, False])

    def test_random_policy_shapes_determinism_and_validation(self) -> None:
        config = PolicyConfig(
            global_hidden=16,
            trunk_hidden=12,
            value_hidden=8,
            activation="tanh",
        )
        policy = Policy.random_init(config, seed=42)
        same = Policy.random_init(config, seed=42)
        different = Policy.random_init(config, seed=43)
        for key, arr in policy.to_weight_dict().items():
            self.assertTrue(np.array_equal(arr, same.weights[key]))
        self.assertTrue(
            any(
                not np.array_equal(arr, different.weights[key])
                for key, arr in policy.to_weight_dict().items()
            )
        )
        relu_policy = Policy.random_init(
            PolicyConfig(
                global_hidden=8,
                trunk_hidden=8,
                value_hidden=4,
                activation="relu",
            ),
            seed=0,
        )
        rng = np.random.default_rng(7)
        global_features = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
        drone_features = rng.standard_normal(DRONE_DIM).astype(np.float32)
        for count in (1, 2, 7, 20):
            candidate_features = rng.standard_normal(
                (count, CANDIDATE_DIM)
            ).astype(np.float32)
            out = policy.forward(
                global_features, drone_features, candidate_features
            )
            self.assertEqual(out["global_embedding"].shape, (16,))
            self.assertEqual(out["logits"].shape, (count,))
            self.assertTrue(bool(np.all(np.isfinite(out["logits"]))))
            self.assertIsInstance(out["value"], float)
            self.assertTrue(np.isfinite(out["value"]))
            again = policy.forward(
                global_features, drone_features, candidate_features
            )
            self.assertTrue(
                np.array_equal(out["logits"], again["logits"])
            )
            self.assertEqual(out["value"], again["value"])
            self.assertEqual(
                policy.value(global_features), out["value"]
            )
            relu_logits = relu_policy.candidate_logits(
                global_features, drone_features, candidate_features
            )
            self.assertEqual(relu_logits.shape, (count,))
        empty_logits = policy.candidate_logits(
            global_features,
            drone_features,
            np.zeros((0, CANDIDATE_DIM), dtype=np.float32),
        )
        self.assertEqual(empty_logits.shape, (0,))
        with self.assertRaises(ValueError):
            policy.encode_global(np.zeros(GLOBAL_DIM - 1, dtype=np.float32))
        with self.assertRaises(ValueError):
            policy.candidate_logits(
                global_features,
                np.zeros(DRONE_DIM - 1, dtype=np.float32),
                np.zeros((1, CANDIDATE_DIM), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            policy.candidate_logits(
                global_features,
                drone_features,
                np.zeros((1, CANDIDATE_DIM - 1), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            PolicyConfig(activation="gelu")
        with self.assertRaises(ValueError):
            PolicyConfig(global_hidden=0)
        bad_weights = policy.to_weight_dict()
        bad_weights.pop("actor_b")
        with self.assertRaises(ValueError):
            Policy(bad_weights, config)
        bad_weights = policy.to_weight_dict()
        bad_weights["actor_b"] = np.zeros((2,), dtype=np.float32)
        with self.assertRaises(ValueError):
            Policy(bad_weights, config)

    def test_policy_selection_respects_mask(self) -> None:
        policy = Policy.random_init(
            PolicyConfig(global_hidden=16, trunk_hidden=12, value_hidden=8),
            seed=5,
        )
        rng = np.random.default_rng(11)
        global_features = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
        drone_features = rng.standard_normal(DRONE_DIM).astype(np.float32)
        candidate_features = rng.standard_normal(
            (9, CANDIDATE_DIM)
        ).astype(np.float32)
        logits = policy.candidate_logits(
            global_features, drone_features, candidate_features
        )
        top_idx = int(np.argmax(logits))
        mask = np.ones(9, dtype=bool)
        mask[top_idx] = False
        mask[1] = False
        selected = policy.select_candidate(
            global_features, drone_features, candidate_features, mask
        )
        expected = masked_argmax(logits, mask)
        self.assertEqual(selected, expected)
        self.assertNotEqual(selected, top_idx)
        self.assertNotEqual(selected, 1)
        self.assertTrue(bool(mask[selected]))
        probs = masked_softmax(logits, mask)
        self.assertEqual(float(probs[top_idx]), 0.0)
        self.assertEqual(float(probs[1]), 0.0)
        picks = set()
        for seed in range(40):
            pick = policy.select_candidate(
                global_features,
                drone_features,
                candidate_features,
                mask,
                deterministic=False,
                rng=seed,
            )
            self.assertIsNotNone(pick)
            self.assertTrue(mask[pick])
            picks.add(pick)
        self.assertGreaterEqual(len(picks), 1)
        with self.assertRaises(ValueError):
            policy.select_candidate(
                global_features,
                drone_features,
                candidate_features,
                mask,
                deterministic=False,
                rng=None,
            )
        all_masked = np.zeros(9, dtype=bool)
        self.assertIsNone(
            policy.select_candidate(
                global_features,
                drone_features,
                candidate_features,
                all_masked,
            )
        )
        decision = DecisionFeatures(
            global_features=global_features,
            drone_features=drone_features,
            candidate_features=candidate_features,
            mask=mask,
        )
        self.assertEqual(policy.select_from_decision(decision), expected)

    def test_public_mid_episode_decisions(self) -> None:
        policy = Policy.random_init(seed=9)
        missing_policy = (
            Path(__file__).resolve().parent / "missing_policy_weights.npz"
        )
        for path in list_public_scenario_paths()[:2]:
            scenario = load_scenario(path)
            env = TrainingEnv(scenario)
            state = env.reset()
            with mock.patch.object(
                controller_module, "DEFAULT_POLICY_PATH", missing_policy
            ):
                controller = SkyFleetController(env.init_config)
            for _ in range(25):
                actions = controller.decide(state)
                state, _info = env.step(actions)
            pred = WorldPredictor(env.init_config, state)
            tasks = TaskScheduler().schedule(state, pred, MotionPlanner())
            tasks_by_drone = {t.drone_id: t for t in tasks}
            gen = CandidateGenerator()
            reservations = ReservationState()
            saw_nonempty = False
            for drone in state["drones"]:
                if drone.get("crashed", False):
                    continue
                candidates = gen.generate(state, drone, pred, reservations)
                if not candidates:
                    continue
                mask = valid_mask(candidates, reservations, state)
                decision = extract_decision_features(
                    state,
                    drone,
                    candidates,
                    mask,
                    tasks_by_drone.get(drone["id"]),
                )
                idx = policy.select_from_decision(decision)
                self.assertIsNotNone(idx)
                self.assertTrue(decision.mask[idx])
                out = policy.forward_decision(decision)
                self.assertEqual(out["logits"].shape, (len(candidates),))
                self.assertTrue(np.isfinite(out["value"]))
                saw_nonempty = True
            self.assertTrue(saw_nonempty)


class TestPolicyWeights(unittest.TestCase):
    def test_npz_and_python_round_trip(self) -> None:
        policy = Policy.random_init(
            PolicyConfig(global_hidden=16, trunk_hidden=12, value_hidden=8),
            seed=3,
        )
        rng = np.random.default_rng(12)
        global_features = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
        drone_features = rng.standard_normal(DRONE_DIM).astype(np.float32)
        candidate_features = rng.standard_normal(
            (5, CANDIDATE_DIM)
        ).astype(np.float32)
        reference = policy.forward(
            global_features, drone_features, candidate_features
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz_path = root / "weights" / "policy.npz"
            policy.save(npz_path, {"training_note": "unit-test"})
            self.assertTrue(npz_path.is_file())
            with np.load(npz_path, allow_pickle=False) as raw:
                metadata = json.loads(str(raw["metadata_json"].item()))
                self.assertIn("global_w", raw.files)
                for key in raw.files:
                    self.assertNotEqual(raw[key].dtype, object)
            self.assertEqual(metadata["format_version"], POLICY_FORMAT_VERSION)
            self.assertEqual(metadata["arch"], POLICY_ARCH)
            self.assertEqual(metadata["feature_version"], FEATURE_VERSION)
            self.assertEqual(metadata["feature_schema"], FEATURE_SCHEMA)
            self.assertEqual(metadata["global_dim"], GLOBAL_DIM)
            self.assertEqual(metadata["drone_dim"], DRONE_DIM)
            self.assertEqual(metadata["candidate_dim"], CANDIDATE_DIM)
            self.assertEqual(metadata["global_hidden"], 16)
            self.assertEqual(metadata["trunk_hidden"], 12)
            self.assertEqual(metadata["value_hidden"], 8)
            self.assertEqual(metadata["activation"], "tanh")
            self.assertEqual(metadata["training_note"], "unit-test")

            weights, loaded_meta = load_weight_dict(npz_path)
            self.assertEqual(loaded_meta, metadata)
            for key, arr in policy.to_weight_dict().items():
                self.assertEqual(weights[key].dtype, np.float32)
                self.assertTrue(np.array_equal(weights[key], arr))
            restored = Policy.load(npz_path)
            out = restored.forward(
                global_features, drone_features, candidate_features
            )
            self.assertTrue(
                np.array_equal(out["logits"], reference["logits"])
            )
            self.assertEqual(out["value"], reference["value"])
            self.assertTrue(
                np.array_equal(
                    out["global_embedding"], reference["global_embedding"]
                )
            )

            py_path = root / "generated_policy.py"
            policy.export_python(py_path, {"training_note": "unit-test"})
            self.assertTrue(py_path.is_file())
            text = py_path.read_text(encoding="utf-8")
            compile(text, str(py_path), "exec")
            self.assertIn("POLICY_METADATA", text)
            self.assertIn("WEIGHTS", text)
            self.assertNotIn("import pickle", text)
            self.assertNotIn("np.load", text)
            py_weights, py_meta = load_python_module(py_path)
            self.assertEqual(py_meta["format_version"], POLICY_FORMAT_VERSION)
            for key, arr in policy.to_weight_dict().items():
                self.assertTrue(np.array_equal(py_weights[key], arr))
            py_policy = Policy.load(py_path)
            py_out = py_policy.forward(
                global_features, drone_features, candidate_features
            )
            self.assertTrue(
                np.array_equal(py_out["logits"], reference["logits"])
            )
            self.assertEqual(py_out["value"], reference["value"])

    def test_incompatible_metadata_and_missing_files_rejected(self) -> None:
        policy = Policy.random_init(
            PolicyConfig(global_hidden=8, trunk_hidden=8, value_hidden=4),
            seed=1,
        )
        weights = policy.to_weight_dict()
        good_meta = policy.metadata()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_path = root / "bad_version.npz"
            bad_meta = dict(good_meta, format_version=99)
            np.savez(
                bad_path,
                metadata_json=np.array(json.dumps(bad_meta)),
                **weights,
            )
            with self.assertRaises(ValueError) as ctx:
                load_weight_dict(bad_path)
            self.assertIn("format_version", str(ctx.exception))
            bad_arch_path = root / "bad_arch.npz"
            bad_meta = dict(good_meta, arch="other_arch")
            np.savez(
                bad_arch_path,
                metadata_json=np.array(json.dumps(bad_meta)),
                **weights,
            )
            with self.assertRaises(ValueError):
                load_weight_dict(bad_arch_path)
            missing_meta_path = root / "no_meta.npz"
            np.savez(missing_meta_path, **weights)
            with self.assertRaises(ValueError):
                load_weight_dict(missing_meta_path)
            with self.assertRaises(FileNotFoundError):
                load_weight_dict(root / "does_not_exist.npz")
            with self.assertRaises(FileNotFoundError):
                load_python_module(root / "does_not_exist.py")
            bad_feature = dict(good_meta, feature_version=FEATURE_VERSION + 1)
            with self.assertRaises(ValueError):
                Policy.from_weight_dict(weights, bad_feature)
            bad_dims = dict(good_meta, candidate_dim=CANDIDATE_DIM + 1)
            with self.assertRaises(ValueError):
                Policy.from_weight_dict(weights, bad_dims)
            wrong_hidden = dict(good_meta, global_hidden=16)
            with self.assertRaises(ValueError):
                Policy.from_weight_dict(weights, wrong_hidden)
            bad_schema = dict(good_meta, feature_schema="v1")
            with self.assertRaises(ValueError) as ctx:
                Policy.from_weight_dict(weights, bad_schema)
            self.assertIn("feature_schema", str(ctx.exception))
            with self.assertRaises(ValueError):
                save_weight_dict(
                    root / "invalid.npz", weights, dict(good_meta, arch="x")
                )

    def test_archived_v1_weights_rejected_safely(self) -> None:
        archive = (
            Path(__file__).resolve().parents[1]
            / "rl"
            / "weights"
            / "archive"
            / "v1_policy.npz"
        )
        self.assertTrue(archive.is_file())
        v1_weights, v1_meta = load_weight_dict(archive)
        self.assertEqual(v1_meta["feature_version"], 2)
        self.assertEqual(v1_meta["format_version"], POLICY_FORMAT_VERSION)
        self.assertTrue(v1_weights)
        with self.assertRaises(ValueError) as ctx:
            Policy.load(archive)
        self.assertIn("feature_version", str(ctx.exception))
        # Controller loads the incompatible archive safely -> heuristic fallback.
        scenario = load_scenario(list_public_scenario_paths()[0])
        env = TrainingEnv(scenario)
        obs = env.reset()
        ctrl = SkyFleetController(env.init_config, policy_path=archive)
        self.assertIsNone(ctrl.policy)
        self.assertIsNotNone(ctrl.policy_error)
        self.assertIn("feature_version", ctrl.policy_error)
        actions = ctrl.decide(obs)
        self.assertIsInstance(actions, list)
        self.assertTrue(actions)

    def test_runtime_dependencies_and_latency(self) -> None:
        for path in ("rl/policy.py", "rl/features.py", "rl/weights/__init__.py"):
            audit = audit_runtime_dependencies(path)
            self.assertTrue(audit["ok"], (path, audit["violations"]))

        policy = Policy.random_init(seed=0)
        rng = np.random.default_rng(4)
        decision = DecisionFeatures(
            global_features=rng.standard_normal(GLOBAL_DIM).astype(np.float32),
            drone_features=rng.standard_normal(DRONE_DIM).astype(np.float32),
            candidate_features=rng.standard_normal(
                (14, CANDIDATE_DIM)
            ).astype(np.float32),
            mask=np.ones(14, dtype=bool),
        )
        for _ in range(10):
            policy.forward_decision(decision)
        iterations = 300
        start = time.process_time()
        for _ in range(iterations):
            policy.forward_decision(decision)
        elapsed_ms = (time.process_time() - start) * 1000.0
        avg_ms = elapsed_ms / iterations
        # Comfortably inside 125 ms/tick average even with 14 drones.
        self.assertLess(avg_ms, 5.0)
        self.assertLess(avg_ms * 14.0, 125.0)


if __name__ == "__main__":
    unittest.main()
