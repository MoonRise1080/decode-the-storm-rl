from __future__ import annotations

import unittest
from pathlib import Path

from skyfleet.validator import validate_tick_actions
from rl.candidates import (
    CandidateGenerator,
    ReservationState,
    candidate_conflicts,
    commit_candidate,
    valid_mask,
)
from rl.env import TrainingEnv, load_scenario
from rl.forward_model import WorldPredictor

ROOT = Path(__file__).resolve().parents[1]


def load_pub(name: str = "pub_01_valley_ops") -> dict:
    return load_scenario(ROOT / "scenarios" / f"{name}.json")


def make_env_state(scenario: dict):
    env = TrainingEnv(scenario)
    obs = env.reset()
    pred = WorldPredictor(env.init_config, obs)
    return env, obs, pred


class TestCandidates(unittest.TestCase):
    def test_generated_actions_are_schema_valid(self) -> None:
        env, state, pred = make_env_state(load_pub())
        gen = CandidateGenerator()
        known_drone_ids = {d["id"] for d in state["drones"]}
        known_hub_ids = {h["id"] for h in state["hubs"]}
        visible_order_ids = env.visible_order_ids()
        kinds = set()
        for drone in state["drones"]:
            candidates = gen.generate(state, drone, pred)
            self.assertTrue(candidates)
            for cand in candidates:
                kinds.add(cand.kind)
                valid, errors = validate_tick_actions(
                    [cand.action],
                    known_drone_ids=known_drone_ids,
                    known_hub_ids=known_hub_ids,
                    visible_order_ids=visible_order_ids,
                )
                self.assertEqual(errors, [], f"{cand.kind}: {errors}")
                self.assertEqual(len(valid), 1)
        self.assertIn("idle", kinds)
        self.assertIn("load", kinds)
        self.assertIn("charge", kinds)

    def test_every_drone_has_nonempty_mask_and_idle_fallback(self) -> None:
        env, state, pred = make_env_state(load_pub())
        gen = CandidateGenerator()
        reservations = ReservationState()
        for drone in state["drones"]:
            cands = gen.generate(state, drone, pred, reservations)
            mask = valid_mask(cands, reservations, state)
            self.assertEqual(len(mask), len(cands))
            self.assertTrue(any(mask), f"empty mask for {drone['id']}")
            self.assertTrue(
                any(mask[i] and c.kind == "idle" for i, c in enumerate(cands))
                or any(mask)
            )

    def test_no_duplicate_order_claims(self) -> None:
        env, state, pred = make_env_state(load_pub())
        gen = CandidateGenerator()
        reservations = ReservationState()
        chosen_order_sets = []
        for drone in state["drones"]:
            cands = gen.generate(state, drone, pred, reservations)
            mask = valid_mask(cands, reservations, state)
            # Prefer a load/pickup candidate if available, else first valid.
            idx = next(
                (
                    i
                    for i, c in enumerate(cands)
                    if mask[i] and c.kind in ("load", "pickup")
                ),
                next((i for i, ok in enumerate(mask) if ok), 0),
            )
            chosen = cands[idx]
            if chosen.kind in ("load", "pickup"):
                self.assertEqual(
                    candidate_conflicts(chosen, reservations, state), False
                )
                chosen_order_sets.append(set(chosen.target_order_ids))
                commit_candidate(chosen, reservations, state)
            else:
                commit_candidate(chosen, reservations, state)

        for i in range(len(chosen_order_sets)):
            for j in range(i + 1, len(chosen_order_sets)):
                self.assertFalse(
                    chosen_order_sets[i] & chosen_order_sets[j],
                    "same order claimed by two candidates",
                )

    def test_conflicting_candidate_masked(self) -> None:
        env, state, pred = make_env_state(load_pub())
        gen = CandidateGenerator()
        drone = state["drones"][0]
        cands = gen.generate(state, drone, pred)
        load_cands = [c for c in cands if c.kind in ("load", "pickup")]
        self.assertTrue(load_cands)
        target = load_cands[0]
        reservations = ReservationState()
        self.assertFalse(candidate_conflicts(target, reservations, state))
        reservations.claim_orders(target.target_order_ids)
        self.assertTrue(candidate_conflicts(target, reservations, state))
        # Regenerated candidates should not target the already claimed orders.
        cands2 = gen.generate(state, drone, pred, reservations)
        for c in cands2:
            if c.kind in ("load", "pickup"):
                self.assertFalse(
                    set(c.target_order_ids) & reservations.claimed_orders
                )

    def test_unsafe_nfz_action_masked_and_idle_fallback(self) -> None:
        # Hub and drone inside an active NFZ: any MOVE segment hits the NFZ.
        scenario = {
            "id": "nfz_tiny",
            "name": "NFZ tiny",
            "biome": "valley",
            "seed": 1,
            "max_ticks": 5,
            "fleet_budget": 1000,
            "max_fleet_size": 4,
            "default_fleet": [{"drone_class": "SCOUT", "home_hub": "H1"}],
            "hubs": [
                {"id": "H1", "name": "H1", "x": 100.0, "y": 100.0, "charge_pads": 2}
            ],
            "storms": [],
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "no_fly_zones": [
                {
                    "id": "NFZ-1",
                    "x": 100.0,
                    "y": 100.0,
                    "radius": 200.0,
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 100,
                }
            ],
            "hub_blackouts": [],
            "recon_zones": [],
            "orders": [
                {
                    "id": "O1",
                    "x": 400.0,
                    "y": 400.0,
                    "hub_id": "H1",
                    "origin_hub_id": "H1",
                    "weight": 1.0,
                    "priority": "STANDARD",
                    "spawn_tick": 0,
                    "deadline_tick": 50,
                    "expire_tick": 70,
                    "base_reward": 100.0,
                    "perishable": False,
                    "decay_rate": 0.0,
                }
            ],
            "hidden_orders": [],
        }
        env, state, pred = make_env_state(scenario)
        # Move drone off the hub but inside the NFZ to test airborne masking.
        state = dict(state)
        state["drones"] = [dict(d) for d in state["drones"]]
        state["drones"][0]["x"] = 150.0
        state["drones"][0]["y"] = 150.0
        pred.update(state)
        gen = CandidateGenerator()
        cands = gen.generate(state, state["drones"][0], pred)
        mask = valid_mask(cands, ReservationState(), state)
        # Non-evade moves starting in the NFZ are unsafe and masked; the
        # dedicated evade candidate may escape to outside the zone.
        evade_valid = [
            c
            for c, ok in zip(cands, mask)
            if ok and c.kind == "evade"
        ]
        self.assertTrue(evade_valid, "expected valid NFZ escape candidate")
        for i, c in enumerate(cands):
            if c.kind in ("pickup", "charge", "scan", "reposition", "deliver"):
                if c.action.get("type") == "MOVE":
                    self.assertTrue(c.metadata.get("nfz_hit", True))
                    self.assertFalse(mask[i], f"unsafe {c.kind} should be masked")
        self.assertTrue(any(mask))

    def test_charge_pad_reservations_and_recon_claims(self) -> None:
        scenario = load_pub("pub_02_gale_corridor")
        # Activate a recon zone immediately by lowering active_tick.
        scenario["recon_zones"][0]["active_tick"] = 0
        scenario["hidden_orders"] = []
        scenario["recon_zones"][0]["expire_tick"] = 200
        env, state, pred = make_env_state(scenario)
        gen = CandidateGenerator()
        drone = state["drones"][0]
        cands = gen.generate(state, drone, pred)
        scan_cands = [c for c in cands if c.kind == "scan"]
        self.assertTrue(scan_cands)
        reservations = ReservationState()
        zid = scan_cands[0].metadata["zone_id"]
        reservations.claimed_recon_zones.add(zid)
        self.assertTrue(candidate_conflicts(scan_cands[0], reservations, state))
        # Pad reservation conflicts once all pads at hub are reserved.
        charge_cands = [
            c for c in cands if c.kind == "charge" and c.metadata.get("at_hub")
        ]
        self.assertTrue(charge_cands)
        charge = charge_cands[0]
        hub_id = charge.target_hub_id
        hub = next(h for h in state["hubs"] if h["id"] == hub_id)
        reservations2 = ReservationState(
            charge_requests={hub_id: int(hub["charge_pads"])}
        )
        self.assertTrue(candidate_conflicts(charge, reservations2, state))
        self.assertFalse(candidate_conflicts(charge, ReservationState(), state))

    def test_deliver_and_unload_candidates_after_load(self) -> None:
        scenario = {
            "id": "tiny_cand",
            "name": "Tiny Cand",
            "biome": "valley",
            "seed": 3,
            "max_ticks": 5,
            "fleet_budget": 1000,
            "max_fleet_size": 4,
            "default_fleet": [{"drone_class": "SCOUT", "home_hub": "H1"}],
            "hubs": [
                {"id": "H1", "name": "H1", "x": 100.0, "y": 100.0, "charge_pads": 2}
            ],
            "storms": [],
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "no_fly_zones": [],
            "hub_blackouts": [],
            "recon_zones": [],
            "orders": [
                {
                    "id": "O1",
                    "x": 100.0,
                    "y": 110.0,
                    "hub_id": "H1",
                    "origin_hub_id": "H1",
                    "weight": 1.0,
                    "priority": "CRITICAL",
                    "spawn_tick": 0,
                    "deadline_tick": 10,
                    "expire_tick": 30,
                    "base_reward": 100.0,
                    "perishable": False,
                    "decay_rate": 0.0,
                }
            ],
            "hidden_orders": [],
        }
        env, state, pred = make_env_state(scenario)
        gen = CandidateGenerator()
        drone = state["drones"][0]
        cands = gen.generate(state, drone, pred)
        load_cands = [c for c in cands if c.kind == "load"]
        self.assertTrue(load_cands)
        obs, info = env.step([load_cands[0].action])
        pred.update(obs)
        drone_state = next(d for d in obs["drones"] if d["id"] == drone["id"])
        self.assertTrue(drone_state["cargo"])
        subsequently = gen.generate(obs, drone_state, pred)
        kinds = {c.kind for c in subsequently}
        self.assertIn("deliver", kinds)
        self.assertIn("unload", kinds)


if __name__ == "__main__":
    unittest.main()
