from __future__ import annotations

import math
import unittest

from rl.utils import (
    clamp,
    clamp01,
    deterministic_unique,
    find_dock_hub,
    is_finite_number,
    is_within_delivery_range,
    is_within_hub,
    make_charge_action,
    make_deliver_action,
    make_idle_action,
    make_load_action,
    make_move_action,
    make_unload_action,
    point_in_circle,
    segment_circle_intersects,
    validate_action_dict,
    validate_action_list,
)


class TestUtils(unittest.TestCase):
    def test_clamp(self) -> None:
        self.assertEqual(clamp(-1.0, 0.0, 10.0), 0.0)
        self.assertEqual(clamp(5.0, 0.0, 10.0), 5.0)
        self.assertEqual(clamp(20.0, 0.0, 10.0), 10.0)
        self.assertEqual(clamp01(-2.0), 0.0)
        self.assertEqual(clamp01(2.0), 1.0)

    def test_is_finite_number(self) -> None:
        self.assertTrue(is_finite_number(1))
        self.assertTrue(is_finite_number(1.5))
        self.assertFalse(is_finite_number(True))
        self.assertFalse(is_finite_number(float("nan")))
        self.assertFalse(is_finite_number(float("inf")))
        self.assertFalse(is_finite_number("1.0"))
        self.assertFalse(is_finite_number(None))

    def test_deterministic_unique(self) -> None:
        self.assertEqual(deterministic_unique(["b", "a", "b", "c", "a"]), ["b", "a", "c"])

    def test_geometry(self) -> None:
        self.assertTrue(point_in_circle(0.0, 0.0, 2.0, 2.0, math.sqrt(8.0)))
        self.assertFalse(point_in_circle(0.0, 0.0, 2.0, 2.0, 1.0))
        self.assertTrue(segment_circle_intersects(0.0, 0.0, 10.0, 0.0, 5.0, 1.0, 1.0))
        self.assertFalse(segment_circle_intersects(0.0, 0.0, 10.0, 0.0, 5.0, 5.0, 1.0))

    def test_dock_and_delivery_ranges(self) -> None:
        hubs = [
            {"id": "H1", "x": 0.0, "y": 0.0, "charge_pads": 1},
            {"id": "H2", "x": 100.0, "y": 0.0, "charge_pads": 1},
        ]
        self.assertTrue(is_within_hub(25.0, 0.0, hubs[0]))
        self.assertFalse(is_within_hub(25.01, 0.0, hubs[0]))
        self.assertEqual(find_dock_hub(24.0, 0.0, hubs)["id"], "H1")
        self.assertEqual(find_dock_hub(26.0, 0.0, hubs), None)
        self.assertEqual(find_dock_hub(24.0, 0.0, hubs, hub_id="H2"), None)
        order = {"x": 10.0, "y": 10.0}
        self.assertTrue(is_within_delivery_range(10.0, 30.0, order))
        self.assertFalse(is_within_delivery_range(10.0, 30.1, order))

    def test_action_builders(self) -> None:
        move = make_move_action("D01_S", 1500.0, -50.0, debug_label="  test label  ")
        self.assertEqual(move["type"], "MOVE")
        self.assertEqual(move["x"], 1000.0)
        self.assertEqual(move["y"], 0.0)
        self.assertEqual(move["debug_label"], "test label")
        self.assertNotIn("debug_label", make_idle_action("D01_S", "   "))
        self.assertEqual(make_load_action("D01_S", "H1", ["O1"])["order_ids"], ["O1"])
        self.assertEqual(make_unload_action("D01_S", "H1", ["O1"])["order_ids"], ["O1"])
        self.assertEqual(make_deliver_action("D01_S", "O1")["order_id"], "O1")
        self.assertEqual(make_charge_action("D01_S", "H1")["hub_id"], "H1")
        with self.assertRaises(ValueError):
            make_move_action("D01_S", float("nan"), 0.0)
        with self.assertRaises(ValueError):
            make_load_action("D01_S", "H1", [])

    def test_validate_action_dict_and_list(self) -> None:
        drone_ids = {"D01_S", "D02_R"}
        hub_ids = {"H1"}
        order_ids = {"O1"}
        ok = make_move_action("D01_S", 10.0, 10.0)
        self.assertTrue(validate_action_dict(ok, drone_ids, hub_ids, order_ids).ok)
        self.assertFalse(validate_action_dict({"type": "MOVE", "drone_id": "D01_S", "x": 1e9, "y": 0}, drone_ids, hub_ids, order_ids).ok)
        self.assertFalse(validate_action_dict({"type": "LOAD", "drone_id": "D01_S", "hub_id": "H1", "order_ids": []}, drone_ids, hub_ids, order_ids).ok)
        self.assertFalse(validate_action_dict(make_load_action("D01_S", "H1", ["O2"]), drone_ids, hub_ids, order_ids).ok)
        self.assertTrue(validate_action_dict(make_deliver_action("D01_S", "O1"), drone_ids, hub_ids, order_ids).ok)
        self.assertFalse(validate_action_dict(make_charge_action("D01_S", "H9"), drone_ids, hub_ids, order_ids).ok)

        self.assertFalse(validate_action_list((ok,), drone_ids, hub_ids, order_ids).ok)
        dup = [ok, make_idle_action("D01_S")]
        self.assertFalse(validate_action_list(dup, drone_ids, hub_ids, order_ids).ok)
        good = [ok, make_idle_action("D02_R")]
        self.assertTrue(validate_action_list(good, drone_ids, hub_ids, order_ids).ok)


if __name__ == "__main__":
    unittest.main()
