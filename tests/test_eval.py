from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from rl import controller as controller_module
from rl.env import list_public_scenario_paths, load_scenario
from rl.eval import (
    aggregate_results,
    audit_runtime_dependencies,
    evaluate_scenario,
    evaluate_scenarios,
    load_controller,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
MISSING_POLICY_PATH = (
    Path(__file__).resolve().parent / "missing_policy_weights.npz"
)


class DummyController:
    def __init__(self, config):
        self.config = config

    def select_fleet(self, config):
        return None

    def decide(self, state):
        return []


class TestEval(unittest.TestCase):
    def test_aggregate_results(self) -> None:
        results = [
            {"score": 100.0, "runtime_ok": True},
            {"score": 200.0, "runtime_ok": True},
            {"score": 300.0, "runtime_ok": True},
        ]
        agg = aggregate_results(results)
        self.assertEqual(agg["scenario_count"], 3)
        self.assertAlmostEqual(agg["avg_score"], 200.0)
        self.assertEqual(agg["min_score"], 100.0)
        self.assertAlmostEqual(agg["final_score"], 170.0)
        self.assertTrue(agg["runtime_limits_ok"])

        results_bad = [
            {"score": 100.0, "runtime_ok": False},
            {"score": 200.0, "runtime_ok": True},
        ]
        self.assertFalse(aggregate_results(results_bad)["runtime_limits_ok"])

    def test_deterministic_repeated_runs(self) -> None:
        scenario = load_scenario(list_public_scenario_paths()[0])
        a = evaluate_scenario(DummyController, scenario, check_determinism=True)
        b = evaluate_scenario(DummyController, scenario)
        self.assertTrue(a["deterministic"])
        for key in ("score", "components", "stats", "fleet_summary"):
            self.assertEqual(a[key], b[key])
        # Dummy idle hover/dock behavior should score 0 with no deliveries.
        self.assertEqual(a["score"], 0.0)

    def test_public_baseline_matches_run_py(self) -> None:
        controller_cls, path = load_controller("bot.py")
        self.assertIsNotNone(path)
        scenarios = [
            load_scenario(p) for p in list_public_scenario_paths()
        ]
        with mock.patch.object(
            controller_module, "DEFAULT_POLICY_PATH", MISSING_POLICY_PATH
        ):
            summary = evaluate_scenarios(controller_cls, scenarios)
        scores = {
            r["scenario_id"]: r["score"] for r in summary["results"]
        }
        self.assertAlmostEqual(scores["pub_01_valley_ops"], 417.91)
        self.assertAlmostEqual(scores["pub_02_gale_corridor"], 400.44)
        self.assertAlmostEqual(scores["pub_03_cold_chain_surge"], 299.38)
        self.assertAlmostEqual(scores["pub_04_frontier_relay"], 314.30)
        self.assertAlmostEqual(summary["aggregate"]["final_score"], 340.42)
        self.assertTrue(summary["aggregate"]["runtime_limits_ok"])

    def test_runtime_dependency_audit(self) -> None:
        ok = audit_runtime_dependencies("bot.py")
        self.assertTrue(ok["ok"], ok["violations"])
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_bot.py"
            bad.write_text(
                "import torch\nimport numpy as np\n", encoding="utf-8"
            )
            audit = audit_runtime_dependencies(bad)
            self.assertFalse(audit["ok"])
            self.assertTrue(any("torch" in v for v in audit["violations"]))

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "summary.json"
            md_path = Path(tmp) / "summary.md"
            buf = StringIO()
            with (
                mock.patch.object(
                    controller_module,
                    "DEFAULT_POLICY_PATH",
                    MISSING_POLICY_PATH,
                ),
                redirect_stdout(buf),
            ):
                code = main(
                    [
                        "--public",
                        "--bot",
                        "bot.py",
                        "--json",
                        str(json_path),
                        "--markdown",
                        str(md_path),
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("results", data)
            self.assertAlmostEqual(
                data["aggregate"]["final_score"], 340.42, places=2
            )
            self.assertTrue(data["runtime_audit"]["ok"])
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("pub_01_valley_ops", md)
            self.assertIn("Aggregate", md)
            self.assertIn("Runtime dependency audit", md)


if __name__ == "__main__":
    unittest.main()
