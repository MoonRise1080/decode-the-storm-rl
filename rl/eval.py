"""Evaluation and profiling harness for Decode the Storm controllers.

CLI examples:
    venv/bin/python -m rl.eval --public
    venv/bin/python -m rl.eval --validation
    venv/bin/python -m rl.eval --bot bot.py --public --markdown out.md --json out.json
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

from skyfleet.engine import SimulationEngine
from skyfleet.scoring import aggregate_round_scores
from skyfleet.validator import validate_fleet_draft

from .env import REPO_ROOT, list_public_scenario_paths, load_scenario
from .scenario_gen import (
    VALIDATION_SEEDS,
    generate_v2_stress_scenarios,
    generate_validation_scenarios,
)

MAX_INIT_CPU_MS = 5000.0
MAX_TOTAL_CPU_MS = 30000.0
MAX_TICK_WALL_MS = 2000.0

# Third-party/training-only modules that must not be imported by runtime code.
DISALLOWED_RUNTIME_MODULES = frozenset(
    {
        "torch",
        "gymnasium",
        "gym",
        "scipy",
        "pandas",
        "sklearn",
        "tensorflow",
        "jax",
        "flax",
        "optuna",
        "stable_baselines3",
        "sb3_contrib",
        "ray",
    }
)
ALLOWED_THIRD_PARTY_RUNTIME = frozenset({"numpy"})
ALLOWED_HARNESS_MODULES = frozenset({"skyfleet"})
ALLOWED_LOCAL_PACKAGES = frozenset({"rl"})


class FleetDraftError(ValueError):
    """Raised when a controller returns an invalid fleet draft."""


def load_controller(spec: str | Path) -> tuple[type[Any], Path | None]:
    """Load a controller class from a `.py` path or `module:ClassName` spec."""
    if isinstance(spec, Path):
        raw = str(spec)
    else:
        raw = str(spec)

    if ":" in raw and not Path(raw).exists():
        module_name, class_name = raw.split(":", 1)
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        mod_file = getattr(mod, "__file__", None)
        return cls, Path(mod_file) if mod_file else None

    path = Path(raw)
    if not path.is_absolute():
        candidate = path if path.exists() else REPO_ROOT / path
        path = candidate.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Controller file not found: {path}")

    module_name = f"_rl_eval_controller_{abs(hash(str(path)))}"
    spec_obj = importlib.util.spec_from_file_location(module_name, str(path))
    if spec_obj is None or spec_obj.loader is None:
        raise ImportError(f"Cannot load controller module from {path}")
    module = importlib.util.module_from_spec(spec_obj)
    sys.modules[module_name] = module
    try:
        spec_obj.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    if not hasattr(module, "SkyFleetController"):
        raise AttributeError(
            f"Controller file {path} must define class SkyFleetController."
        )
    return module.SkyFleetController, path


def _audit_file_imports(
    path: Path,
    violations: list[str],
    visited: set[Path],
    package_dir: Path,
) -> None:
    resolved = path.resolve()
    if resolved in visited or not resolved.is_file():
        return
    visited.add(resolved)
    try:
        tree = ast.parse(resolved.read_text(encoding="utf-8-sig"), filename=str(resolved))
    except SyntaxError as exc:
        violations.append(f"{resolved}: syntax error during audit: {exc}")
        return

    stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.module is None:
                # `from . import sibling`
                for alias in node.names:
                    modules.append(f".{alias.name}")
            elif node.level:
                base = node.module or ""
                modules.append(f"{'.' * node.level}{base}")
            else:
                modules.append(node.module or "")
        else:
            continue

        for mod in modules:
            if not mod:
                continue
            if mod.startswith("."):
                # Resolve relative import against package directory containing file.
                rel = mod.lstrip(".")
                target = resolved.parent / (rel.replace(".", "/") + ".py")
                if target.is_file():
                    _audit_file_imports(target, violations, visited, package_dir)
                else:
                    pkg_init = resolved.parent / rel.replace(".", "/") / "__init__.py"
                    if pkg_init.is_file():
                        _audit_file_imports(
                            pkg_init, violations, visited, package_dir
                        )
                continue

            top = mod.split(".", 1)[0]
            if top in stdlib_names:
                continue
            if top in ALLOWED_HARNESS_MODULES:
                continue
            if top in ALLOWED_THIRD_PARTY_RUNTIME:
                continue
            if top in ALLOWED_LOCAL_PACKAGES:
                # Recursively audit the local module if it maps to a repo file.
                if "." in mod:
                    sub = REPO_ROOT / Path(*mod.split(".")).with_suffix(".py")
                    if sub.is_file():
                        _audit_file_imports(sub, violations, visited, package_dir)
                else:
                    pkg = REPO_ROOT / top / "__init__.py"
                    if pkg.is_file():
                        _audit_file_imports(pkg, violations, visited, package_dir)
                continue
            if top in DISALLOWED_RUNTIME_MODULES:
                violations.append(
                    f"{resolved}: disallowed runtime import '{mod}'."
                )
            else:
                # Unknown third-party package: also flag (not stdlib/numpy/skyfleet).
                violations.append(
                    f"{resolved}: non-stdlib/numpy runtime import '{mod}'."
                )


def audit_runtime_dependencies(
    controller_source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check controller + imported local `rl` modules for runtime import violations."""
    violations: list[str] = []
    visited: set[Path] = set()
    if controller_source_path is not None:
        path = Path(controller_source_path)
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        _audit_file_imports(path, violations, visited, REPO_ROOT)
    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "checked_files": sorted(str(p) for p in visited),
    }


def _run_controller_once(
    controller_cls: type[Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Run one controller/scenario matching run.py lifecycle; return metrics."""
    meta_engine = SimulationEngine(scenario, record_replay=False)
    init_config = meta_engine.get_init_config()

    t_init_cpu = time.process_time()
    t_init_wall = time.perf_counter()
    draft_ctrl = controller_cls(init_config)
    raw_draft: Any = None
    if hasattr(draft_ctrl, "select_fleet") and callable(draft_ctrl.select_fleet):
        raw_draft = draft_ctrl.select_fleet(meta_engine.get_init_config())
    init_cpu_ms = (time.process_time() - t_init_cpu) * 1000.0
    init_wall_ms = (time.perf_counter() - t_init_wall) * 1000.0

    validated_draft: list[dict[str, str]] | None = None
    if raw_draft is not None:
        if type(raw_draft) is not list:
            raise FleetDraftError(
                f"select_fleet() must return a plain list or None (got {type(raw_draft).__name__})."
            )
        known_hub_ids = {h["id"] for h in meta_engine.hubs}
        norm, draft_errors = validate_fleet_draft(
            raw_draft,
            fleet_budget=meta_engine.fleet_budget,
            max_fleet_size=meta_engine.max_fleet_size,
            known_hub_ids=known_hub_ids,
        )
        if draft_errors:
            raise FleetDraftError("Invalid fleet draft: " + "; ".join(draft_errors))
        validated_draft = norm

    engine = SimulationEngine(
        scenario,
        record_replay=False,
        fleet_draft=validated_draft,
    )
    if validated_draft is not None:
        final_init_config = engine.get_init_config()
        t1_cpu = time.process_time()
        t1_wall = time.perf_counter()
        controller = controller_cls(final_init_config)
        init_cpu_ms += (time.process_time() - t1_cpu) * 1000.0
        init_wall_ms += (time.perf_counter() - t1_wall) * 1000.0
    else:
        controller = draft_ctrl

    if not hasattr(controller, "decide") or not callable(controller.decide):
        raise AttributeError("SkyFleetController must define callable decide(state).")

    tick_wall_ms: list[float] = []
    cpu_total_ms = 0.0
    tick_errors_total: list[str] = []
    for tick_idx in range(engine.max_ticks):
        obs = engine.get_observation()
        t_cpu0 = time.process_time()
        t0 = time.perf_counter()
        raw_actions = controller.decide(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        dt_cpu_ms = (time.process_time() - t_cpu0) * 1000.0
        tick_wall_ms.append(dt_ms)
        cpu_total_ms += dt_cpu_ms
        if type(raw_actions) is not list:
            raise TypeError(
                f"decide() at tick {tick_idx} must return a plain list (got {type(raw_actions).__name__})."
            )
        errs = engine.step(raw_actions)
        if errs:
            tick_errors_total.extend(errs)

    score_data = engine.get_score()
    avg_wall_ms = sum(tick_wall_ms) / max(1, len(tick_wall_ms))
    max_wall_ms = max(tick_wall_ms) if tick_wall_ms else 0.0
    runtime_ok = (
        init_cpu_ms <= MAX_INIT_CPU_MS
        and cpu_total_ms <= MAX_TOTAL_CPU_MS
        and max_wall_ms <= MAX_TICK_WALL_MS
    )
    return {
        "scenario_id": engine.scenario_id,
        "scenario_name": engine.scenario_name,
        "score": score_data["total_score"],
        "components": dict(score_data["components"]),
        "ratios": dict(score_data["ratios"]),
        "stats": dict(score_data["stats"]),
        "fleet_summary": dict(engine.fleet_summary),
        "init_cpu_ms": round(init_cpu_ms, 3),
        "init_wall_ms": round(init_wall_ms, 3),
        "cpu_total_ms": round(cpu_total_ms, 3),
        "avg_wall_ms": round(avg_wall_ms, 4),
        "max_wall_ms": round(max_wall_ms, 4),
        "runtime_ok": runtime_ok,
        "errors_sample": tick_errors_total[:10],
    }


def evaluate_scenario(
    controller_cls: type[Any],
    scenario: dict[str, Any],
    *,
    check_determinism: bool = False,
) -> dict[str, Any]:
    """Evaluate a controller on one scenario dict with optional determinism check."""
    result = _run_controller_once(controller_cls, scenario)
    if check_determinism:
        second = _run_controller_once(controller_cls, scenario)
        comparable_keys = ("score", "components", "stats")
        deterministic = all(
            result[k] == second[k] for k in comparable_keys
        )
        result["deterministic"] = deterministic
    return result


def aggregate_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-scenario results using 0.70*avg + 0.30*min."""
    scores = [float(r["score"]) for r in results]
    agg = aggregate_round_scores(scores)
    runtime_ok = all(bool(r.get("runtime_ok", True)) for r in results)
    deterministic_ok = all(
        bool(r.get("deterministic", True)) for r in results
    )
    return {
        "scenario_count": len(results),
        "avg_score": agg["avg_score"],
        "min_score": agg["min_score"],
        "final_score": agg["final_score"],
        "runtime_limits_ok": runtime_ok,
        "deterministic_ok": deterministic_ok,
    }


def evaluate_scenarios(
    controller_cls: type[Any],
    scenarios: Sequence[dict[str, Any]],
    *,
    check_determinism: bool = False,
) -> dict[str, Any]:
    results = [
        evaluate_scenario(
            controller_cls, scenario, check_determinism=check_determinism
        )
        for scenario in scenarios
    ]
    return {
        "results": results,
        "aggregate": aggregate_results(results),
    }


def format_markdown_summary(summary: dict[str, Any], title: str = "Evaluation Summary") -> str:
    """Render an evaluation summary dict as Markdown."""
    lines: list[str] = [f"# {title}", ""]
    lines.append(
        "| Scenario | Score | Val | SLA | Eff | Safe | Early | Deliv | Crashes | NFZ | Invalid | CPU ms | Max wall ms | Runtime OK |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )
    for r in summary.get("results", []):
        c = r["components"]
        st = r["stats"]
        lines.append(
            "| {id} | {score:.2f} | {val:.1f} | {sla:.1f} | {eff:.1f} | {safe:.1f} | +{early:.1f} | {deliv}/{total} | {crash} | {nfz} | {inv} | {cpu:.2f} | {wall:.3f} | {ok} |".format(
                id=r["scenario_id"],
                score=r["score"],
                val=c.get("delivery_value", 0.0),
                sla=c.get("ontime_sla", 0.0),
                eff=c.get("energy_efficiency", 0.0),
                safe=c.get("fleet_safety", 0.0),
                early=c.get("early_bonus", 0.0),
                deliv=st.get("delivered_orders", 0),
                total=st.get("total_orders", 0),
                crash=st.get("crashed_drones", 0),
                nfz=st.get("nfz_violations", 0),
                inv=st.get("invalid_actions", 0),
                cpu=r["cpu_total_ms"],
                wall=r["max_wall_ms"],
                ok="yes" if r.get("runtime_ok", True) else "NO",
            )
        )
    agg = summary.get("aggregate", {})
    lines.extend(
        [
            "",
            "**Aggregate:** Final = {final:.2f} (Avg = {avg:.2f}, Min = {min:.2f}; scenarios = {n})".format(
                final=agg.get("final_score", 0.0),
                avg=agg.get("avg_score", 0.0),
                min=agg.get("min_score", 0.0),
                n=agg.get("scenario_count", 0),
            ),
            "",
            "- Runtime limits OK: `{}`".format(agg.get("runtime_limits_ok", True)),
            "- Deterministic OK: `{}`".format(agg.get("deterministic_ok", True)),
        ]
    )
    if "runtime_audit" in summary:
        audit = summary["runtime_audit"]
        lines.append(
            "- Runtime dependency audit: `{}`".format(
                "PASS" if audit.get("ok") else "VIOLATIONS"
            )
        )
        for v in audit.get("violations", []):
            lines.append(f"  - {v}")
    return "\n".join(lines) + "\n"


def _print_summary_table(summary: dict[str, Any], title: str) -> None:
    results = summary["results"]
    agg = summary["aggregate"]
    print(f"=== {title} ===")
    print(
        f"{'Scenario':<26} | {'Score':>8} | {'Val':>6} | {'SLA':>6} | {'Eff':>6} | {'Safe':>6} | {'Early':>6} | "
        f"{'Deliv':>7} | {'Cr':>2} | {'NFZ':>3} | {'Inv':>3} | {'CPU(ms)':>8} | {'MaxWall':>8}"
    )
    print("-" * 128)
    for r in results:
        c = r["components"]
        st = r["stats"]
        print(
            f"{r['scenario_id']:<26} | {r['score']:>8.2f} | "
            f"{c.get('delivery_value', 0.0):>6.1f} | {c.get('ontime_sla', 0.0):>6.1f} | "
            f"{c.get('energy_efficiency', 0.0):>6.1f} | {c.get('fleet_safety', 0.0):>6.1f} | "
            f"+{c.get('early_bonus', 0.0):>5.1f} | "
            f"{st.get('delivered_orders', 0):>3}/{st.get('total_orders', 0):<3} | "
            f"{st.get('crashed_drones', 0):>2} | {st.get('nfz_violations', 0):>3} | "
            f"{st.get('invalid_actions', 0):>3} | {r['cpu_total_ms']:>8.2f} | {r['max_wall_ms']:>8.3f}"
        )
    print("-" * 128)
    print(
        f"Aggregate (0.70 * Avg + 0.30 * Min): Final = {agg['final_score']:.2f} "
        f"(Avg = {agg['avg_score']:.2f}, Min = {agg['min_score']:.2f}, "
        f"scenarios = {agg['scenario_count']})"
    )
    print(
        f"Runtime limits OK: {agg['runtime_limits_ok']} | "
        f"Deterministic OK: {agg['deterministic_ok']}"
    )


def _build_scenarios(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str]:
    scenarios: list[dict[str, Any]] = []
    labels: list[str] = []
    if args.scenario:
        for path in args.scenario:
            scenarios.append(load_scenario(path))
            labels.append("scenario")
    if args.public or not (
        args.scenario
        or args.validation
        or getattr(args, "v2_stress", False)
    ):
        for path in list_public_scenario_paths():
            scenarios.append(load_scenario(path))
        if not labels:
            labels.append("public")
    if args.validation:
        val_scenarios = generate_validation_scenarios()
        if args.validation_limit is not None:
            val_scenarios = val_scenarios[: args.validation_limit]
        scenarios.extend(val_scenarios)
        labels.append("validation")
    if getattr(args, "v2_stress", False):
        scenarios.extend(generate_v2_stress_scenarios())
        labels.append("v2_stress")
    if not scenarios:
        raise SystemExit("No scenarios selected.")
    return scenarios, "+".join(labels)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a Decode the Storm controller."
    )
    parser.add_argument(
        "--bot",
        default="bot.py",
        help="Controller file path or module:ClassName (default: bot.py).",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Scenario JSON path (repeatable).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Evaluate all four public scenarios (default when no suite specified).",
    )
    parser.add_argument(
        "--validation",
        action="store_true",
        help="Evaluate fixed held-out generated validation scenarios.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=None,
        help="Optionally limit the number of validation scenarios.",
    )
    parser.add_argument(
        "--v2-stress",
        action="store_true",
        help="Evaluate the fixed v2 targeted stress scenarios.",
    )
    parser.add_argument(
        "--determinism",
        action="store_true",
        help="Run each scenario twice and check deterministic scores/components/stats.",
    )
    parser.add_argument("--json", dest="json_path", default=None, help="Write JSON summary.")
    parser.add_argument(
        "--markdown", dest="markdown_path", default=None, help="Write Markdown summary."
    )
    parser.add_argument(
        "--strict-runtime",
        action="store_true",
        help="Exit non-zero if runtime dependency audit finds violations.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress table output (still writes files)."
    )
    args = parser.parse_args(argv)

    controller_cls, controller_path = load_controller(args.bot)
    scenarios, label = _build_scenarios(args)
    summary = evaluate_scenarios(
        controller_cls,
        scenarios,
        check_determinism=args.determinism,
    )
    audit = audit_runtime_dependencies(controller_path)
    summary["runtime_audit"] = audit
    summary["suite"] = label
    summary["controller"] = str(args.bot)

    if not args.quiet:
        _print_summary_table(summary, f"{label.upper()} EVALUATION ({args.bot})")
        print(
            "Runtime dependency audit: "
            + ("PASS" if audit["ok"] else "VIOLATIONS")
        )
        for violation in audit["violations"]:
            print(f"  - {violation}")

    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    if args.markdown_path:
        Path(args.markdown_path).write_text(
            format_markdown_summary(summary, title=f"{label.title()} Evaluation"),
            encoding="utf-8",
        )
    if args.strict_runtime and not audit["ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
