# Decode the Storm — RL Agent

This repository contains a Reinforcement Learning (RL) agent for the **Decode the Storm** drone-fleet logistics simulation. The agent controls a fleet of delivery drones across a `1000 x 1000` disaster zone for `240` ticks, delivering priority-weighted orders while managing wind, storms, no-fly zones, hub blackouts, perishables, relays, and recon zones.

## Current Goal

Build a controller (`SkyFleetController`) that **maximizes the official scenario score** and generalizes to unseen maps.

- **Online information only:** the controller uses only the `config` and per-tick `state` passed by the engine. It must **not read scenario JSON files at runtime**.
- **Generalization:** the agent should work well on unseen/randomized maps, not just the four public scenarios.
- **CPU constraints:**
  - `select_fleet` + `__init__`: `<= 5,000 ms` CPU
  - Total `decide()` per scenario: `<= 30,000 ms` CPU (~125 ms/tick average)
  - Single-tick wall clock: `<= 2,000 ms`
- The original event has ended, so submission/security restrictions other than the CPU limits above are not relevant.

### Confirmed Approach

- **Analytic forward model:** predict wind, storm drift/surge, NFZ and blackout windows, ETA, battery drain, and hazard exposure from online state.
- **Tick-0 fleet recruiter:** choose fleet composition and home hubs within budget (`select_fleet` is fixed once at tick 0; no dynamic purchases or redeployments).
- **Shared mission-chain scheduler + motion planner:** two-tier `current -> pickup -> deliver -> safe pad` mission evaluation (fast conservative estimates + top-K full route validation), long-horizon task assignment (deliveries, relays, recon, charging, hazard avoidance, heavy-role assignment), and time-dependent routing with battery safety.
- **Masked PPO meta-controller:** central controller with one shared policy/value network over planner-generated candidate actions and masks. Masked DQN is optional as a value scorer.
- **Reward:** exact decomposition of the official score into event rewards plus small annealed potential-based shaping.
- **Runtime inference:** stdlib + NumPy only; PyTorch is used for training only.

Full planning documents:

- [`docs/PLAN.md`](docs/PLAN.md) — confirmed architecture, reward design, constraints, milestones, and V2 findings/requirements.
- [`docs/WORK-PROCESS.md`](docs/WORK-PROCESS.md) — sequential work processes (WP-01…WP-23).
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — running log of completed WPs, decisions, and test results.
- [`AGENT.md`](AGENT.md) — agent rules, file map, and testing commands (gitignored).

## Game Overview

- 240 ticks; map size `1000 x 1000`; up to 14 drafted drones.
- `select_fleet(config)` runs once at tick 0 and returns `{drone_class, home_hub}` entries within `fleet_budget`. Draft order becomes drone ID and tick execution order.
- Drone classes:
  - `SCOUT`: cost 80, speed 42, payload 4.0, battery 85, drain 0.9, sensor 160
  - `RUNNER`: cost 110, speed 32, payload 7.5, battery 115, drain 1.1, sensor 100
  - `HEAVY`: cost 150, speed 22, payload 16.0, battery 155, drain 1.5, sensor 80
- Actions: `MOVE`, `LOAD`, `UNLOAD`, `DELIVER`, `CHARGE`, `IDLE`.
- Mechanics: wind drift, wind-coupled surging storms, dynamic NFZs, hub blackouts, perishable freshness decay, hub-to-hub relays, passive recon zones unlocking hidden orders.
- Scenario score (`1000` base + up to `+60` early bonus):
  - `delivery_value` 450, `ontime_sla` 250, `energy_efficiency` 175, `fleet_safety` 125, `early_bonus` +60.
- Multi-map aggregate: `0.70 * Average + 0.30 * Worst`.

## Results — Heuristic Baseline, V1 Final, and V2 Final

Scores use the official scenario scale (`1000` base + up to `+60` early bonus), aggregated with `0.70 * Average + 0.30 * Worst`.

### Public maps

| Scenario | Heuristic baseline (WP-12) | V1 final (WP-17/WP-18) | V2 final (WP-23) |
|---|---:|---:|---:|
| `pub_01_valley_ops` | 314.85 | 493.68 | 346.00 |
| `pub_02_gale_corridor` | 349.57 | 489.29 | 492.35 |
| `pub_03_cold_chain_surge` | 400.12 | 520.13 | 366.75 |
| `pub_04_frontier_relay` | 354.45 | 398.69 | 283.42 |
| **Final (`0.70*Avg + 0.30*Min`)** | **342.78** | **452.42** | **345.52** |
| **Average / Minimum** | 354.75 / 314.85 | 475.45 / 398.69 | 372.13 / 283.42 |
| Crashes / NFZ / Invalid | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### Held-out validation-16 (generated seeds)

| Metric | Heuristic baseline (WP-12) | V1 final (WP-17/WP-18) | V2 final (WP-23) |
|---|---:|---:|---:|
| **Final (`0.70*Avg + 0.30*Min`)** | **265.51** | **316.57** | **300.19** |
| Average | 284.53 | 334.83 | 315.19 |
| Minimum | 221.12 | 273.96 | 265.18 |
| Crashes | 3 (3 seeds) | 0 | 0 |
| NFZ violations | 0 | 0 | 0 |
| Invalid actions | 0 | 0 | 0 |

- **Heuristic baseline:** deterministic rule-based controller with no runtime policy weights.
- **V1 final:** run4 policy weights (`rl/weights/archive/v1_policy.npz`, `feature_version=2`, checkpoint iteration 9) + v1 config-only fleet recruiter; runtime limits, determinism, and dependency audit pass on both public and validation suites. Baseline metadata is preserved in `training/archive/v1_wp16_run4/baseline.json`.
- **V1 validation scores:** `[315.13, 350.44, 339.54, 353.36, 292.82, 389.62, 367.86, 342.24, 367.87, 309.07, 412.18, 309.74, 273.96, 336.66, 299.19, 297.63]`.
- **V2 final (WP-23):** fresh 125-iteration × 4-PPO-epoch retrain (`checkpoint_iteration=124`, `checkpoint_source="best"`, `feature_version=3`, `feature_schema="v2"`) with final route simulator, mission-chain scheduler v2, adaptive recruiter v2 (soft HEAVY guarantee) and v2 domain-randomized draft mix (50% final recruiter / 25% mixed-heavy / 25% heavy-heavy). Training-time best validation eval was `268.39` (Avg `297.31`, Min `200.93`).
- **V2 validation scores:** `[306.71, 338.78, 292.80, 265.18, 292.69, 313.49, 352.79, 289.32, 367.82, 363.33, 335.92, 318.89, 305.52, 317.19, 296.59, 286.09]`.
- **V2 stress suite (8 fixed v2 stress seeds):** Final **271.11** (Avg `290.92`, Min `224.88`); scores `[224.88, 272.89, 327.44, 345.74, 278.72, 322.99, 283.75, 270.95]`; 0 crashes / 0 NFZ / 0 invalid.
- **Runtime checks (V2 final):** max `init + select_fleet` CPU `5.19 ms` across 28 public/validation/stress configs (limit 5,000 ms); total decide CPU `2.17–4.18 s` per scenario (limit 30,000 ms); max tick wall `17.7–33.7 ms` (limit 2,000 ms); deterministic repeated runs and runtime dependency audit pass.
- **Known limitation / v1 vs v2:** V2 final has zero safety events on public, validation, and v2-stress suites, but scores below V1 final on public (`345.52` vs `452.42`) and validation (`300.19` vs `316.57`); the forced HEAVY guarantee and conservative v2 reserve/NFZ rules trade score for v2 robustness/safety behavior. V2 improves over the pre-WP-23 v2 run on public (`330.80 → 345.52`) and validation (`293.98 → 300.19`) while stress is slightly lower (`274.30 → 271.11`).
- **V2 hardening:** controller policy mask allows NFZ-evasion candidates even when the coarse reserve guard rejects them (prevents idling inside visible NFZs), and planner emergency fallback may dock at a hub inside a WARNING NFZ before activation only when no safe pad reserve is feasible and arrival precedes activation (eliminates crash traps; verified zero crashes/NFZ on public, validation, v2-stress, and 16 extra synthetic seeds).

## Project Structure

| Path | Description |
| :--- | :--- |
| `bot.py` | Controller entry point defining `SkyFleetController` (`select_fleet`, `__init__`, `decide`), wired to the scheduler/planner + NumPy policy runtime pipeline in `rl/controller.py` with a minimal safe fallback. |
| `run.py` | Local CLI: run scenarios, evaluate all public maps, save replays, launch Viewer v2, and run legacy validation checks. |
| `skyfleet/` | Deterministic simulation engine (`engine.py`), helpers (`helpers.py`), scorer (`scoring.py`), action validator (`validator.py`), and security/sandbox utilities (`security.py`). |
| `scenarios/` | Four public scenario JSONs: `pub_01_valley_ops`, `pub_02_gale_corridor`, `pub_03_cold_chain_surge`, `pub_04_frontier_relay`. |
| `viewer/` | Offline Viewer v2 replay console and sprite assets. |
| `docs/` | Planning documents, progress log, and original game references (`API_REFERENCE.md`, `RULES_AND_SCORING.md`, `DEBUGGING_AND_TOOLING.md`). |
| `rl/` | RL/planning package: implemented forward model (with optional reserve-factor route/pad evaluation and cached predictions), training env wrapper, scenario generator (v1 easy/medium curriculum + v2 targeted `generate_v2_scenario`/`generate_v2_curriculum_scenario`/`generate_v2_stress_scenarios` and training-only 50/25/25 draft sampler (WP-23: 50% final v2 adaptive recruiter / 25% mixed-heavy / 25% heavy-heavy, explicit no-heavy control retained)), reward module, evaluation harness, candidate generator/masking, motion planner v2, WP-21 mission-chain evaluator (`missions.py`) and mission-chain task scheduler (`scheduler.py`), WP-22 adaptive config-only tick-0 fleet recruiter (`recruiter.py`, soft HEAVY guarantee, `NO_HEAVY_RECRUITER_CONFIG` control), runtime controller (loads `rl/weights/policy.npz` when present with battery-safe task-continuation masked policy selection and rule-based fallback), deterministic feature encoder (`features.py`, `FEATURE_VERSION=3`, schema `v2` with storm/surge exposure, reserve/alternate-pad reachability, NFZ route signals, recon payload-fit, and heavy-role features), NumPy policy/value network (`policy.py`, metadata includes `feature_schema="v2"`), PyTorch masked PPO training pipeline (`train.py`, curriculum + `--v2-domain-randomization` + live per-iteration progress printing + best-checkpoint export), and runtime weight format utilities (`weights/`). Archived v1 run4 weights are at `rl/weights/archive/v1_policy.npz`; archived pre-WP-23 v2 weights at `rl/weights/archive/v2_pre_wp23_policy.npz`. |
| `training/` | Training artifacts: final WP-23 checkpoints `training/checkpoints/{policy.pt,best_policy.pt}` and `training/logs/metrics.jsonl`; preserved v1 run4 archive under `training/archive/v1_wp16_run4/` (including `baseline.json`), pre-WP-23 v2 archive under `training/archive/v2_pre_wp23/`, and experiment checkpoints/logs under `training/checkpoints/wp16_run{3,4}/` and `training/logs/wp16_run{3,4}/`. Final runtime weights are exported to `rl/weights/policy.npz`. |
| `tests/` | Implemented `unittest` tests covering utilities, forward model, env, scenario generator, rewards, evaluation, candidates, motion planner, scheduler, mission-chain scheduler v2 (`test_mission_scheduler.py`), controller, policy/weights, PPO training, recruiter v2, v2 acceptance regressions (`test_v2_regression.py`), and edge-case hardening. |
| `Decode_the_Storm_Final_Round_Guide.pdf` | Original event guide PDF. |

## Setup

Training uses Python 3.12 in a virtual environment:

```bash
python3.12 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install numpy torch gymnasium
```

Runtime inference for the final controller is intended to use only Python stdlib + NumPy.

## How to Test

Run commands from the repository root.

```bash
# Syntax check
python3 -m py_compile bot.py

# Evaluate the current controller across all four public scenarios
python3 run.py --all
python3 run.py --all --no-snapshots

# Run a single scenario
python3 run.py --scenario pub_01_valley_ops --no-snapshots

# Run one scenario and open Viewer v2
python3 run.py --scenario pub_01_valley_ops --view

# Save a replay JSON without launching the viewer
python3 run.py --scenario pub_01_valley_ops --save-replay viewer/v1.json

# Optional legacy checks (AST sandbox, draft, timing, determinism)
python3 run.py --check --all

# Unit tests (Python 3.12 venv)
venv/bin/python -m unittest discover -s tests -p "test_*.py"

# Project evaluation CLI
venv/bin/python -m rl.eval --public
venv/bin/python -m rl.eval --validation --validation-limit 4
venv/bin/python -m rl.eval --public --strict-runtime --determinism
venv/bin/python -m rl.eval --validation --strict-runtime --determinism
venv/bin/python -m rl.eval --v2-stress --strict-runtime --determinism

# Masked PPO training CLI (--smoke uses a tiny synthetic scenario)
venv/bin/python -m rl.train --smoke
venv/bin/python -m rl.train --curriculum --help
venv/bin/python -m rl.train --v2-domain-randomization --help
venv/bin/python -m rl.train --help
```

Note: `run.py --all` executes the controller unsandboxed, while `run.py --check` applies the original event sandbox and import whitelist. Since only CPU limits matter for this project, `--check` is optional once the controller imports local `rl/` modules or uses NumPy weight loading.

## V2 Features and Final Status

Confirmed v2 findings and WPs are documented in [`docs/PLAN.md`](docs/PLAN.md) section 3.6 and [`docs/WORK-PROCESS.md`](docs/WORK-PROCESS.md):

- **Storm/surge model:** storms and surges are soft speed/battery hazards (`0.55x` speed inside, `2.4x` drain on storm-hit/hover/deliver), not instant crashes; route planning may cross them when mission energy/reserve to a safe pad remains feasible. Zero crashes remains the primary objective.
- **NFZ routing:** NFZs stay hard-avoided; mid-route NFZ warnings/activation trigger immediate forward tangent course correction instead of backtracking toward pickup.
- **Mission-chain scheduler v2:** WP-21 evaluates `current -> pickup -> deliver -> safe pad` chains with two-tier cached evaluation (fast conservative estimates + top-K full route validation), aligned `1.25x + scaled margin` reserve guard, storm-over-pad missions/continuation, low-reserve safe-pad diversions, payload/heavy role assignment, mission-aware relay handoff, charge-only-when-needed, storm charging + alternate powered pads, and idempotent continuation hysteresis.
- **Recon continuation:** after scanning, recon-capable drones evaluate payload fit and conservative energy/reserve to pick up revealed packages and deliver before charging/returning; heavy revealed orders delegate to capable drones.
- **Adaptive recruiter + heavy soft guarantee:** config-only surrogate (heavy-demand prior, hub/pad/spread layout, batching, budget scarcity, physical spec index) with a soft guarantee to include `HEAVY` when a valid heavy-inclusive draft fits budget/max size; mixed/heavy training drafts included.
- **WPs:** WP-19 v2 feature schema/initial retrained weights (DONE), WP-20 storm/NFZ route planner (DONE), WP-21 mission scheduler/recon continuation (DONE), WP-22 adaptive recruiter v2 (DONE), WP-23 alignment retrain/hardening/final acceptance (DONE).
