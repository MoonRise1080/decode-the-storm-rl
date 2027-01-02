# Work Processes (WPs)

Sequential implementation plan derived from `docs/PLAN.md`. Each WP is designed to be completed atomically so work can stop at any completed WP and resume in a new session without relying on prior conversation memory.

## Operating Rules

1. **Read first:** At the start of every session read `docs/PLAN.md`, `docs/WORK-PROCESS.md`, and `docs/PROGRESS.md`. Resume the first WP not marked `DONE` in `PROGRESS.md`.
2. **Sequential only:** Do not start WP `N+1` until WP `N` is `DONE` and its acceptance tests pass. If a session stops mid-WP, mark it `IN_PROGRESS` with a checklist of completed substeps and resume that same WP next session.
3. **Always leave the repo runnable:** `python3 -m py_compile bot.py` and `python3 run.py --all` (outside sandbox mode) must keep working after every WP. New modules should be added alongside existing behavior; wire into `bot.py` only when the WP says so.
4. **Update `PROGRESS.md` at the end of every session/WP:** append an entry containing:
   - WP ID, title, status (`DONE` / `IN_PROGRESS` / `BLOCKED`), date
   - Files created/modified
   - Decisions taken and why (including deviations from this plan)
   - Commands run and key results/metrics (scores, CPU timings, test counts)
   - Remaining substeps / next WP (if not done)
   Do not delete prior entries; only append.
5. **No version control actions:** never run git commands or modify VCS state unless the user explicitly asks.
6. **No scenario JSON reads at runtime:** runtime controller modules (`bot.py` + runtime `rl/` modules used by it) may use only `config` and `state`. Training/eval/generator modules may read public scenario JSONs or generated scenarios.
7. **Runtime dependencies:** final controller inference must use only Python stdlib + NumPy (no torch/gymnasium/scipy at runtime). Training tooling may use the Python 3.12 venv with torch/gymnasium.
8. **Determinism:** explicit seeds and deterministic tie-breakers everywhere; tests must be repeatable.
9. **CPU limits (always verify once controller is integrated):** `select_fleet + __init__ <= 5,000 ms` CPU; total `decide()` <= 30,000 ms CPU; single tick wall clock <= 2,000 ms.
10. **Tests:** use `venv/bin/python -m unittest discover -s tests -p "test_*.py"` (create `tests/` when first tests are added). Keep tests fast (<30s total) and CPU/profile tests separate if slow.
11. **Model artifacts:** training checkpoints may be `.pt` under `training/checkpoints/`; runtime weights must be exported to `rl/weights/policy.npz` or generated `rl/weights.py` (no pickle at runtime).
12. **Handoff rule:** every WP must end with a working state, passing tests, and a `PROGRESS.md` entry. Do not leave uncommitted/incomplete interface breakage for the next WP.

---

## Phase 0 — Foundation

### WP-01 — Environment and baseline verification
- **Depends on:** none
- **Purpose:** Confirm the Python 3.12 venv, dependencies, and current baseline behavior.
- **Tasks:**
  - Verify `venv/bin/python --version` reports Python 3.12.x.
  - Install/verify training deps in `venv`: `numpy`, `torch`, `gymnasium` (Gymnasium optional to use, but installed).
  - Run `python3 run.py --all --no-snapshots` with starter `bot.py`; record scores and any runtime warnings.
  - Run `python3 run.py --check --all` once and record baseline result (informational; sandbox compatibility is not a final requirement).
  - Inspect `skyfleet/engine.py`, `validator.py`, `scoring.py`, `helpers.py` for exact APIs needed later.
- **Deliverables:** `docs/PROGRESS.md` first entry; no source changes required.
- **Acceptance:** venv Python is 3.12; baseline runs complete; baseline scores recorded.
- **Handoff:** document exact commands/results and environment package versions in `PROGRESS.md`.

### WP-02 — Shared runtime types and utilities
- **Depends on:** WP-01
- **Purpose:** Establish stable internal interfaces for all later modules.
- **Tasks:**
  - Create `rl/__init__.py`.
  - Create `rl/types.py` with plain dataclasses/type aliases (standard library only) for candidates, tasks, plans, predictions, and action validation results.
  - Create `rl/utils.py` for deterministic tie-breaking, clamping, geometry wrappers around `skyfleet.helpers`, and action validation helpers.
  - Add unit tests in `tests/test_utils.py`.
- **Deliverables:** `rl/__init__.py`, `rl/types.py`, `rl/utils.py`, `tests/test_utils.py`.
- **Acceptance:** tests pass; modules import with stdlib + numpy only; no scenario JSON reads.
- **Handoff:** document public functions/dataclasses in `PROGRESS.md`; later WPs must import these rather than duplicating.

### WP-03 — Analytic forward model
- **Depends on:** WP-02
- **Purpose:** Predict wind, storm drift/surge, NFZ windows, blackout windows, ETA, battery costs, and hazard exposure from online `config`/`state`.
- **Tasks:**
  - Implement `rl/forward_model.py` with a `WorldPredictor` that updates from each tick `state`.
  - Predict futures using available forecast/hazard warnings; persistence beyond forecast horizon; conservative handling for unknown future NFZs/blackouts.
  - Implement wind-compensated position/ETA estimation, storm/NFZ route intersection checks, battery drain/crash feasibility checks (strict drain-before-dock), pad availability/blackout awareness, perishable freshness forecast.
  - Write tests comparing predicted one-step motion/battery/hazard outcomes against `SimulationEngine` rollouts over multiple ticks; test no-forecast fallback and surge ramp behavior.
- **Deliverables:** `rl/forward_model.py`, `tests/test_forward_model.py`.
- **Acceptance:** forward model passes deterministic comparison tests within small tolerance; handles all public scenario configs; runtime pure stdlib+numpy.
- **Handoff:** document prediction API and modeling assumptions in `PROGRESS.md`.

---

## Phase 1 — Simulation, Scenario Generation, Reward, Evaluation

### WP-04 — Training environment wrapper
- **Depends on:** WP-03
- **Purpose:** Wrap `skyfleet.engine.SimulationEngine` for training/evaluation without touching runtime controller logic.
- **Tasks:**
  - Implement `rl/env.py`: load scenario dict/JSON (training only), `reset(seed)`, `step(actions)`, observation extraction matching `decide(state)` observations plus training-only reward info.
  - Provide action validity filtering/validation consistent with engine; expose per-tick event deltas (deliveries, crashes, NFZ violations, invalid actions, battery used, useful work, order statuses).
  - Include deterministic seeding and support both single and batch env execution appropriate for PPO rollouts.
  - Tests in `tests/test_env.py`: reset determinism, step matches direct engine state, action validation events, reward info availability.
- **Deliverables:** `rl/env.py`, `tests/test_env.py`.
- **Acceptance:** two resets with same seed produce identical trajectories; wrapper observations match engine `get_observation()` fields needed by controller.
- **Handoff:** document env API, step return structure, and scenario source paths in `PROGRESS.md`.

### WP-05 — Randomized scenario generator
- **Depends on:** WP-04
- **Purpose:** Produce diverse training/validation scenarios for generalization.
- **Tasks:**
  - Implement `rl/scenario_gen.py` generating valid scenario JSON-compatible dicts: hubs/pads, budgets/fleet sizes, storms/surges, wind schedules, NFZs, blackouts, recon zones, orders/hidden orders, perishables, priorities, deadlines.
  - Match distributions observed in public scenarios and hidden-map notes (tighter budgets, heavier cargo, pad shortages, relays, larger recon, 145–205 orders).
  - Define fixed train/validation seeds and helpers to sample batches; ensure generated scenarios pass engine validation and have feasible budgets/default fleets.
  - Tests in `tests/test_scenario_gen.py`: schema keys, budget feasibility, deterministic seed sampling, variety across seeds.
- **Deliverables:** `rl/scenario_gen.py`, `tests/test_scenario_gen.py`.
- **Acceptance:** generated scenarios run in `rl/env.py` without errors; fixed held-out validation seeds are reproducible.
- **Handoff:** record generator distribution parameters, seed ranges, and validation seed list in `PROGRESS.md`.

### WP-06 — Reward decomposition and shaping
- **Depends on:** WP-04
- **Purpose:** Implement the confirmed reward system.
- **Tasks:**
  - Implement `rl/rewards.py` with exact event-score decomposition (delivery value, on-time SLA, early bonus, late grace 50%, safety penalties, terminal efficiency, terminal reconciliation to official score).
  - Add optional potential-based and annealed shaping (opportunity/progress/recon/readiness potentials, deadline-miss penalty, small battery-drain penalty) controlled by config so shaping can be disabled/annealed.
  - Support per-drone event attribution for sequential decisions and tick-level rewards.
  - Tests in `tests/test_rewards.py`: episode summed core reward equals official `compute_scenario_score` (within rounding), edge cases (no deliveries, crash/NFZ/invalid), freshness/late/early formulas, shaping zero at disabled weight.
- **Deliverables:** `rl/rewards.py`, `tests/test_rewards.py`.
- **Acceptance:** exact alignment test passes; no reward for relay/scan/charge/idle-only behavior in core rewards.
- **Handoff:** document reward config fields and shaping schedule in `PROGRESS.md`.

### WP-07 — Evaluation and profiling harness
- **Depends on:** WP-04, WP-05, WP-06
- **Purpose:** Repeatable scoring/CPU measurement across public and randomized validation suites.
- **Tasks:**
  - Implement `rl/eval.py` CLI: evaluate a controller class/module on selected public scenarios and validation scenario suite; report per-scenario score, components, crashes, NFZ hits, invalid actions, CPU/wall ms, aggregate `0.70*avg + 0.30*min`.
  - Include deterministic evaluation mode and JSON/markdown summary option; verify runtime dependency check (warn/fail if runtime imports non-stdlib/numpy).
  - Add a stub/test mode using current `bot.py` and a dummy controller.
  - Tests in `tests/test_eval.py` for aggregation math and deterministic repeated runs.
- **Deliverables:** `rl/eval.py`, `tests/test_eval.py`.
- **Acceptance:** `venv/bin/python -m rl.eval --public` works and reproduces baseline `run.py --all` scores.
- **Handoff:** document eval CLI flags and baseline table in `PROGRESS.md`.

---

## Phase 2 — Planner and Heuristic Baseline

### WP-08 — Candidate generation and action masking
- **Depends on:** WP-03, WP-04
- **Purpose:** Generate feasible candidate macro-actions per drone with validity masks.
- **Tasks:**
  - Implement `rl/candidates.py`: for each drone generate candidate tasks/actions (deliver order, load batch at hub, go to hub for pickup, relay unload, charge, scan recon, evade hazard, reposition/idle) with features for policy/reward use.
  - Use forward model to prune infeasible candidates (payload, range, battery/crash margin, hub power, storm/NFZ exposure).
  - Provide shared reservation/masking across sequential drone decisions (claimed orders, pads, same-tick relay handoff rules, draft-order awareness).
  - Tests in `tests/test_candidates.py`: masks exclude invalid/unsafe candidates; no duplicate claims; every mask non-empty when a drone exists (idle fallback).
- **Deliverables:** `rl/candidates.py`, `tests/test_candidates.py`.
- **Acceptance:** all generated candidates pass `validate_tick_actions` when expanded; mask consistency tested.
- **Handoff:** document candidate schema and mask semantics in `PROGRESS.md`.

### WP-09 — Motion planner
- **Depends on:** WP-08
- **Purpose:** Expand candidate tasks into valid low-level actions/routes under wind and hazards.
- **Tasks:**
  - Implement `rl/motion_planner.py`: time-dependent waypoint/route evaluation with wind compensation; storm/NFZ avoidance/detours; charging/blackout-aware routing; battery margin checks including strict drain-before-dock; coordination with pad reservations.
  - Support expansion of task to one-tick action dicts (MOVE coordinates, LOAD/UNLOAD/DELIVER/CHARGE/IDLE) with `debug_label`.
  - Tests in `tests/test_motion_planner.py`: planned routes avoid active hazards when possible; battery feasibility never violates strict crash check; expansion produces valid engine actions.
- **Deliverables:** `rl/motion_planner.py`, `tests/test_motion_planner.py`.
- **Acceptance:** tests pass on public configs and hazard edge cases; deterministic tie-breaking.
- **Handoff:** document planner algorithm, safety margins, and failure fallbacks in `PROGRESS.md`.

### WP-10 — Long-horizon task scheduler
- **Depends on:** WP-08, WP-09
- **Purpose:** Shared scheduler producing coherent multi-drone task assignments.
- **Tasks:**
  - Implement `rl/scheduler.py`: rolling-horizon beam search/auction + local improvement over orders/tasks using forward-model time-dependent costs and score weights (delivery value, SLA urgency, early bonus, freshness, energy efficiency, safety).
  - Handle relays, recon zone scanning priority, charging needs, hazard avoidance/replanning on new orders/events; maintain plan/reservation state across ticks.
  - Emit per-drone ordered candidate tasks compatible with `rl/candidates.py`.
  - Tests in `tests/test_scheduler.py`: no order double-assignment; deterministic output; re-plans when new high-priority order/hazard appears; respects CPU budget on sample scenario.
- **Deliverables:** `rl/scheduler.py`, `tests/test_scheduler.py`.
- **Acceptance:** scheduler + planner generates valid complete tick actions on all public scenarios within per-tick budget.
- **Handoff:** document scheduler API/state and heuristic scoring weights in `PROGRESS.md`.

### WP-11 — Controller wiring and rule-based baseline policy
- **Depends on:** WP-10
- **Purpose:** Wire forward model + scheduler + motion planner into `bot.py` with a simple deterministic policy over candidates (no RL yet).
- **Tasks:**
  - Implement `rl/controller.py` (or runtime adapter) implementing the `SkyFleetController` lifecycle (`select_fleet` default/basic, `__init__`, `decide`), plus a rule-based candidate scorer (priority/deadline/freshness/energy/safety).
  - Update `bot.py` to import/use the runtime adapter while preserving runnable fallback.
  - Ensure sequential per-drone decision/masking and safety validation before returning actions.
  - Tests: smoke test full 240-tick runs on all public scenarios; no fatal errors.
- **Deliverables:** `rl/controller.py`, updated `bot.py`, `tests/test_controller.py`.
- **Acceptance:** `python3 run.py --all --no-snapshots` completes with valid actions and non-zero score; evaluation harness reports CPU limits; runtime imports stdlib+numpy only.
- **Handoff:** record baseline heuristic scores and CPU/tick stats in `PROGRESS.md`.

### WP-12 — Heuristic baseline validation and tuning
- **Depends on:** WP-11
- **Purpose:** Stabilize and tune the non-RL baseline before RL training.
- **Tasks:**
  - Tune scheduler/candidate/motion weights, battery margins, relay/recon/charge thresholds using evaluation on public + validation suite.
  - Fix crashes, NFZ violations, invalid actions, and CPU hotspots; profile with eval harness.
  - Add regression tests for discovered edge cases.
- **Deliverables:** tuned runtime config/defaults, updated tests.
- **Acceptance:** zero crashes/invalid actions on all public scenarios (or documented unavoidable exceptions); CPU comfortably under limits; record public composite and validation composite.
- **Handoff:** store baseline scores/table and tuned decisions in `PROGRESS.md`.

---

## Phase 3 — Policy Network and RL Training

### WP-13 — Feature encoding and NumPy policy/value network
- **Depends on:** WP-08, WP-11
- **Purpose:** Define stable observation/candidate features and an inference-only NumPy network.
- **Tasks:**
  - Implement `rl/features.py`: deterministic feature extraction for global state, drone state, candidates, masks; fixed normalization/scaling independent of map size/order counts.
  - Implement `rl/policy.py`: NumPy MLP/trunk scoring candidate features plus value head; supports variable candidate counts per drone with masks; no torch import at runtime.
  - Implement weight save/load/export format: `rl/weights/policy.npz` and/or generated `rl/weights.py` (no pickle); include compatibility/version metadata.
  - Tests in `tests/test_policy.py`: shapes with variable candidates/masks, deterministic output, masked softmax/argmax excludes masked candidates, export/import round-trip.
- **Deliverables:** `rl/features.py`, `rl/policy.py`, `rl/weights/` export utilities, tests.
- **Acceptance:** inference forward pass works with random initial weights; runtime pure stdlib+numpy; latency well under CPU budget.
- **Handoff:** document feature vector layout, network architecture, weight format in `PROGRESS.md`.

### WP-14 — PyTorch PPO training pipeline
- **Depends on:** WP-05, WP-06, WP-07, WP-13
- **Purpose:** Build training infrastructure for masked PPO.
- **Tasks:**
  - Implement `rl/train.py` with PyTorch policy/value network mirroring NumPy inference architecture, masked candidate logits, sequential per-drone action selection, rollout buffer with ragged candidates/masks, GAE, PPO clipped loss, entropy bonus, checkpointing.
  - Support training/eval split with fixed seeds, reward config (shaping anneal), logging metrics/checkpoints to `training/`.
  - Add smoke tests in `tests/test_train.py` using a tiny synthetic env/rollout (skip gracefully if torch unavailable? torch is in venv).
  - Include export function from torch checkpoint to NumPy weights artifact.
- **Deliverables:** `rl/train.py`, `training/` checkpoint/log paths, `tests/test_train.py`.
- **Acceptance:** smoke training loop runs, loss finite, export→NumPy inference matches PyTorch logits within tolerance.
- **Handoff:** document training commands, configs, checkpoint/export paths, and smoke results in `PROGRESS.md`.

### WP-15 — First PPO training run and controller integration
- **Depends on:** WP-14
- **Purpose:** Train an initial masked PPO policy and wire it into runtime inference.
- **Tasks:**
  - Train on randomized scenarios with curriculum (short/ simpler maps first if needed); use exact reward decomposition + annealed shaping.
  - Export best checkpoint to runtime weights; update controller to select among scheduler/planner candidates via masked PPO policy (deterministic argmax for eval), keeping rule-based fallback safe.
  - Validate action masks/validity and that policy improves over heuristic baseline on training/validation samples.
- **Deliverables:** initial runtime weights artifact, controller policy integration, evaluation report.
- **Acceptance:** `rl.eval` public/validation results recorded; policy performs at least baseline on average (or documented initial result); CPU limits respected.
- **Handoff:** document training config, checkpoint/weights paths, evaluation table, and next tuning priorities in `PROGRESS.md`.

### WP-16 — Tuning, generalization, and worst-map improvement
- **Depends on:** WP-15
- **Purpose:** Improve policy/training across unseen maps with focus on worst-map performance.
- **Tasks:**
  - Iterate on PPO hyperparameters, reward shaping schedule, curriculum, candidate richness, and domain randomization.
  - Add worst-map-focused sampling/auxiliary loss if needed; evaluate on fixed held-out validation suite and public maps.
  - Profile/tune runtime CPU; ensure deterministic eval.
  - Add regression tests for policy integration and key generalization scenarios.
- **Deliverables:** tuned configs, trained weights, evaluation report.
- **Acceptance:** documented improvement over heuristic baseline and previous WP-15 checkpoint on public + held-out composite (`0.70*avg+0.30*min`); no CPU limit violations.
- **Handoff:** record final training config, weights path, score tables, and known weaknesses in `PROGRESS.md`.

---

## Phase 4 — Fleet Recruiter

### WP-17 — Tick-0 fleet recruiter
- **Depends on:** WP-07, WP-16
- **Purpose:** Choose fleet composition and home hubs at tick 0 within budget and CPU limit.
- **Tasks:**
  - Implement `rl/recruiter.py`: enumerate/prune valid drafts and hub allocations from `config` only; evaluate with fast surrogate/heuristic rollout or cheap simulator evaluation; optional learned prior/table trained across randomized maps.
  - Integrate into `select_fleet(config)` with strict budget/max-size validation and fallback to safe draft; keep `select_fleet` stateless.
  - Ensure `select_fleet + __init__ <= 5,000 ms` CPU across test cases.
  - Tests in `tests/test_recruiter.py`: valid drafts, budget respected, deterministic, time budget on public + synthetic configs.
- **Deliverables:** `rl/recruiter.py`, tests, integrated `select_fleet`.
- **Acceptance:** recruiter improves or matches baseline fleet on validation composite; CPU limit verified.
- **Handoff:** document recruiter method, evaluation results, CPU timings, and any model artifact in `PROGRESS.md`.

---

## Phase 5 — Hardening and Finalization

### WP-18 — Hardening, edge cases, and final acceptance
- **Depends on:** WP-17
- **Purpose:** Final robustness, determinism, performance, and packaging verification.
- **Tasks:**
  - Add/verify edge-case handling tests: recon zones/hidden orders, relays, blackouts, pad shortages, perishables, storm surges, NFZ warnings, no-order/degenerate cases, late-expiring orders.
  - Verify deterministic repeated runs (seeds fixed, tie-breakers explicit).
  - Run CPU profiling across all public + synthetic validation scenarios; confirm limits (`init+draft <=5s`, total decide `<=30s`, single tick `<=2s` wall).
  - Confirm runtime controller uses only stdlib + NumPy and never reads scenario JSONs; test imports/dependency audit.
  - Final full evaluation report + update `PROGRESS.md` with final decisions, score tables, known limitations, and run commands.
- **Deliverables:** final tests, final weights/config, documented final evaluation.
- **Acceptance:** all acceptance criteria from prior WPs still pass; final public/validation results recorded; no runtime JSON reads; CPU limits met; `python3 -m py_compile bot.py` passes.
- **Handoff:** project complete; `docs/PROGRESS.md` contains full history of decisions and results.

---

## Phase 6 — V2 Storm/NFZ/Recon/Heavy-Aware Model

### WP-19 — V2 feature schema and initial retrained weights
- **Depends on:** WP-18
- **Purpose:** Start v2 by retraining policy weights first (user-confirmed order) with v2 feature/versioning and training configuration; preserve v1 weights.
- **Tasks:**
  - Define v2 feature schema/version (`FEATURE_VERSION = 3` or explicit v2 metadata): include storm/surge route exposure expectations, reserve/alternate-pad reachability, NFZ route-progress signals, recon post-scan pickup/payload-fit context, and heavy payload/role information needed by later planner/scheduler work.
  - Keep runtime weight loader backward-incompatible safely (v1 archived; incompatible weights fall back to heuristic only if explicitly absent/corrupt).
  - Update training curriculum/domain randomization for storm-over-hub/pad, storm-crossing missions, mid-route NFZ warnings, recon-followed pickups, and mixed/heavy fleet drafts; keep exact official reward alignment and annealed shaping only (no reward for storm avoidance or heavy purchase by itself).
  - Run initial v2 PPO training on randomized maps with the confirmed v2 training budget: **125 iterations × 4 PPO epochs** (`--iterations 125 --ppo-epochs 4`), from fresh initialization (v2 feature schema is incompatible with v1 checkpoints); export candidate v2 weights, checkpoint, and metrics; compare determinism/finite metrics and baseline behavior.
  - Add tests for v2 feature dimensions/version/metadata, training smoke, and weight compatibility.
- **Deliverables:** updated `rl/features.py`/training config, archived v1 weights, candidate v2 weights/checkpoints/logs, tests.
- **Acceptance:** v2 weights load and run deterministically with recorded public/validation evaluation, CPU limits respected, training reproducible; v1 remains preserved; initial v2 training runs 125 iterations × 4 PPO epochs.
- **Handoff:** document feature additions, training config, artifacts, and initial results in `PROGRESS.md`; pass schema/weights to WP-20.

### WP-20 — Storm-aware route simulator and motion planner v2
- **Depends on:** WP-19
- **Status:** DONE (see `docs/PROGRESS.md`)
- **Purpose:** Replace storm-as-hard-blocker behavior with exact soft-cost routing and forward NFZ course correction.
- **Tasks:**
  - Implement multi-tick route simulation with predicted wind/storm drift/surge expansion, per-tick speed/drain (`0.55x` speed, `2.4x` storm drain), strict battery/crash reserve to a safe pad, and alternate-pad reachability.
  - Replace `MotionConfig.storm_penalty = 300` and greedy storm-detour rings with mission-aware route selection: storm crossing allowed when feasible and better than detour/alternate pad; storm costs are physical energy/time/freshness penalties, not hard rejection.
  - Replace greedy one-step NFZ ring selection with forward route planning (e.g., visibility graph/A* / tangent waypoints) + persistent route/progress or hysteresis; mid-route NFZ warnings/activation cause immediate forward tangent detour, never backtracking to pickup/origin. Keep NFZ hard-avoid (zero violations).
  - Update `MotionPlanner.expand_candidate`/fallbacks so infeasible mid-flight routes choose the best safe reachable pad/continuation instead of panic `IDLE`/charge.
  - Add route-simulation and planner tests: storm over hub/pad leave→pickup→cross→alternate pad, en-route storm continue/divert depending reserve, expanding surge, NFZ mid-route forward correction, storm+NFZ combination, no crashes.
- **Deliverables:** updated `rl/forward_model.py`, `rl/motion_planner.py`, tests.
- **Acceptance:** regression behaviors pass; zero crashes/NFZ violations/invalid actions; route simulation matches engine on short rollouts; runtime CPU limits verified.
- **Handoff:** document route API/assumptions and test/eval results in `PROGRESS.md`.

### WP-21 — Mission scheduler v2 and recon continuation
- **Depends on:** WP-20
- **Status:** DONE (see `docs/PROGRESS.md`)
- **Purpose:** Plan missions as safe energy chains: storm crossing, recon pickup continuation, payload/heavy assignment, no panic abort.
- **Tasks:**
  - Evaluate mission chains `current -> pickup -> deliver -> safe pad` with conservative storm/surge/wind forecast reserves; no-crash constraint dominates; require feasible reserve to a safe online pad (or dock fallback).
  - Allow charging/pads under storms when operationally possible; choose alternate pad if storm/blackout/outage blocks charging; charge only when no productive mission is feasible or reserve demands it.
  - Post-recon continuation: after scan, evaluate newly revealed orders at origin hubs with payload fit and conservative energy plan; scout picks/delivers before charging if feasible; delegate heavy/large orders to runner/heavy or plan relay; no automatic pad return.
  - Payload-aware assignment: heavy handles heavy/batched orders; scouts/runners handle small/fast orders; avoid heavy on low-value long trips; support relays when useful.
  - Implement task continuation/hysteresis so touching a storm en route does not abort a mission while reserve remains feasible; divert only when projected reserve/crash limit requires.
  - Add tests: storm-over-pad mission, en-route storm continuation/divert, recon scan→pickup before charge, heavy-order assignment, blackout/alternate pad, payload limits, conservative reserve with surge uncertainty.
- **Deliverables:** new `rl/missions.py` (two-tier mission-chain evaluator), updated `rl/scheduler.py`, candidate/controller integration, `tests/test_mission_scheduler.py` + scheduler/controller/eval tests.
- **Acceptance:** all targeted tests pass, zero crashes/NFZ/invalid on public+validation, deterministic and CPU limits respected.
- **Handoff:** document mission-chain API, conservative-reserve assumptions, and metrics in `PROGRESS.md`.
- **Implementation note (DONE 2026-12-31):** mission-chain evaluator + scheduler v2 implemented; see `docs/PROGRESS.md` WP-21 entry for API, user-confirmed choices, metrics, and handoff to WP-22.

### WP-22 — Adaptive recruiter v2 with heavy soft guarantee
- **Depends on:** WP-21
- **Status:** DONE (see `docs/PROGRESS.md`)
- **Purpose:** Replace the no-HEAVY recruiter prior with an adaptive config-only composition surrogate including heavy drones.
- **Tasks:**
  - Remove default `heavy_utility=0` ban; build config-only surrogate estimating payload demand/order-weight prior, batching value, speed/battery/cost, hub/pad layout, and fleet-size/budget constraints.
  - Enforce soft guarantee: include at least one `HEAVY` when a valid heavy-inclusive draft fits budget/max fleet size, while preserving adaptive composition/hub allocation and strict validation/fallback.
  - Tune against public + held-out validation + synthetic configs; evaluate heavy-inclusive drafts vs v1 no-heavy across score, safety, determinism, CPU (`select_fleet + __init__ <=5,000 ms`).
  - Add tests for heavy inclusion on public configs, budget/max-size, determinism, fallback, time budget; include mixed/heavy drafts in policy evaluation/training handoff for WP-23.
- **Deliverables:** updated `rl/recruiter.py`, tests, evaluation report.
- **Acceptance:** adaptive recruiter with soft heavy guarantee improves or matches validation composite vs prior v2/v1; public drafts include heavy where feasible; CPU limit verified; zero safety regressions.
- **Handoff:** document recruiter method/results/artifacts in `PROGRESS.md`.

### WP-23 — V2 alignment retrain, hardening, and final acceptance
- **Depends on:** WP-22
- **Status:** DONE (see `docs/PROGRESS.md` — v2 complete)
- **Purpose:** Align v2 policy weights with final planner/scheduler/recruiter/mask and verify full v2 behavior and safety.
- **Tasks:**
  - Retrain/fine-tune v2 weights against final route simulator, scheduler mission chains, candidate masks, and recruiter distribution (including mixed/heavy fleets); export final runtime weights and archive prior artifacts.
  - Add complete regression suite for v2 findings: storm semantics/crossing, NFZ forward course correction, recon continuation with conservative surge plan, heavy recruitment/usage, no-crash reserves, determinism, runtime no scenario JSON reads/audit.
  - Run full public + validation evaluation, CPU profiling (`init+draft<=5s`, total decide<=30s, max tick wall<=2s), dependency audit, and compare v1 against v2; record known limitations.
  - Update `docs/PLAN.md`, `README.md`, `AGENT.md`, `docs/PROGRESS.md` consistent with final v2 behavior and commands.
- **Deliverables:** final v2 tests/weights/config/evaluation report; updated docs.
- **Acceptance:** all prior WP acceptance criteria pass; targeted v2 behaviors pass; zero crashes/NFZ violations/invalid actions on public+validation; CPU limits met; `python3 -m py_compile bot.py` passes; deterministic repeated runs verified.
- **Handoff:** v2 complete; full history and final commands in `docs/PROGRESS.md`.
- **Implementation note (DONE 2027-01-02):** final alignment retrain, v2 regression suite, NFZ-evasion/emergency warning-pad hardening, full public/validation/v2-stress evaluation, CPU/determinism/audit verification, v1 comparison and final docs completed; see `docs/PROGRESS.md` WP-23 entry for exact metrics and artifacts.

---

## WP Summary Table

| WP | Phase | Title | Main Outputs |
|---|---|---|---|
| WP-01 | 0 | Environment & baseline verification | PROGRESS baseline |
| WP-02 | 0 | Shared runtime types & utilities | `rl/types.py`, `rl/utils.py` |
| WP-03 | 0 | Analytic forward model | `rl/forward_model.py` |
| WP-04 | 1 | Training env wrapper | `rl/env.py` |
| WP-05 | 1 | Randomized scenario generator | `rl/scenario_gen.py` |
| WP-06 | 1 | Reward decomposition & shaping | `rl/rewards.py` |
| WP-07 | 1 | Evaluation & profiling harness | `rl/eval.py` |
| WP-08 | 2 | Candidate generation & masking | `rl/candidates.py` |
| WP-09 | 2 | Motion planner | `rl/motion_planner.py` |
| WP-10 | 2 | Long-horizon scheduler | `rl/scheduler.py` |
| WP-11 | 2 | Controller wiring & rule baseline | `rl/controller.py`, `bot.py` |
| WP-12 | 2 | Heuristic validation & tuning | tuned baseline |
| WP-13 | 3 | Feature encoding & NumPy policy net | `rl/features.py`, `rl/policy.py` |
| WP-14 | 3 | PyTorch PPO training pipeline | `rl/train.py` |
| WP-15 | 3 | First PPO training & integration | runtime weights + integrated policy |
| WP-16 | 3 | Tuning & generalization | tuned weights/configs |
| WP-17 | 4 | Tick-0 fleet recruiter | `rl/recruiter.py`, `select_fleet` |
| WP-18 | 5 | Hardening & final acceptance | tests + final evaluation |
| WP-19 | 6 | V2 feature schema & initial retrained weights | v2 features/weights/tests |
| WP-20 | 6 | Storm-aware route simulator & motion planner v2 | route/planner + tests |
| WP-21 | 6 | Mission scheduler v2 & recon continuation | `rl/missions.py`, scheduler/candidates/controller + tests |
| WP-22 | 6 | Adaptive recruiter v2 with heavy soft guarantee | recruiter v2 + tests |
| WP-23 | 6 | V2 alignment retrain, hardening & final acceptance | final v2 weights/tests/eval |
