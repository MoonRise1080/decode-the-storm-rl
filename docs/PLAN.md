# Decode the Storm — RL Agent Plan

## 1. Goal and Constraints

Build an RL agent (`SkyFleetController`) that plays Decode the Storm and maximizes the official scenario score.

- The live event is over: ignore event submission/security restrictions **except** the CPU/wall-clock limits.
- **Runtime time limits:**
  - `select_fleet` + `__init__`: `<= 5,000 ms` CPU time
  - Total `decide()` per 240-tick scenario: `<= 30,000 ms` CPU time (~125 ms/tick average)
  - Single-tick wall-clock cap: `<= 2,000 ms`
- **Online information only:** the controller must use only `config` and per-tick `state`. **Never read scenario JSON files at runtime.**
- **Generalization:** the agent must work on unseen maps, not just the four public scenarios.
- **No version control actions:** do not run git commands or modify VCS state unless the user explicitly asks.

## 2. Game Summary

- 240 ticks, map `1000 x 1000`, up to 14 drones.
- Tick 0: `select_fleet(config)` returns 1–14 `{drone_class, home_hub}` drafts within `fleet_budget`.
- **The fleet is fixed at tick 0.** No mid-run purchases, class changes, or home-hub reassignment; crashed drones are lost permanently. Draft order determines drone IDs and execution order.
- Drones: `SCOUT` (80 credits), `RUNNER` (110), `HEAVY` (150), with class-specific speed, payload, battery, drain, and sensor radius.
- Actions: `MOVE`, `LOAD`, `UNLOAD` (relay), `DELIVER`, `CHARGE`, `IDLE`.
- Mechanics: wind drift, wind-coupled surging storms, dynamic NFZs, hub power blackouts, perishable freshness decay, hub-to-hub relays, passive recon zones unlocking hidden orders.
- Scoring per scenario: `1000` base + up to `+60` uncapped early bonus:
  - `delivery_value` 450 (freshness-adjusted; late grace at 50%)
  - `ontime_sla` 250
  - `energy_efficiency` 175 (`eff_raw / (eff_raw + 32) * coverage_factor`)
  - `fleet_safety` 125 (crash -20%, NFZ hit -5%, invalid action -0.4%; 0 with no deliveries)
  - `early_bonus` +60 for fast CRITICAL/URGENT deliveries
- Multi-map aggregation: `0.70 * Average + 0.30 * Worst`.
- Partial observability: future orders and hidden recon-zone orders are not visible until spawned/unlocked; wind forecast is 20 ticks; storms show surge warning/target radius; NFZs and blackouts appear ~15 ticks before activation. Everything else is deterministic and known.

## 3. Confirmed Architecture

Hybrid model-based planning + RL:

```text
Config/State
   ├─> WorldPredictor (exact analytic forward model)
   ├─> FleetRecruiter (tick-0 fleet + home hubs)
   ├─> MissionEvaluator (two-tier safe mission-chain evaluation)
   ├─> TaskScheduler (long-horizon mission-chain assignment)
   ├─> MotionPlanner (time-dependent routes/hazard avoidance)
   └─> Masked PPO Policy/Value Net over planner candidates
              └─> validated action list per tick
```

### 3.1 Forward Model / Environment Prediction

Analytic deterministic forward model reconstructed from `config` + `state` (no learned predictor needed):

- **Wind:** hold/interpolate `wind_forecast`; assume persistence beyond forecast horizon.
- **Storms:** drift from storm velocity + wind coupling; predict surge radius ramps from `target_radius` using warning status.
- **NFZs:** exact windows while visible; conservative handling before warnings.
- **Blackouts:** per-hub `blackout_in`/`blackout_end` plus warning windows.
- **Drone state:** wind drift, storm/NFZ speed and drain multipliers, strict crash-before-dock battery check, pad contention, perishable freshness.
- Validate the predictor by comparing predicted trajectories against `skyfleet.engine` rollouts.

### 3.2 Fleet Recruiter (tick 0 only)

- Runs once in `select_fleet(config)`; receives static config only (no orders).
- Enumerates/prunes valid class compositions and home-hub allocations within budget, evaluated with a fast surrogate/rollout inside the 5,000 ms init+draft CPU budget.
- Learns/optimizes a prior over map features (hub layout, pads, hazards, recon zones, budget) for generalization.
- Reward/objective: true scenario score (official score has **no bonus for unspent budget**, so leftover credits matter only as a constraint; do not sacrifice score for unspent budget unless explicitly desired).
- **WP-22 adaptive recruiter v2 implementation (`rl/recruiter.py`):** config-only surrogate features (biome/default-fleet/recon heavy-order prior, hub/pad/spread layout, batching pressure, budget-per-slot scarcity/slot pressure, per-class speed/payload/endurance/cost physical index) drive effective SCOUT/RUNNER/HEAVY utilities and composition selection; soft guarantee keeps at least one `HEAVY` whenever a valid heavy-inclusive composition fits budget/max fleet size, before ranked pad-weighted hub allocation and strict draft validation/fallback. `NO_HEAVY_RECRUITER_CONFIG` preserves the historical no-HEAVY control for training-mix comparisons.

### 3.3 Shared Scheduler (long-horizon)

- One global task board and rolling-horizon plan: orders, deadlines/freshness, relays, recon scans, charging, hazard avoidance.
- Produces a small set of feasible candidate macro-actions per drone each tick.
- Enforces global coordination: no duplicate order claims/reservations, pad reservations, same-tick relay ordering, draft-order dependencies.
- Default algorithm: rolling-horizon beam search / auction + local improvement using time-dependent predicted costs.
- **WP-21 mission-chain scheduler implementation (`rl/missions.py`, `rl/scheduler.py`):**
  - Evaluates `current -> pickup hub -> deliver order(s) -> safe pad` chains using a two-tier strategy: fast conservative wind/storm-drift/surge/NFZ-aware direct-leg estimates rank all proposals, then top-K (`mission_top_k=2`) productive proposals per drone are validated with full multi-tick `MotionPlanner.evaluate_route` simulation and cached.
  - Aligned reserve guard: `energy * 1.25 + min(20, max(6, 0.20 * max_battery))` to a safe non-NFZ pad; powered/storm-free pads are preferred, while storm-covered/outage pads remain valid dock fallbacks.
  - Storms are soft physical hazards: storm crossing is allowed when the full chain remains reserve-feasible; en-route storm contact continues the mission; only projected reserve/crash limit triggers safe-pad diversion.
  - Recon continuation tracks recent scans and attributes newly revealed orders to the scanning drone; feasible pickup/delivery chains take precedence over charging, while heavy orders beyond payload capacity delegate to capable runners/heavies.
  - Payload/heavy role assignment: HEAVY prioritizes heavy-cargo orders and batches; scouts/runners handle light/fast orders; low-value long heavy trips are penalized; mission-aware one-hop relay handoff is supported.
  - Charging policy: charge proposals only when no productive chain is feasible or reserve demands it; charging under storms is allowed; powered alternate pads are preferred over outage waits; mission continuation hysteresis is idempotent across repeated same-tick scheduling.
  - Controller policy masks follow scheduled productive/safety tasks when safe matching candidates exist and filter unscheduled productive candidates on idle/reposition/charge tasks.

### 3.4 Motion Planner

- Expands chosen tasks into exact low-level actions (waypoints/coordinates, load/deliver/charge).
- Time-dependent routing with wind compensation, moving storm/NFZ avoidance, battery margin and strict crash checks, blackout-aware charging.
- Every action is validated before returning (coords finite/in bounds, range `<=25`/`<=20`, payload, availability) so invalid actions and preventable crashes/NFZ hits are filtered by masks.
- `evaluate_route` accepts optional `reserve_margin` / `reserve_energy_factor` overrides for mission-chain validation and reuses the selected plan simulation result; default behavior remains the WP-20 per-tick reserve guard.

### 3.5 Central Controller and Policy/Value Network

- One central `SkyFleetController`; no independent per-drone agents.
- **Shared scheduler:** single plan and reservation state for all drones.
- **One policy/value net:** shared parameters across all drones/candidates:
  - shared encoder/trunk over global state + current drone features + candidate features,
  - sequential autoregressive decisions in draft order (mounting masks as orders/hubs/pads are claimed),
  - PPO actor head outputs masked logits over candidates; critic head outputs state value.
- **Task continuation masks:** when the scheduler has a productive/safety mission with safe matching candidates (deliver/load/pickup/scan/unload/evade/reserve-charge), policy selection follows that task; on idle/reposition/charge tasks, unscheduled productive candidates are filtered so the policy cannot start a chain the scheduler rejected as unsafe/infeasible.
- **Masked PPO is the primary RL algorithm** (variable candidate sets, long horizon, stable on-policy learning). Masked Double/Dueling DQN is optional for per-drone candidate scoring or as a learned value scorer for search.

### 3.6 V2 Findings and Confirmed Requirements

User-confirmed v2 direction (2026-12-30). **Primary objective: zero crashes.** Safety/reserve constraints dominate opportunistic mission behavior.

- **Storm and storm surge semantics (corrected understanding):**
  - Storms/surges are **soft time and battery hazards**, not instant crashes. Inside a storm, speed is multiplied by `0.55`; movement segments intersecting storm circles, plus hover/deliver inside a storm, apply the `2.4x` battery-drain multiplier. A drone crashes only when battery drain actually exhausts its battery (strict drain-before-dock rule). Storm surge changes the radius over time and therefore speed/drain exposure; it does not directly crash a drone.
  - Planning must simulate future storm drift and surge radius expansion with `WorldPredictor` and evaluate per-tick energy/time on a full mission chain. Crossing/hovering in a storm is allowed when the planned route remains battery/reserve-safe; avoid storms only when a detour/alternate pad is safer or crossing violates reserve.
  - When a storm covers a hub/pad, drones must still evaluate feasible missions (e.g., leave pad, collect nearby package, cross storm, reach another safe pad) instead of stopping/charging indefinitely. Storm contact en route must not trigger an automatic panic return to a pad; continue the mission while reserve remains feasible, otherwise divert to the best reachable safe pad.
- **NFZ routing (hard constraint):**
  - NFZs remain hard-avoided with zero violations (warning and active zones both respected).
  - When an NFZ warning/activation appears mid-route, the drone must course-correct immediately by taking the forward tangent/route around the zone from its current position. It must not backtrack to the pickup point/origin before taking a different path.
  - Router needs persistent waypoint/route progress, multi-step detour planning (visibility graph / A* / tangent route, not remaining greedy one-step ring selection), and replanning only when hazards/state change; progress direction is preserved.
- **Recon mission continuation:**
  - Recon-capable drones have cargo capacity and should not automatically return to a pad after scanning.
  - After a recon scan reveals hidden orders at their origin hubs, evaluate whether the drone has payload capacity and enough energy (using conservative storm/surge/wind forecast + reserve margin) to load, deliver, and reach a safe pad. If feasible, take the package before considering charge/return. If not feasible, charge/return to a pad or delegate/relay to capable drones.
  - If revealed orders exceed the scout's payload (e.g., heavy orders >4.0), assign to a runner/heavy or plan a relay instead of idling/charging.
- **Recruiter v2 (adaptive heavy with soft guarantee):**
  - Replace the v1 `heavy_utility=0` ban on HEAVY drones with an adaptive config-only surrogate that evaluates payload demand/order-weight mix, batching, battery/speed, and fleet budget.
  - Soft guarantee: include at least one `HEAVY` whenever a valid heavy-inclusive draft fits budget/max fleet size (public maps included), while remaining adaptive to config features and valid fallback.
  - Policy training/evaluation must include mixed and heavy-heavy draft compositions so the policy learns to use HEAVY drones efficiently; no scout/runner bias.
- **V2 development order (confirmed):**
  1. Retrain v2 feature/policy weights first (**WP-19**). Initial v2 PPO training budget (confirmed): **125 iterations × 4 PPO epochs** (`--iterations 125 --ppo-epochs 4`), trained from fresh initialization because the v2 feature schema is incompatible with v1 checkpoints.
  2. Implement storm-aware route simulation and motion planner v2 with NFZ forward routing (**WP-20**).
  3. Implement mission scheduler v2: storm crossing, recon continuation, no-panic abort, payload/heavy assignment (**WP-21**).
  4. Implement adaptive recruiter v2 with heavy soft guarantee (**WP-22**).
  5. Final v2 alignment retrain, integration, hardening, and acceptance (**WP-23**); preserve v1 weights/artifacts and keep runtime stdlib + NumPy + `skyfleet` only.
- **Implementation status (2027-01-02):** WP-19, WP-20, WP-21, WP-22, and WP-23 are DONE (see `docs/PROGRESS.md`). Final v2 model = 125-iteration × 4-PPO-epoch alignment retrain (`checkpoint_iteration=124`, `checkpoint_source="best"`, `FEATURE_VERSION=3` / `feature_schema="v2"`) with 50% final v2 recruiter / 25% mixed-heavy / 25% heavy-heavy training drafts. Final runtime results (zero crashes/NFZ/invalid): public Final 345.52 (Avg 372.13, Min 283.42), validation-16 Final 300.19 (Avg 315.19, Min 265.18), v2-stress Final 271.11 (Avg 290.92, Min 224.88); deterministic + dependency audit + CPU limits pass. v1 baseline and pre-WP-23 v2 artifacts remain archived (`training/archive/v1_wp16_run4/`, `rl/weights/archive/`). Known limitation: v2 final scores below v1 final (public 452.42 / validation 316.57) due to guaranteed HEAVY + conservative v2 reserve/NFZ safety behavior.

## 4. Reward System

Training wrapper uses full scenario data (`W`, hidden orders) **only for reward computation**; policy observations remain online `config` + `state` only.

Let `W = Σ priority_weight * base_reward` over all orders in the training episode. Normalize rewards by `/1000`.

### 4.1 Exact Score Decomposition

With priority weight `p ∈ {1,2,4}`, base reward `b`, freshness `f` at delivery, and `s = clamp((deadline - tick) / max(1, deadline - spawn), 0, 1)`:

- **On-time delivery:** `(450 + 250) * (p*b*f)/W`
- **Early extra for on-time CRITICAL/URGENT:** `+ 60 * (p*b*f*s)/W`
- **Late grace delivery:** `450 * 0.5 * (p*b*f)/W`
- **Expired/undelivered:** `0`
- **Safety events (immediate):** crash `-25/1000`, NFZ violation `-6.25/1000`, invalid action `-0.5/1000`; add safety base/true-up at terminal (0 if no deliveries).
- **Energy efficiency (terminal):** `175 * eff_ratio / 1000`, where `eff_raw = useful_work / total_battery_used`, `coverage = clamp(delivered / (0.30 * total_orders), 0, 1)`, `eff_ratio = eff_raw/(eff_raw+32) * coverage`.
- **Terminal reconciliation:** add `official_total_score/1000 - sum(core event rewards)` so episode return equals the official score.

### 4.2 Shaping (small, annealed to zero)

- Potential-based shaping: `β * (γ Φ(s') - Φ(s))` with opportunity/progress/recon/readiness potentials.
- Deadline-miss shaping: `-β_miss * 250 * (p*b*f_now)/W`.
- Small per-tick battery drain penalty during training, annealed down.

### 4.3 Anti-Reward-Hacking

Do not reward `UNLOAD`/relays, `RECON_SCAN`, `CHARGE`, movement, battery remaining, idling, survival, or unspent budget directly. Only event rewards aligned with the official score and potential-based shaping.

### 4.4 Credit Assignment and PPO Settings

- Tick-level transitions (joint action per tick) with GAE; optionally tag event rewards to the responsible drone within the sequential decision.
- Start with `γ ≈ 0.997`, `λ ≈ 0.95`; test undiscounted finite-horizon `γ = 1.0`.
- Normalize advantages, entropy bonus annealed, deterministic argmax policy at evaluation.
- Worst-map objective: domain randomization, optional weak-map oversampling / auxiliary worst-scenario term; evaluate avg, min, and `0.70*avg + 0.30*min`.

## 5. Training Stack and Artifacts

- Use a **Python 3.12 venv** for training (PyTorch, NumPy, optionally Gymnasium; custom lightweight env loop is fine).
- Training checkpoint: e.g. `training/checkpoints/policy.pt`.
- Runtime inference: **stdlib + NumPy only**, no PyTorch import at runtime.
  - Export learned weights to `rl/weights/policy.npz` (or generated `rl/weights.py` with embedded arrays).
  - Avoid pickle for runtime weights.
  - Note: `run.py --all` runs unsandboxed (local `rl/` imports and `.npz` loading work). `run.py --check` enforces the old sandbox (blocks local imports, numpy.load, torch, etc.); treat `--check` as optional since only CPU limits matter.

## 6. Planned File Layout

```text
rl/
  forward_model.py      # wind, storms, surges, NFZ, blackouts, battery/ETA prediction, WP-20 route tools
  missions.py           # WP-21 two-tier mission-chain evaluator (current->pickup->deliver->safe pad)
  scheduler.py          # WP-21 mission-chain scheduler / relays / recon / charging / heavy roles
  motion_planner.py     # time-dependent routing, hazard avoidance, battery safety
  candidates.py         # candidate macro-actions + reservation/mask semantics
  features.py           # v2 deterministic state/candidate/task feature extraction
  policy.py             # NumPy inference for policy/value network
  weights/ (.npz)       # exported learned weights (no pickle)
  recruiter.py          # tick-0 fleet drafting
  env.py                # training env wrapper + reward decomposition
  rewards.py            # exact official-score decomposition + annealed shaping
  scenario_gen.py       # randomized map generator + v2 targeted/stress suites
  train.py              # PyTorch masked PPO training (training-only)
  eval.py               # evaluation (avg/min/composite, CPU profiling, runtime audit)
  types.py, utils.py    # shared dataclasses / geometry / action helpers
bot.py                  # SkyFleetController entry point importing rl modules
```

Training/scenario generation may read public scenario JSONs for schema/validation; the deployed controller must not read them at runtime.

## 7. Implementation Milestones

1. **Forward model + training env wrapper**
   - Implement `rl/forward_model.py` and `rl/env.py`; unit-test predictions against `skyfleet.engine` trajectories; verify action validity and determinism.
2. **Baseline scheduler + motion planner + evaluator**
   - Implement valid candidate generation, rolling-horizon task assignment, routing/hazard/battery checks; build heuristic baseline and `rl/eval.py` CPU profiling.
3. **Randomized scenario generator + reward wrapper**
   - `rl/scenario_gen.py` covering map distributions; confirm reward decomposition matches official score exactly; held-out validation suite.
4. **Masked PPO policy**
   - `rl/policy.py`, `rl/train.py`; train over randomized scenarios; integrate with `bot.py`; evaluate composite score and CPU limits.
5. **Fleet recruiter**
   - `rl/recruiter.py`; optimize/learn draft policy within 5s init+draft budget.
6. **Tuning and final integration**
   - Improve weak maps, profile CPU (<=125 ms/tick avg, <=2s/tick wall), verify determinism, integrate runtime weights/modules.
7. **V2 storm/NFZ/recon/heavy-aware model (WP-19…WP-23)**
   - Retrain v2 feature/policy weights first, then storm-aware route simulator + NFZ forward planner, mission scheduler with recon continuation, adaptive heavy recruiter, and final v2 alignment retrain/acceptance. See section 3.6 and `docs/WORK-PROCESS.md`. Current status: WP-19, WP-20, WP-21, WP-22, WP-23 DONE (v2 complete).

## 8. Testing Commands

```bash
# Syntax check
python3 -m py_compile bot.py

# Evaluate on public scenarios
python3 run.py --all
python3 run.py --all --no-snapshots

# Single scenario with viewer / replay export
python3 run.py --scenario pub_01_valley_ops --view
python3 run.py --scenario pub_01_valley_ops --save-replay viewer/v1.json

# Optional legacy sandbox/timing/determinism checks (not required if runtime uses local rl imports)
python3 run.py --check --all

# Project-specific evaluation/training
venv/bin/python -m rl.eval --public
venv/bin/python -m rl.eval --public --strict-runtime --determinism
venv/bin/python -m rl.eval --validation --strict-runtime --determinism
venv/bin/python -m rl.eval --v2-stress --strict-runtime --determinism
venv/bin/python -m rl.train --smoke  # masked PPO training pipeline smoke run
venv/bin/python -m rl.train --help
```
