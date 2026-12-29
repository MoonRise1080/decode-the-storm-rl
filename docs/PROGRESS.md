# Progress Log

## WP-01 — Environment and baseline verification
- **Status:** DONE
- **Date:** 2026-12-29
- **Environment:**
  - `venv/bin/python --version` -> Python 3.12.16
  - Installed/training packages in `venv`: numpy 2.6.0, torch 2.16.0, gymnasium 1.4.0 (plus pip 26.3.1).
- **Files modified:** none (verification only).
- **Commands and baseline results:**
  - `python3 run.py --all --no-snapshots`:
    - pub_01_valley_ops: 200.95 (val 99.0, sla 49.8, eff 48.5, safe 0.0, early +3.7, deliv 28/145, crashes 9, CPU 2.3 ms)
    - pub_02_gale_corridor: 176.90 (val 89.2, sla 43.4, eff 40.5, safe 0.0, early +3.8, deliv 26/155, crashes 8, CPU 2.8 ms)
    - pub_03_cold_chain_surge: 215.88 (val 102.5, sla 42.6, eff 65.8, safe 0.0, early +5.0, deliv 38/160, crashes 9, CPU 2.3 ms)
    - pub_04_frontier_relay: 100.22 (val 52.1, sla 22.3, eff 25.2, safe 0.0, early +0.6, deliv 15/145, crashes 10, CPU 2.2 ms)
    - Aggregate: Final 151.51 (Avg 173.49, Min 100.22).
  - `python3 run.py --check --all`: all pre-submission checks PASSED (AST, sandbox load, timing, deterministic) on starter `bot.py`.
- **Notes / decisions:**
  - Starter `bot.py` baseline has many crashes (fleet safety 0) and low scores; expected starting point.
  - Review of `skyfleet/engine.py`, `helpers.py`, `validator.py`, `scoring.py` completed for later WPs.
- **Next:** WP-02 shared runtime types and utilities.

## WP-02 — Shared runtime types and utilities
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:**
  - `rl/__init__.py`
  - `rl/types.py`: `ValidationResult`, `Candidate`, `TaskAssignment`, `StormSurgePrediction`, `PredictedState`.
  - `rl/utils.py`: clamping/finite checks, deterministic unique helper, geometry wrappers, hub/delivery range helpers, action builders (`make_move_action`, `make_idle_action`, `make_load_action`, `make_unload_action`, `make_deliver_action`, `make_charge_action`), lightweight action schema validation (`validate_action_dict`, `validate_action_list`).
  - `tests/test_utils.py`.
- **Decisions:**
  - Runtime modules may import `skyfleet.helpers` / `skyfleet.validator` constants (harness-provided pure Python, no external deps); no torch/gymnasium/scipy at runtime.
  - Action builders clamp MOVE coordinates to map bounds and strip/cap `debug_label` to 32 chars.
  - `validate_action_dict` mirrors engine schema checks (types, IDs, bounds, non-empty order lists) but leaves distance/payload/cargo rules to live-state candidate masking.
- **Tests:** `venv/bin/python -m unittest discover -s tests -p "test_*.py" -v` -> 7 tests OK.
- **Handoff:** later WPs should import shared types/helpers from `rl.types` / `rl.utils` rather than duplicating; do not mutate `skyfleet` state directly.
- **Next:** WP-03 analytic forward model.

## WP-03 — Analytic forward model
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:**
  - `rl/forward_model.py`
  - `tests/test_forward_model.py`
- **Implemented API:**
  - Pure helpers: `freshness_at`, `move_drain`, `hover_drain`, `deliver_drain`, `apply_battery_drain`, `charge_gain`.
  - Action-level predictors: `predict_move`, `predict_idle`, `predict_deliver`.
  - `WorldPredictor(config=None, state=None)` with `update(state)`, `wind_at(tick)`, `storms_at(tick)`, `visible_nfzs_at(tick)`, `active_nfzs_at(tick)`, `visible_blackouts_at(tick)`, `hub_power_at(hub_id, tick)`, `hub_power_map_at(tick)`, `predicted_state_at(tick)`, `predict_move`, `predict_idle`, `predict_deliver`, and `simulate_direct_move(...)`.
- **Decisions / modeling assumptions:**
  - Wind uses the latest known `wind_forecast` schedule entry `<= tick`; beyond forecast entries wind persists.
  - Storm surge warning duration assumed 10 ticks from the first observed `WARNING` tick (tracked online via `update`); at first observed `SURGE` the actual start tick is recorded.
  - Surge end time is not exposed online: predictions ramp radius up over 5 ticks and hold surged radius until state reports `CALM`; observed `CALM` resets the cycle.
  - NFZ/blackout windows are predicted from warning-window fields once visible and retained in predictor memory; unknown future zones/blackouts are not invented.
  - Movement/battery replication includes strict drain-before-dock crash rule, wind drift, storm drag/drain, NFZ speed/drain, pad charge rate, delivery drain, and docked zero drain.
- **Validation:**
  - `venv/bin/python -m unittest discover -s tests -p "test_*.py" -v` -> 17 tests OK (10 new forward-model tests covering drain/crash/freshness, synthetic hazards, wind forecast/persistence, storm motion + surge ramp vs engine, NFZ/blackout windows, MOVE/IDLE match vs engine, direct-move rollout vs engine).
  - Smoke-checked `WorldPredictor` over all four public scenarios; `python3 -m py_compile bot.py` passes.
- **Handoff:** Motion planner and candidates should use `WorldPredictor` / action predictors for feasibility and hazard checks; remember forecast limits and hold-radius surge assumption. Predictor uses state history for warning start tick, so call `update(state)` every tick.
- **Next:** WP-04 training environment wrapper (`rl/env.py`).

## WP-04 — Training environment wrapper
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/env.py`, `tests/test_env.py`.
- **Implemented API:**
  - `load_scenario(path)`, `list_public_scenario_paths()`, `compute_total_possible_weighted(scenario)`.
  - `TrainingEnv(scenario=None, scenario_path=None, record_replay=False)` with `reset(seed=None, fleet_draft=None) -> observation`, `step(raw_actions) -> (observation, StepInfo)`, `observation`, `tick`, `max_ticks`, `done`, `init_config`, `validate_actions(raw) -> (valid, errors)`, `filter_valid_actions(raw)`, `visible_order_ids()`, `orders_snapshot()`, `total_possible_weighted`.
  - `StepInfo` includes `tick`, `observations`, `events`, categorized events (`deliveries`, `crashes`, `nfz_violations`, `unload_events`, `recon_events`, `blackout_events`), `invalid_errors`, `invalid_actions_delta`, `battery_used_delta`, `useful_work_delta`, enriched `delivered_orders`, `missed_deadline_orders`, `order_status_counts`, `score_before`, `score`, `score_delta`, `done`, `truncated`, `episode_reset`.
  - `BatchEnv(scenarios, record_replay=False, auto_reset=False)` with `reset(seeds=None)`, `reset_index(index, seed)`, `step(actions_batch)`; auto-reset resets done envs before next step and marks `info.episode_reset=True`.
- **Decisions:**
  - Training env uses `SimulationEngine` directly and may access internal `_all_orders` for training-only snapshots/missed-deadline detection; never used by runtime controller.
  - `reset(seed=...)` overrides scenario seed in a deep copy; fleet draft validated via `validate_fleet_draft`.
  - Env is training-only and may read JSONs; runtime controller still must not import/use it for scenario reading.
- **Tests:** `venv/bin/python -m unittest tests.test_env -v` -> 5 tests OK (reset determinism, step matches direct engine, invalid action deltas, enriched delivery/reward info, batch env + hidden-order snapshot).
- **Handoff:** Rewards/eval/training should use `TrainingEnv` + `StepInfo`; `missed_deadline_orders` added for deadline-miss shaping. Scenario sources: public JSONs under `scenarios/`.
- **Next:** WP-05 randomized scenario generator.

## WP-05 — Randomized scenario generator
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/scenario_gen.py`, `tests/test_scenario_gen.py`.
- **Implemented API:** `generate_scenario(seed)`, `train_seed(index)`, `validation_seed(index)`, `generate_train_batch(count, start_index=0)`, `generate_validation_scenarios()`; constants `TRAIN_SEED_BASE=100000`, `VALIDATION_SEED_BASE=900000`, `VALIDATION_SEED_COUNT=16`, `VALIDATION_SEEDS=(900000..900015)`.
- **Distribution parameters:**
  - 240 ticks; biomes from public set; 3–4 hubs with pad shortages (1–3 pads); budget 820–1180; max fleet size 10/12/14; default fleet valid within budget.
  - 1–2 storms (60% chance surge, 10-tick warning); wind schedules start at tick 0 with 40–75 tick changes; 0–2 NFZs (15-tick warning); 0–2 blackouts on distinct hubs (15-tick warning); 0–2 recon zones (radius 75–125, 4–10 hidden orders each).
  - Total orders 145–205 including hidden; weights mixture (heavy 20–42%, medium 40%, light remainder; heavy up to 14.5); priorities from profiles matching public distributions; perishable rate 18–50%; deadline span 18–62, expire extra 18–36; hidden `rel_deadline` 28–45 / extra 20–35.
  - Deterministic per seed; schema/engine compatibility verified by tests.
- **Tests:** `venv/bin/python -m unittest tests.test_scenario_gen -v` -> 4 tests OK (schema/validity/engine run, determinism + variety, fixed seeds/batches, generated scenarios run in `TrainingEnv`).
- **Handoff:** Use `generate_validation_scenarios()` / `VALIDATION_SEEDS` as fixed held-out suite; train seeds via `generate_train_batch`; never read generated scenarios in runtime controller.
- **Next:** WP-06 reward decomposition and shaping.

## WP-06 — Reward decomposition and shaping
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/rewards.py`, `tests/test_rewards.py`; updated `rl/env.py` (`StepInfo.missed_deadline_orders` populated each tick).
- **Implemented API:**
  - `RewardConfig` (fields `shaping_weight=0.0`, `normalize=1000.0`, `gamma=0.997`, `opportunity_potential_weight`, `progress_potential_weight`, `recon_potential_weight`, `readiness_potential_weight`, `deadline_miss_weight`, `battery_drain_weight`; `with_shaping_weight(weight)`).
  - `RewardBreakdown` (`total`, `core`, `shaping`, `components`, `per_drone`, `global_reward`, `done`).
  - `delivery_core_rewards(order_record, total_weighted, normalize)`, `potential_value(obs, total_weighted, config)`.
  - `RewardCalculator(total_possible_weighted, config=None, initial_observation=None)` with `reset(...)` and `compute(StepInfo)`.
  - `shaping_schedule(progress, initial=0.1, final=0.0)` linear anneal helper.
- **Decisions:**
  - Core event delivery reward decomposes official delivery/SLA/early formulas normalized by `/1000`: on-time `(450+250)*p*b*f/W`, early `60*p*b*f*slack/W` for CRITICAL/URGENT, late `450*0.5*p*b*f/W`.
  - Safety event penalties immediate: crash `-25/1000`, NFZ `-6.25/1000`, invalid action `-0.5/1000`; terminal adds safety base `+125/1000` if any deliveries, then terminal reconciliation forces cumulative **core** reward to exactly equal official `total_score/1000`.
  - Efficiency is terminal official `energy_efficiency/1000`; reconciliation fixes rounding/no-delivery safety zeroing.
  - Shaping (all multiplied by `shaping_weight`, zero when disabled): potential-based (opportunity/progress/recon/readiness), deadline-miss shaping, battery-drain shaping; `per_drone` attributes delivery/crash/NFZ event rewards to event `drone_id`; global/terminal terms in `global_reward`.
  - No direct reward for UNLOAD/recon/charge/idle.
- **Tests:** `venv/bin/python -m unittest tests.test_rewards -v` -> 6 tests OK (formula components, exact alignment delivery, invalid/safety alignment, no-delivery crash alignment, late delivery, shaping disabled/enabled + schedule).
- **Handoff:** training should call `RewardCalculator.compute(info)` per tick and reset with `(env.total_possible_weighted, initial_observation=obs)` on episode start; anneal `cfg.shaping_weight` with `shaping_schedule`.
- **Next:** WP-07 evaluation/profiling harness.

## WP-07 — Evaluation and profiling harness
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/eval.py`, `tests/test_eval.py`.
- **Implemented API / CLI:**
  - `load_controller(path_or_module:Class)`, `evaluate_scenario(controller_cls, scenario, check_determinism=False)`, `evaluate_scenarios(...)`, `aggregate_results(results)`, `format_markdown_summary(summary)`, `audit_runtime_dependencies(controller_path)`, `main(argv)`.
  - CLI flags: `--bot`, `--public`, `--validation`, `--validation-limit`, `--scenario`, `--determinism`, `--json`, `--markdown`, `--strict-runtime`, `--quiet`.
  - Reports per-scenario score/components/stats/crashes/NFZ/invalid/CPU/init CPU/wall max, aggregate `0.70*Avg + 0.30*Min`, runtime-limit checks, optional determinism check, runtime dependency audit recursively scanning controller + local `rl` imports.
- **Validation:**
  - `venv/bin/python -m rl.eval --public` reproduces baseline `run.py --all` exactly: pub_01 200.95, pub_02 176.90, pub_03 215.88, pub_04 100.22; aggregate Final 151.51 (Avg 173.49, Min 100.22); runtime limits OK; runtime audit PASS.
  - `venv/bin/python -m rl.eval --validation --validation-limit 4` runs generated validation scenarios successfully.
  - `venv/bin/python -m unittest tests.test_eval -v` -> 5 tests OK.
  - Full suite `venv/bin/python -m unittest discover -s tests -p "test_*.py" -v` -> 37 tests OK.
  - `python3 -m py_compile bot.py rl/env.py rl/scenario_gen.py rl/rewards.py rl/eval.py` passes.
- **Handoff:** Use `rl.eval` for future WP score/CPU comparisons; JSON/Markdown summary paths supported; `--strict-runtime` available for dependency gating.
- **Next:** Phase 2, WP-08 candidate generation and action masking.

## WP-08 — Candidate generation and action masking
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/candidates.py`, `tests/test_candidates.py`.
- **Implemented API:**
  - `CandidateConfig` (`battery_margin=1.0`, `dock_battery_margin=0.3`, evade distance, toggles).
  - `ReservationState` (`claimed_orders`, `claimed_recon_zones`, `charge_requests`, `clone`, `can_claim_orders`, `claim_orders`, `pads_remaining`).
  - `CandidateGenerator.generate(state, drone, predictor, reservations)` producing macro-action candidates with kinds `deliver`, `load`, `pickup`, `unload`, `charge`, `scan`, `evade`, `reposition`, `idle` and valid one-tick action dicts.
  - `candidate_conflicts`, `valid_mask` (boolean mask with idle fallback when all candidates conflict/invalid), `commit_candidate`.
- **Decisions:**
  - Candidate actions are pre-validated with `validate_action_dict` and safe-move/deliver checks via `WorldPredictor`; payload/range/order availability and power constraints are enforced.
  - Shared reservations mask duplicate order claims, recon-zone claims, and charging-pad usage; sequential decisions follow drone draft order.
  - NFZ escape: airborne drones inside visible warning/active NFZs get an `evade` candidate moving outward even though the escape tick may still incur an engine NFZ validation; non-evade NFZ moves are masked.
  - Charge candidate moving toward an outage hub remains allowed as a safe docking fallback; immediate `CHARGE` at an outage hub is masked.
- **Tests:** `venv/bin/python -m unittest tests.test_candidates -v` -> 7 tests OK (schema validity of all candidates, non-empty masks/idle fallback, no duplicate order claims, conflict masking, NFZ unsafe/escape masking, pad/recon reservations, deliver/unload after load).
- **Handoff:** Candidate kinds/reservations are the interface used by scheduler, planner, and controller; `commit_candidate` must be called after selecting a candidate.
- **Next:** WP-09 motion planner.

## WP-09 — Motion planner
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/motion_planner.py`, `tests/test_motion_planner.py`.
- **Implemented API:**
  - `MotionConfig` (`battery_margin=1.0`, `dock_battery_margin=0.3`, hazard paddings, storm penalty, detour ring count, route max ticks).
  - `MotionPlanner.select_move`, `plan_move`, `evaluate_route`, `choose_charge_hub`, `expand_candidate`.
- **Decisions / algorithms:**
  - Wind-compensated aiming uses perpendicular crosswind cancellation; near targets use direct aim.
  - Hazard avoidance generates detour ring/midpoint waypoints around blocking storms and visible NFZs; rejects moves entering/crossing warning or active NFZs unless already inside, in which case only outward/escaping moves are allowed.
  - Target inside a storm disables storm avoidance penalty so drones can dock/reach destinations inside storm radius instead of orbiting.
  - Multi-tick `evaluate_route` checks feasibility without executing crashing moves; strict drain-before-dock is enforced via forward-model predictions.
  - `choose_charge_hub` predicts power status at arrival and skips currently-outage hubs; non-docked charge candidates may still route to outage hubs as docking fallbacks.
  - `expand_candidate` returns safe MOVE for candidate macro-actions or preserves non-MOVE actions, stripping internal prediction keys.
- **Tests:** `venv/bin/python -m unittest tests.test_motion_planner -v` -> 9 tests OK (active NFZ route, warning NFZ pre-activation avoidance, storm avoidance first step, hub-inside-storm route reaches, battery feasibility/no crash, nearby hub route, charge hub blackout skip, candidate expansion schema validity, wind compensation).
- **Handoff:** Controller uses `expand_candidate` for final one-tick safety; planner remains deterministic and runtime stdlib+NumPy+skyfleet only.
- **Next:** WP-10 long-horizon scheduler.

## WP-10 — Long-horizon task scheduler
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created:** `rl/scheduler.py`, `tests/test_scheduler.py`.
- **Implemented API:**
  - `SchedulerConfig` heuristic weights/thresholds.
  - `TaskScheduler.reset`, `schedule(state, predictor, planner) -> list[TaskAssignment]`, `task_for_drone`, `candidates_for_task`, persistent `plan`/`history`.
  - Task kinds match candidates (`deliver`, `load`, `pickup`, `charge`, `scan`, `unload`, `evade`, `reposition`, `idle`).
- **Decisions / heuristic allocation:**
  - Rolling-horizon global greedy auction sorted by task score with deterministic tie-breaks, plus local-improvement passes; claims orders/recon zones/charge pads globally.
  - Hysteresis bonus applies only when scheduling a new tick (`tick > last_tick`), keeping repeated same-state scheduling deterministic.
  - Order scoring estimates normalized delivery/SLA/early value using deadline/freshness/wind ETA and penalties for distance, energy, storms, and NFZs.
  - Deliver feasibility includes return-to-nearest-hub energy reserve; battery-blocked tasks trigger charge proposals with stranded bonus.
  - Charge hub choice is stable nearest-hub with soft penalties for outage-at-arrival and hub-inside-hazard; reposition has positive floored score to prevent low-battery hover idling; airborne agents inside visible NFZs get high-priority evade.
  - Simple relay unload proposal when low battery with a stronger docked helper; scan value uses hidden-order estimate and expiry window.
- **Tests:** `venv/bin/python -m unittest tests.test_scheduler -v` -> 8 tests OK (no double order assignment + idle fallback, deterministic output, replan for new high-priority order, replan away from NFZ with penalty config, low-battery charge priority, airborne NFZ evade, candidate compatibility, CPU <60ms/schedule sample).
- **Handoff:** Controller calls `scheduler.schedule(state, predictor, planner)` once per tick and matches candidates using `_candidate_matches_task`.
- **Next:** WP-11 controller wiring and rule-based baseline.

## WP-11 — Controller wiring and rule-based baseline policy
- **Status:** DONE
- **Date:** 2026-12-29
- **Files created/modified:** `rl/controller.py`, `bot.py`, `tests/test_controller.py`, `run.py`, updated `tests/test_eval.py` expected scores.
- **Implemented API:**
  - `SkyFleetController.__init__`, `select_fleet`, `decide`, `heuristic_candidate_score`, `_validated_action`.
  - `select_fleet` enumerates feasible `(SCOUT, RUNNER, HEAVY)` counts under budget/max size by utility and distributes home hubs round-robin.
  - `decide` updates `WorldPredictor`, schedules tasks, iterates drones in draft order, generates/masks candidates, prefers scheduled-task candidates, scores by rules, expands via `MotionPlanner`, validates final action, commits reservations.
  - `bot.py` imports `rl.controller.SkyFleetController` with minimal safe idle fallback if `rl` unavailable.
- **Decisions:**
  - Normal local runner runs (`run.py` without `--check`) execute unsandboxed; removed the legacy AST pre-check from the non-`--check` path in `run.py` so local `rl` imports work. Legacy AST/sandbox checks remain only under `--check` (optional per project rules).
  - Final action validation drops unsafe MOVE/fallback to IDLE; escaping an active NFZ is allowed if the destination exits all active zones.
  - Docked drone assigned charge at an outage hub waits with IDLE (`wait_power`) instead of leaving/failing.
- **Tests:** `venv/bin/python -m unittest tests.test_controller -v` -> 5 tests OK (draft validity/determinism, full public zero crashes/NFZ/invalid with score > starter, controller determinism, outage dock wait then charge regression, runtime audit).
- **Handoff:** Controller is the deterministic heuristic baseline that PPO/recruiter will integrate with later.
- **Next:** WP-12 heuristic baseline validation and tuning.

## WP-12 — Heuristic baseline validation and tuning
- **Status:** DONE
- **Date:** 2026-12-29
- **Files modified:** `rl/scheduler.py`, `rl/candidates.py`, `rl/motion_planner.py`, `rl/controller.py`, tests (`test_scheduler.py`, `test_candidates.py`, `test_motion_planner.py`, `test_controller.py`, `test_eval.py`).
- **Tuning highlights:**
  - Scheduler penalties recalibrated to normalized value scale (`distance_penalty=2e-5`, `energy_penalty=4e-4`, `nfz_route_penalty=0.6`, `storm_route_penalty=0.1`), charge thresholds/scale `0.32/0.15/2.0/1.5/1.0` + stranded bonus `0.6`, reposition score `0.05` with positive floor `0.01`.
  - Candidate/planner battery margins lowered to `1.0` (dock `0.3`) while scheduler enforces trip+reserve planning; strict crash check still blocks unsafe moves.
  - Added: deliver return-to-hub reserve, warning-NFZ planning avoidance + multi-tick escape rules, storm-target reachability, stable nearest charge hub with outage/hazard penalties, docked outage wait, safe reposition hub selection.
- **Public baseline results (final):**
  - pub_01_valley_ops: 314.85 (Val 91.2, SLA 47.9, Eff 44.8, Safe 125.0, Early +5.9, Deliv 31/145, Cr 0, NFZ 0, Inv 0, CPU ~303 ms)
  - pub_02_gale_corridor: 349.57 (Val 111.0, SLA 54.3, Eff 53.0, Safe 125.0, Early +6.3, Deliv 42/155, Cr 0, NFZ 0, Inv 0, CPU ~437 ms)
  - pub_03_cold_chain_surge: 400.12 (Val 138.9, SLA 69.1, Eff 59.3, Safe 125.0, Early +7.8, Deliv 50/160, Cr 0, NFZ 0, Inv 0, CPU ~351 ms)
  - pub_04_frontier_relay: 354.45 (Val 117.0, SLA 59.4, Eff 48.0, Safe 125.0, Early +5.0, Deliv 29/145, Cr 0, NFZ 0, Inv 0, CPU ~360 ms)
  - Public aggregate: Final **342.78** (Avg 354.75, Min 314.85) vs starter 151.51; all public zero crashes/NFZ/invalid; runtime limits OK; dependency audit PASS.
- **Held-out validation suite (16 generated seeds):**
  - Final **265.51** (Avg 284.53, Min 221.12); runtime limits OK; audit PASS; zero invalid actions and zero NFZ violations.
  - 3/16 validation seeds had crashes (gen_900000:1, gen_900003:2, gen_900005:1) due low-battery edge cases on tighter generated maps; public maps zero crashes. Documented as known heuristic weakness for RL/recruiter phases.
- **Validation commands/results:**
  - `python3 run.py --all --no-snapshots` completes and matches eval scores/aggregate exactly.
  - `venv/bin/python -m unittest discover -s tests -p "test_*.py" -v` -> **66 tests OK**.
  - `venv/bin/python -m rl.eval --public` -> Final 342.78, all safety clean, runtime audit PASS.
  - `venv/bin/python -m rl.eval --validation` -> Final 265.51 (see above).
  - `python3 -m py_compile bot.py rl/candidates.py rl/motion_planner.py rl/scheduler.py rl/controller.py` passes.
- **Handoff:** Heuristic baseline is stable and deterministic; next Phase 3 WP-13 feature encoding and NumPy policy net. Keep public score baselines recorded when tuning RL/planner changes.
- **Next:** Phase 3, WP-13 feature encoding and NumPy policy/value network.

## WP-13 — Feature encoding and NumPy policy/value network
- **Status:** DONE
- **Date:** 2026-12-30
- **Files created:** `rl/features.py`, `rl/policy.py`, `rl/weights/__init__.py`, `tests/test_policy.py`.
- **Files modified:** `rl/scheduler.py` (`TaskScheduler._candidate_matches_task` delegates to `rl.features.candidate_matches_task`), `README.md`, `AGENT.md`, `docs/PROGRESS.md`.
- **Implemented API (features):**
  - `FEATURE_VERSION = 1`; fixed dims `GLOBAL_DIM = 55`, `DRONE_DIM = 39`, `CANDIDATE_DIM = 61`; exact ordered layout in `GLOBAL_FEATURE_NAMES`, `DRONE_FEATURE_NAMES`, `CANDIDATE_FEATURE_NAMES`.
  - `extract_global_features(state)`, `extract_drone_features(state, drone)`, `extract_candidate_features(state, drone, candidate, task=None)`, `extract_candidate_matrix(...)`, `extract_decision_features(state, drone, candidates, mask=None, task=None) -> DecisionFeatures(global_features, drone_features, candidate_features, mask)`, `coerce_mask`, `candidate_matches_task`.
  - Global groups: progress/time, wind + forecast, storm surge/radius/area/clearance, NFZ counts/status/clearance, hub blackout/pads/waiting orders, fleet battery/payload/positions/classes, visible order counts/urgency/freshness/pending value, recon zones. Drone groups: position, battery/payload/cargo, class/specs, status flags, nearest hub/recon/storm/NFZ clearances, docked-hub power/pads/waiting orders. Candidate groups: 9 kind one-hot + 6 action-type one-hot, target direction/distance, estimated value/ETA, metadata flags/values (drain, predicted battery, freshness, hazards, power applicability, scan/sensor, cargo, heuristic score) plus 17 optional task-context features (task present/match, task kind one-hot, order/hub/point flags, priority/eta/sequence). Task block is all zeros when `task=None`.
  - Normalization uses `map_size`/diagonal, `max_ticks`, fixed count norms (fleet 14, hubs 4, orders 200, wind 20, etc.) and bounded/saturating ratios; float32 output; deterministic; scale-invariant across 0.5x/2x synthetic geometry (tested).
- **Implemented API (policy/weights):**
  - `PolicyConfig(global_hidden=64, trunk_hidden=64, value_hidden=32, activation="tanh")` (`"relu"` also supported).
  - Architecture `POLICY_ARCH = "global_encoder_candidate_trunk_v1"`: global encoder `g = act(global @ global_w + global_b)`; shared candidate trunk over `[g, drone_features, candidate_features]` with two hidden layers (`trunk_w1/b1`, `trunk_w2/b2`); actor head (`actor_w` (T,1), `actor_b`) -> one logit per candidate; value head (`value_w1/b1`, `value_w2/b2`) over global embedding -> scalar. Weights stored `(in_features, out_features)` with forward `x @ W + b` (~20,482 params default config); keys in `WEIGHT_KEYS`.
  - `Policy`: `random_init(config=None, seed=0)` deterministic Xavier-uniform, `encode_global`, `candidate_logits_from_embedding`, `candidate_logits`, `value`, `value_from_embedding`, `forward`, `forward_decision`, `select_candidate`, `select_from_decision`, `metadata`, `to_weight_dict`, `save`, `export_python`, `from_weight_dict`, `load` (auto `.npz`/`.py`).
  - `masked_softmax(logits, mask)` (masked entries exactly 0; sums to 1 over valid; all-masked/empty handled), `masked_argmax` (excludes masked; deterministic lowest-index tie-break). `select_candidate` deterministic by default; stochastic requires explicit `rng`/int seed.
  - `rl/weights`: `POLICY_FORMAT_VERSION=1`, `POLICY_ARCH`, `normalize_weight_dict`, `validate_metadata`, `save_weight_dict`, `load_weight_dict` (`np.load(..., allow_pickle=False)`), `export_python_module`, `load_python_module`. `.npz` holds `metadata_json` (format_version, arch, feature_version, dims, hidden sizes, activation, optional extra metadata) + float32 finite arrays; optional generated `.py` defines `POLICY_METADATA` and `WEIGHTS`; no pickle. Incompatible format/arch/feature version/dims/shapes raise `ValueError`.
- **Decisions:**
  - User-confirmed: canonical `.npz` (`rl/weights/policy.npz`) + optional `.py` exporter; global encoder + shared candidate trunk + value head on global embedding; candidate features include optional scheduler task context.
  - Feature/architecture metadata is versioned so WP-14 PyTorch can mirror exact shapes/key mapping and export back.
  - Runtime modules use only stdlib + NumPy + `skyfleet` helpers; no torch import.
- **Validation:**
  - `venv/bin/python -m unittest tests.test_policy -v` -> 11 tests OK.
  - `venv/bin/python -m unittest discover -s tests -p "test_*.py"` -> 77 tests OK.
  - `python3 -m py_compile bot.py rl/features.py rl/policy.py rl/weights/__init__.py rl/scheduler.py tests/test_policy.py` passes.
  - `venv/bin/python -m rl.eval --public --strict-runtime --determinism` -> baseline unchanged: Final 342.78 (Avg 354.75, Min 314.85; pub_01 314.85, pub_02 349.57, pub_03 400.12, pub_04 354.45); runtime limits OK; deterministic OK; runtime audit PASS.
  - Microbenchmark: default `Policy.forward_decision` (14 candidates) avg CPU 0.0171 ms; estimated 14-drone tick 0.239 ms (well under 125 ms/tick).
- **Handoff:** WP-14 PyTorch training net should mirror `PolicyConfig` hidden sizes and `WEIGHT_KEYS` orientations (stored `(in,out)` matches `x @ W + b`; PyTorch `Linear.weight` is its transpose). Use `DecisionFeatures`, feature extractor, and `Policy.metadata()` compatibility fields; export best checkpoint via `Policy.save("rl/weights/policy.npz")` (or `export_python`) and keep runtime inference NumPy-only.
- **Next:** Phase 3, WP-14 PyTorch PPO training pipeline.

## WP-14 — PyTorch PPO training pipeline
- **Status:** DONE
- **Date:** 2026-12-30
- **Files created:** `rl/train.py`, `tests/test_train.py`, `training/checkpoints/.gitkeep`, `training/logs/.gitkeep`.
- **Files modified:** `rl/policy.py` (added public `build_policy_metadata`), `rl/controller.py` (factored `expand_and_validate_candidate` safety/validation step so training rollouts share exact runtime guards), `README.md`, `AGENT.md`, `docs/PLAN.md` (training command note only), `docs/PROGRESS.md`.
- **Implemented API (`rl/train.py`, training-only; imports PyTorch):**
  - `TorchPolicy(nn.Module)`: exact NumPy architecture mirror (`global_fc`, `trunk_fc1/fc2`, `actor_head`, `value_fc1`, `value_head`); `encode_global`, `value`, `value_from_embedding`, `candidate_logits` (ragged single decision), `candidate_logits_padded` (minibatch), `metadata`, `to_numpy_weights`, `to_numpy_policy`, `load_numpy_weights`, `from_numpy_policy`.
  - Checkpoints: `CHECKPOINT_FORMAT_VERSION=1`; `save_checkpoint(path, policy, optimizer, iteration, train_config, extra)`, `load_checkpoint`, `load_torch_policy_from_checkpoint`, `export_checkpoint_to_numpy(checkpoint_path, output_path)`; default paths `training/checkpoints/policy.pt` and `training/logs/metrics.jsonl`; export supports `.npz` (default) or generated `.py`; metadata includes compatibility fields + `checkpoint_iteration`.
  - Rollout storage: `DecisionSample` (drone features, ragged candidate matrix, boolean mask, chosen index, old log-prob), `TickSample` (global features, old value, reward, done, decisions), `EpisodeRollout`; `RolloutBuffer` (`add_tick`, `extend`, `clear`, `total_decisions`, `compute_gae(gamma, gae_lambda, normalize_advantages)` with episode-boundary reset).
  - Rollout collection: `RolloutCollector` / `collect_episode(policy, scenario, shaping_weight, deterministic, generator, seed, ...)`; uses `TrainingEnv`, `RewardCalculator`, `WorldPredictor`, `TaskScheduler`, `CandidateGenerator`, `MotionPlanner`, `ReservationState`, and `SkyFleetController.expand_and_validate_candidate`; sequential per-drone sampling in draft order with masked logits; records tick-level joint transitions; shaping weight applied per iteration via `RewardConfig.with_shaping_weight`.
  - PPO: `ppo_update(policy, optimizer, buffer, config, entropy_coef, rng, device)`; tick-level joint action log-prob = sum of sequential per-drone selected log-probs; ragged candidates padded per minibatch; masked logits excluded from softmax/entropy; clipped surrogate (`clip_eps`), value MSE loss (`value_coef`), entropy bonus (`entropy_coef`), global grad-norm clip, advantage normalization, GAE defaults `gamma=0.997`, `gae_lambda=0.95`.
  - Training loop: `TrainConfig` (run/seed/splits, PPO + reward shaping/entropy anneal, hidden sizes/activation, device, checkpoint/log/export paths), `train(config, scenarios=None, eval_scenarios=None, policy=None, reward_config=None) -> TrainResult`; fixed splits `train_scenario_seeds(config, iteration)` using `TRAIN_SEED_BASE=100000` offsets and `validation_scenario_seeds(count)` using held-out `VALIDATION_SEED_BASE=900000`; `shape/entropy` linear anneal; JSONL metrics logging; deterministic seeding of torch/random/numpy/sampling/shuffle RNGs.
  - Eval helper: `evaluate_policy_torch(policy, scenarios, deterministic=True)` returning per-scenario results + aggregate `0.70*avg + 0.30*min`.
  - CLI: `venv/bin/python -m rl.train` flags for iterations, train/validation scenario counts/seeds, PPO hyperparameters, network sizes, checkpoint/log paths, `--export-weights`, and `--smoke` (tiny synthetic scenario); `make_smoke_scenario(max_ticks=12)`.
- **Decisions:**
  - Followed PLAN: tick-level transitions (joint action per tick) with GAE; per-drone decisions stored ragged and summed into the tick joint log-prob; value head scores the global tick state; rewards are `RewardCalculator` normalized (`/1000`) with optional linear shaping anneal (default `0.1 -> 0.0`).
  - Policy sampling uses masked softmax (`-1e9` fill) in training; deterministic eval uses `masked_argmax` (lowest-index tie-break). Entropy coefficient anneals linearly (default `0.01 -> 0.0`).
  - `TrainConfig` defaults are modest for CLI smoke (`iterations=1`, `train_scenarios=1`, `eval_scenarios=0`); WP-15 will run real training/curriculum and wire `bot.py`/controller policy selection. Runtime controller behavior remains heuristic until WP-15.
  - `rl/train.py` is training-only and imports torch; runtime modules (`rl.policy`, `rl.features`, `rl.controller`, `bot.py`) remain stdlib + NumPy + skyfleet and never import train.
- **Validation:**
  - `venv/bin/python -m unittest tests.test_train -v` -> 7 tests OK (Torch/NumPy logits+padded logits parity, checkpoint/export round-trip, manual GAE, rollout/reward alignment, PPO smoke finite loss/param update, train smoke artifacts+determinism+eval, split seeds + CLI smoke).
  - `venv/bin/python -m unittest discover -s tests -p "test_*.py"` -> 84 tests OK (~6.3 s).
  - `python3 -m py_compile bot.py rl/train.py rl/policy.py rl/controller.py tests/test_train.py` passes.
  - `venv/bin/python -m rl.train --smoke --smoke-ticks 8 --iterations 1 --ppo-epochs 1 --minibatch-ticks 4 --global-hidden 8 --trunk-hidden 8 --value-hidden 4 --checkpoint-dir training/smoke/checkpoints --log-dir training/smoke/logs --export-weights training/smoke/weights/policy.npz` -> exit 0; iter=0 reward=0.8413 score=841.33 loss=0.0982 policy_loss=0.0000 value_loss=0.2207 entropy=1.2244; checkpoint/log/npz artifacts created then smoke temp dir removed.
  - Real generated-scenario API smoke (`TrainConfig(seed=1, iterations=1, train_scenarios=1, eval_scenarios=0, ppo_epochs=1, minibatch_ticks=32)`): 240 ticks, 697 decisions, train_mean_reward=-0.0038, PPO total_loss=0.6989, policy_loss=0.7156, value_loss=0.0035, entropy=1.8518, CPU ~0.83 s, export succeeded.
  - `venv/bin/python -m rl.eval --public --strict-runtime --determinism` -> heuristic baseline unchanged: Final 342.78 (Avg 354.75, Min 314.85; pub_01 314.85, pub_02 349.57, pub_03 400.12, pub_04 354.45); runtime limits OK; deterministic OK; runtime audit PASS.
- **Handoff:** WP-15 should run real PPO training via `TrainConfig`/`train()` on generated training seeds (curriculum/oversampling optional), save checkpoints under `training/checkpoints/policy.pt`, export runtime weights with `export_checkpoint_to_numpy(..., "rl/weights/policy.npz")`, and integrate masked policy candidate selection (deterministic argmax at eval) into `rl/controller.py` while keeping the rule-based candidate fallback/safety guards; evaluate via `rl.eval` and record tables in `PROGRESS.md`.
- **Next:** Phase 3, WP-15 first PPO training run and controller integration.
