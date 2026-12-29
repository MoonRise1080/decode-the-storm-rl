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
