from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch

    from rl import train as train_mod
    from rl.features import (
        CANDIDATE_DIM,
        DRONE_DIM,
        GLOBAL_DIM,
        FEATURE_SCHEMA,
        FEATURE_VERSION,
    )
    from rl.scenario_gen import sample_training_draft
    from rl.policy import (
        POLICY_ARCH,
        POLICY_FORMAT_VERSION,
        Policy,
        PolicyConfig,
    )
    from rl.env import TrainingEnv
    from rl.train import (
        RolloutBuffer,
        RolloutCollector,
        TickSample,
        TorchPolicy,
        TrainConfig,
        curriculum_level,
        evaluate_policy_torch,
        export_checkpoint_to_numpy,
        load_checkpoint,
        load_torch_policy_from_checkpoint,
        main as train_main,
        ppo_update,
        save_checkpoint,
        train,
        train_scenario_seeds,
        validation_scenario_seeds,
    )
    from rl.weights import load_weight_dict

    TORCH_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    torch = None  # type: ignore[assignment]
    train_mod = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _tiny_scenario(max_ticks: int = 10) -> dict:
    return {
        "id": "train_tiny",
        "name": "Train Tiny",
        "biome": "valley",
        "seed": 321,
        "max_ticks": int(max_ticks),
        "fleet_budget": 80,
        "max_fleet_size": 1,
        "default_fleet": [{"drone_class": "SCOUT", "home_hub": "H1"}],
        "hubs": [
            {
                "id": "H1",
                "name": "Hub 1",
                "x": 100.0,
                "y": 100.0,
                "charge_pads": 1,
            }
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
                "y": 112.0,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": 1.0,
                "priority": "CRITICAL",
                "spawn_tick": 0,
                "deadline_tick": max(2, int(max_ticks) - 2),
                "expire_tick": max(4, int(max_ticks)),
                "base_reward": 100.0,
                "perishable": False,
                "decay_rate": 0.0,
            },
            {
                "id": "O2",
                "x": 120.0,
                "y": 100.0,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": 1.0,
                "priority": "STANDARD",
                "spawn_tick": 0,
                "deadline_tick": max(4, int(max_ticks)),
                "expire_tick": max(6, int(max_ticks) + 2),
                "base_reward": 90.0,
                "perishable": False,
                "decay_rate": 0.0,
            },
        ],
        "hidden_orders": [],
    }


def _small_policy_config(activation: str = "tanh") -> PolicyConfig:
    return PolicyConfig(
        global_hidden=8,
        trunk_hidden=8,
        value_hidden=4,
        activation=activation,
    )


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class TestTorchPolicyAndWeights(unittest.TestCase):
    def test_torch_matches_numpy_and_padded_logits(self) -> None:
        for activation in ("tanh", "relu"):
            config = _small_policy_config(activation)
            np_policy = Policy.random_init(config, seed=5)
            torch_policy = TorchPolicy.from_numpy_policy(np_policy)
            rng = np.random.default_rng(0)
            global_f = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
            drone_f = rng.standard_normal(DRONE_DIM).astype(np.float32)
            candidates = rng.standard_normal(
                (6, CANDIDATE_DIM)
            ).astype(np.float32)
            with torch.no_grad():
                logits_t = torch_policy.candidate_logits(
                    torch.from_numpy(global_f),
                    torch.from_numpy(drone_f),
                    torch.from_numpy(candidates),
                ).numpy()
                value_t = float(
                    torch_policy.value(torch.from_numpy(global_f)).item()
                )
            logits_n = np_policy.candidate_logits(
                global_f, drone_f, candidates
            )
            value_n = np_policy.value(global_f)
            self.assertTrue(np.allclose(logits_t, logits_n, atol=1e-5))
            self.assertAlmostEqual(value_t, value_n, places=5)

            # Padded batch path matches single-decision NumPy scoring.
            decisions = []
            for count in (2, 5, 1):
                decisions.append(
                    rng.standard_normal(
                        (count, CANDIDATE_DIM)
                    ).astype(np.float32)
                )
            max_n = max(len(d) for d in decisions)
            padded = np.zeros((3, max_n, CANDIDATE_DIM), dtype=np.float32)
            for row, d in enumerate(decisions):
                padded[row, : len(d)] = d
            globals_batch = rng.standard_normal(
                (3, GLOBAL_DIM)
            ).astype(np.float32)
            drones_batch = rng.standard_normal(
                (3, DRONE_DIM)
            ).astype(np.float32)
            with torch.no_grad():
                embeddings = torch_policy.encode_global(
                    torch.from_numpy(globals_batch)
                )
                padded_logits = torch_policy.candidate_logits_padded(
                    embeddings,
                    torch.from_numpy(drones_batch),
                    torch.from_numpy(padded),
                ).numpy()
            for row, d in enumerate(decisions):
                expected = np_policy.candidate_logits(
                    globals_batch[row], drones_batch[row], d
                )
                self.assertTrue(
                    np.allclose(padded_logits[row, : len(d)], expected, atol=1e-5)
                )
            exported = torch_policy.to_numpy_policy()
            for key, arr in np_policy.to_weight_dict().items():
                self.assertTrue(
                    np.array_equal(exported.weights[key], arr), key
                )

    def test_checkpoint_and_export_round_trip(self) -> None:
        policy = TorchPolicy(_small_policy_config(), seed=7)
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        rng = np.random.default_rng(11)
        global_f = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
        drone_f = rng.standard_normal(DRONE_DIM).astype(np.float32)
        candidates = rng.standard_normal(
            (4, CANDIDATE_DIM)
        ).astype(np.float32)
        with torch.no_grad():
            expected_logits = policy.candidate_logits(
                torch.from_numpy(global_f),
                torch.from_numpy(drone_f),
                torch.from_numpy(candidates),
            ).numpy()
            expected_value = float(
                policy.value(torch.from_numpy(global_f)).item()
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoints" / "policy.pt"
            save_checkpoint(
                ckpt,
                policy,
                optimizer,
                iteration=4,
                train_config=TrainConfig(iterations=1),
                extra={"note": "unit-test"},
            )
            self.assertTrue(ckpt.is_file())
            payload = load_checkpoint(ckpt)
            self.assertEqual(payload["iteration"], 4)
            self.assertEqual(payload["extra"]["note"], "unit-test")
            self.assertIsNotNone(payload["optimizer_state_dict"])
            loaded = load_torch_policy_from_checkpoint(ckpt)
            with torch.no_grad():
                loaded_logits = loaded.candidate_logits(
                    torch.from_numpy(global_f),
                    torch.from_numpy(drone_f),
                    torch.from_numpy(candidates),
                ).numpy()
                loaded_value = float(
                    loaded.value(torch.from_numpy(global_f)).item()
                )
            self.assertTrue(
                np.allclose(loaded_logits, expected_logits, atol=1e-6)
            )
            self.assertAlmostEqual(loaded_value, expected_value, places=6)

            npz_path = root / "weights" / "policy.npz"
            exported = export_checkpoint_to_numpy(ckpt, npz_path)
            self.assertTrue(npz_path.is_file())
            restored = Policy.load(npz_path)
            self.assertEqual(restored.config, policy.config)
            restored_logits = restored.candidate_logits(
                global_f, drone_f, candidates
            )
            restored_value = restored.value(global_f)
            self.assertTrue(
                np.allclose(restored_logits, expected_logits, atol=1e-5)
            )
            self.assertAlmostEqual(restored_value, expected_value, places=5)
            _, loaded_metadata = load_weight_dict(npz_path)
            self.assertEqual(
                loaded_metadata["format_version"], POLICY_FORMAT_VERSION
            )
            self.assertEqual(loaded_metadata["arch"], POLICY_ARCH)
            self.assertEqual(
                loaded_metadata["feature_version"], FEATURE_VERSION
            )
            self.assertEqual(loaded_metadata["feature_schema"], FEATURE_SCHEMA)
            self.assertEqual(loaded_metadata["checkpoint_iteration"], 4)
            self.assertEqual(exported.config, policy.config)

            py_path = root / "weights" / "policy_generated.py"
            export_checkpoint_to_numpy(ckpt, py_path)
            py_policy = Policy.load(py_path)
            py_logits = py_policy.candidate_logits(
                global_f, drone_f, candidates
            )
            self.assertTrue(
                np.allclose(py_logits, expected_logits, atol=1e-5)
            )


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class TestRolloutsAndPPO(unittest.TestCase):
    def test_rollout_buffer_gae_matches_manual(self) -> None:
        buffer = RolloutBuffer()

        def add(value: float, reward: float, done: bool) -> None:
            buffer.add_tick(
                TickSample(
                    tick=len(buffer),
                    global_features=np.zeros(GLOBAL_DIM, dtype=np.float32),
                    value=value,
                    reward=reward,
                    done=done,
                )
            )

        add(0.5, 1.0, False)
        add(1.0, 2.0, True)
        add(0.2, 0.5, True)
        advantages, returns = buffer.compute_gae(
            0.9, 0.8, normalize_advantages=False
        )
        self.assertTrue(
            np.allclose(advantages, np.array([2.12, 1.0, 0.3]), atol=1e-5)
        )
        self.assertTrue(
            np.allclose(returns, np.array([2.62, 2.0, 0.5]), atol=1e-5)
        )
        norm_adv, norm_ret = buffer.compute_gae(
            0.9, 0.8, normalize_advantages=True
        )
        self.assertAlmostEqual(float(norm_adv.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(norm_adv.std()), 1.0, places=4)
        self.assertTrue(np.allclose(norm_ret, returns, atol=1e-5))
        empty_adv, empty_ret = RolloutBuffer().compute_gae(0.9, 0.8)
        self.assertEqual(empty_adv.shape, (0,))
        self.assertEqual(empty_ret.shape, (0,))

    def test_rollout_collection_and_reward_alignment(self) -> None:
        scenario = _tiny_scenario(max_ticks=10)
        policy = TorchPolicy(_small_policy_config(), seed=3)
        collector = RolloutCollector(policy)
        first = collector.collect_episode(
            scenario, shaping_weight=0.0, deterministic=True
        )
        second = collector.collect_episode(
            scenario, shaping_weight=0.0, deterministic=True
        )
        self.assertEqual(first.ticks, 10)
        self.assertEqual(len(first.buffer), 10)
        self.assertGreater(first.decisions, 0)
        self.assertEqual(first.buffer.total_decisions, first.decisions)
        self.assertTrue(first.buffer.ticks[-1].done)
        self.assertTrue(all(not t.done for t in first.buffer.ticks[:-1]))
        for tick in first.buffer.ticks:
            self.assertEqual(tick.global_features.shape, (GLOBAL_DIM,))
            self.assertEqual(tick.global_features.dtype, np.float32)
            self.assertTrue(np.isfinite(tick.value))
            self.assertTrue(np.isfinite(tick.reward))
        for d1, d2 in zip(first.buffer.ticks, second.buffer.ticks):
            self.assertEqual(d1.reward, d2.reward)
            self.assertEqual(d1.value, d2.value)
            self.assertEqual(
                [d.action_index for d in d1.decisions],
                [d.action_index for d in d2.decisions],
            )
        for tick in first.buffer.ticks:
            for decision in tick.decisions:
                self.assertEqual(decision.drone_features.shape, (DRONE_DIM,))
                self.assertEqual(
                    decision.candidate_features.shape[1], CANDIDATE_DIM
                )
                count = decision.candidate_features.shape[0]
                self.assertEqual(decision.mask.shape, (count,))
                self.assertEqual(decision.mask.dtype, bool)
                self.assertGreaterEqual(decision.action_index, 0)
                self.assertLess(decision.action_index, count)
                self.assertTrue(bool(decision.mask[decision.action_index]))
                self.assertTrue(np.isfinite(decision.old_log_prob))
        official = float(first.score["total_score"]) / 1000.0
        self.assertAlmostEqual(first.total_reward, official, places=6)
        self.assertAlmostEqual(first.core_reward, official, places=6)
        self.assertAlmostEqual(first.shaping_reward, 0.0, places=9)
        self.assertEqual(first.score["stats"]["invalid_actions"], 0)
        self.assertEqual(first.score["stats"]["crashed_drones"], 0)

        shaped = collector.collect_episode(
            scenario, shaping_weight=0.2, deterministic=True
        )
        self.assertAlmostEqual(
            shaped.total_reward,
            shaped.core_reward + shaped.shaping_reward,
            places=6,
        )
        self.assertAlmostEqual(
            shaped.core_reward,
            float(shaped.score["total_score"]) / 1000.0,
            places=6,
        )

        generator = torch.Generator().manual_seed(9)
        stochastic = collector.collect_episode(
            scenario,
            shaping_weight=0.0,
            deterministic=False,
            generator=generator,
        )
        self.assertEqual(stochastic.ticks, 10)
        self.assertGreater(stochastic.decisions, 0)
        self.assertEqual(stochastic.score["stats"]["invalid_actions"], 0)

    def test_v2_domain_randomization_sampler_and_train_smoke(self) -> None:
        scenario = _tiny_scenario(max_ticks=10)
        scenario["seed"] = 3  # heavy-heavy draft mode
        scenario["fleet_budget"] = 400
        scenario["max_fleet_size"] = 3
        sampled: list[tuple[int, int]] = []

        def recording_sampler(sc: dict, seed: int):
            draft = sample_training_draft(sc, seed)
            sampled.append((int(seed), len(draft or [])))
            return draft

        policy = TorchPolicy(_small_policy_config(), seed=5)
        collector = RolloutCollector(
            policy, fleet_draft_sampler=recording_sampler
        )
        rollout = collector.collect_episode(scenario, deterministic=True)
        self.assertEqual(len(rollout.buffer), 10)
        self.assertTrue(rollout.buffer.ticks[-1].done)
        self.assertEqual(len(sampled), 1)
        self.assertEqual(sampled[0][0], 3)
        self.assertIn(sampled[0][1], (2, 3))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = TrainConfig(
                seed=7,
                iterations=1,
                train_scenarios=1,
                eval_scenarios=1,
                eval_every=1,
                v2_domain_randomization=True,
                global_hidden=8,
                trunk_hidden=8,
                value_hidden=4,
                ppo_epochs=1,
                minibatch_ticks=4,
                checkpoint_dir=str(root / "checkpoints"),
                log_dir=str(root / "logs"),
                export_weights_path=str(root / "weights" / "policy.npz"),
            )
            result = train(
                cfg,
                scenarios=[scenario],
                eval_scenarios=[scenario],
            )
            self.assertEqual(len(result.history), 1)
            self.assertTrue(result.history[0]["v2_domain_randomization"])
            _, meta = load_weight_dict(root / "weights" / "policy.npz")
            self.assertEqual(meta["feature_version"], 3)
            self.assertEqual(meta["feature_schema"], "v2")
            self.assertEqual(meta["global_dim"], GLOBAL_DIM)
            self.assertEqual(meta["drone_dim"], DRONE_DIM)
            self.assertEqual(meta["candidate_dim"], CANDIDATE_DIM)

    def test_curriculum_level_schedule(self) -> None:
        cfg = TrainConfig(
            curriculum=True,
            iterations=11,
            curriculum_easy_end=0.2,
            curriculum_medium_end=0.5,
        )
        self.assertEqual(
            [curriculum_level(cfg, i) for i in range(11)],
            [0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        )
        disabled = TrainConfig(curriculum=False)
        self.assertEqual(
            [curriculum_level(disabled, i) for i in range(3)], [2, 2, 2]
        )
        all_easy = TrainConfig(
            curriculum=True,
            iterations=5,
            curriculum_easy_end=1.0,
            curriculum_medium_end=1.0,
        )
        self.assertEqual(
            [curriculum_level(all_easy, i) for i in range(5)], [0] * 5
        )

    def test_collector_matches_runtime_wait_power_guard(self) -> None:
        from rl.controller import SkyFleetController

        scenario = {
            "id": "wait_power_parity",
            "name": "Wait Power Parity",
            "biome": "valley",
            "seed": 7,
            "max_ticks": 12,
            "fleet_budget": 1000,
            "max_fleet_size": 4,
            "drones": [
                {
                    "drone_class": "RUNNER",
                    "home_hub": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "battery": 15.0,
                }
            ],
            "hubs": [
                {
                    "id": "H1",
                    "name": "H1",
                    "x": 100.0,
                    "y": 100.0,
                    "charge_pads": 1,
                }
            ],
            "storms": [],
            "wind_schedule": [{"tick": 0, "vx": 0.0, "vy": 0.0}],
            "no_fly_zones": [],
            "hub_blackouts": [
                {
                    "id": "BO-1",
                    "hub_id": "H1",
                    "warn_tick": 0,
                    "start_tick": 0,
                    "end_tick": 10,
                }
            ],
            "recon_zones": [],
            "orders": [],
            "hidden_orders": [],
        }
        torch_policy = TorchPolicy(_small_policy_config(), seed=1)
        with mock.patch.object(
            SkyFleetController, "select_fleet", return_value=None
        ):
            rollout = RolloutCollector(torch_policy).collect_episode(
                scenario, deterministic=True
            )
        self.assertEqual(len(rollout.buffer.ticks[0].decisions), 0)
        self.assertTrue(rollout.buffer.ticks[-1].done)

        env = TrainingEnv(scenario)
        obs = env.reset()
        ctrl = SkyFleetController(env.init_config)
        ctrl.policy = torch_policy.to_numpy_policy()
        first_actions = ctrl.decide(obs)
        self.assertEqual(len(first_actions), 1)
        self.assertEqual(first_actions[0]["type"], "IDLE")
        self.assertEqual(first_actions[0].get("debug_label"), "wait_power")
        _obs, info = env.step(first_actions)
        self.assertEqual(info.invalid_errors, [])

    def test_ppo_update_smoke_finite_loss_and_parameter_change(self) -> None:
        scenario = _tiny_scenario(max_ticks=10)
        policy = TorchPolicy(_small_policy_config(), seed=13)
        cfg = TrainConfig(
            seed=2,
            ppo_epochs=2,
            minibatch_ticks=4,
            global_hidden=8,
            trunk_hidden=8,
            value_hidden=4,
            clip_eps=0.2,
            gamma=0.997,
            gae_lambda=0.95,
        )
        generator = torch.Generator().manual_seed(4)
        rollout = RolloutCollector(policy).collect_episode(
            scenario, deterministic=False, generator=generator
        )
        before = {
            key: value.detach().clone()
            for key, value in policy.state_dict().items()
        }
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        metrics = ppo_update(
            policy,
            optimizer,
            rollout.buffer,
            cfg,
            entropy_coef=0.01,
            rng=np.random.default_rng(5),
        )
        for key in (
            "total_loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
            "ratio_mean",
            "grad_norm",
        ):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]), key)
        self.assertGreaterEqual(metrics["entropy"], -1e-6)
        changed = any(
            not torch.equal(before[key], value)
            for key, value in policy.state_dict().items()
        )
        self.assertTrue(changed)
        with self.assertRaises(ValueError):
            ppo_update(
                policy,
                optimizer,
                RolloutBuffer(),
                cfg,
                rng=np.random.default_rng(5),
            )

    def test_train_smoke_artifacts_determinism_and_export(self) -> None:
        scenario = _tiny_scenario(max_ticks=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = TrainConfig(
                seed=11,
                iterations=2,
                train_scenarios=1,
                train_seed_start=0,
                eval_scenarios=1,
                eval_every=1,
                global_hidden=8,
                trunk_hidden=8,
                value_hidden=4,
                ppo_epochs=2,
                minibatch_ticks=4,
                shaping_initial=0.05,
                shaping_final=0.0,
                entropy_coef_initial=0.02,
                entropy_coef_final=0.0,
                checkpoint_dir=str(root / "checkpoints"),
                log_dir=str(root / "logs"),
                export_weights_path=str(root / "weights" / "policy.npz"),
            )
            result = train(
                cfg,
                scenarios=[scenario],
                eval_scenarios=[scenario],
            )
            self.assertEqual(len(result.history), 2)
            self.assertAlmostEqual(result.history[0]["shaping_weight"], 0.05)
            self.assertAlmostEqual(result.history[1]["shaping_weight"], 0.0)
            self.assertAlmostEqual(result.history[0]["entropy_coef"], 0.02)
            self.assertAlmostEqual(result.history[1]["entropy_coef"], 0.0)
            for record in result.history:
                for key in (
                    "ppo_total_loss",
                    "ppo_policy_loss",
                    "ppo_value_loss",
                    "ppo_entropy",
                    "train_mean_reward",
                    "train_mean_score",
                    "train_mean_delivered",
                    "train_mean_crashes",
                    "curriculum_level",
                    "eval_final_score",
                    "eval_avg_score",
                    "eval_min_score",
                    "eval_mean_delivered",
                    "eval_total_crashes",
                ):
                    self.assertIn(key, record)
                    self.assertTrue(np.isfinite(record[key]), key)
            self.assertIsNotNone(result.checkpoint_path)
            assert result.checkpoint_path is not None
            self.assertTrue(Path(result.checkpoint_path).is_file())
            self.assertIsNotNone(result.best_checkpoint_path)
            assert result.best_checkpoint_path is not None
            self.assertTrue(Path(result.best_checkpoint_path).is_file())
            self.assertIsNotNone(result.log_path)
            assert result.log_path is not None
            lines = Path(result.log_path).read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(lines), 2)
            for idx, line in enumerate(lines):
                record = json.loads(line)
                self.assertEqual(record["iteration"], idx)
                self.assertTrue(np.isfinite(record["ppo_total_loss"]))
            self.assertIsNotNone(result.exported_weights_path)
            assert result.exported_weights_path is not None
            self.assertTrue(Path(result.exported_weights_path).is_file())
            self.assertIsNotNone(result.last_eval)
            assert result.last_eval is not None
            self.assertEqual(result.last_eval["aggregate"]["scenario_count"], 1)

            loaded_torch = load_torch_policy_from_checkpoint(
                result.best_checkpoint_path
            )
            exported = Policy.load(result.exported_weights_path)
            _, export_meta = load_weight_dict(result.exported_weights_path)
            self.assertEqual(export_meta["checkpoint_source"], "best")
            rng = np.random.default_rng(21)
            g = rng.standard_normal(GLOBAL_DIM).astype(np.float32)
            d = rng.standard_normal(DRONE_DIM).astype(np.float32)
            c = rng.standard_normal((5, CANDIDATE_DIM)).astype(np.float32)
            with torch.no_grad():
                torch_logits = loaded_torch.candidate_logits(
                    torch.from_numpy(g),
                    torch.from_numpy(d),
                    torch.from_numpy(c),
                ).numpy()
                torch_value = float(
                    loaded_torch.value(torch.from_numpy(g)).item()
                )
            self.assertTrue(
                np.allclose(
                    torch_logits,
                    exported.candidate_logits(g, d, c),
                    atol=1e-5,
                )
            )
            self.assertAlmostEqual(
                torch_value, exported.value(g), places=5
            )

            # Evaluation helper works standalone and is deterministic.
            eval_first = evaluate_policy_torch(
                loaded_torch, [scenario], deterministic=True
            )
            eval_second = evaluate_policy_torch(
                loaded_torch, [scenario], deterministic=True
            )
            self.assertEqual(eval_first, eval_second)
            self.assertTrue(
                np.isfinite(eval_first["aggregate"]["final_score"])
            )

            # Two runs with the same seed produce identical histories/weights.
            cfg2 = replace(
                cfg,
                iterations=1,
                checkpoint_dir=str(root / "checkpoints2"),
                log_dir=str(root / "logs2"),
                export_weights_path=None,
            )
            run_a = train(cfg2, scenarios=[scenario], eval_scenarios=[])
            run_b = train(cfg2, scenarios=[scenario], eval_scenarios=[])
            self.assertEqual(run_a.history, run_b.history)
            for key, value in run_a.policy.state_dict().items():
                self.assertTrue(
                    torch.equal(value, run_b.policy.state_dict()[key]), key
                )

    def test_train_scenario_split_seeds_and_cli_smoke(self) -> None:
        cfg = TrainConfig(train_scenarios=2, train_seed_start=3)
        seeds0 = train_scenario_seeds(cfg, 0)
        seeds1 = train_scenario_seeds(cfg, 1)
        self.assertEqual(len(seeds0), 2)
        self.assertEqual(seeds0, train_scenario_seeds(cfg, 0))
        self.assertNotEqual(seeds0, seeds1)
        val = validation_scenario_seeds(2)
        self.assertEqual(len(val), 2)
        self.assertEqual(len(validation_scenario_seeds(999)), 16)
        self.assertTrue(set(seeds0).isdisjoint(set(val)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = train_main(
                    [
                        "--smoke",
                        "--smoke-ticks",
                        "8",
                        "--iterations",
                        "1",
                        "--eval-scenarios",
                        "1",
                        "--eval-every",
                        "1",
                        "--ppo-epochs",
                        "1",
                        "--minibatch-ticks",
                        "4",
                        "--global-hidden",
                        "8",
                        "--trunk-hidden",
                        "8",
                        "--value-hidden",
                        "4",
                        "--checkpoint-dir",
                        str(root / "checkpoints"),
                        "--log-dir",
                        str(root / "logs"),
                        "--export-weights",
                        str(root / "weights" / "policy.npz"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue((root / "checkpoints" / "policy.pt").is_file())
            self.assertTrue((root / "logs" / "metrics.jsonl").is_file())
            self.assertTrue((root / "weights" / "policy.npz").is_file())
            output = stdout.getvalue()
            self.assertIn("checkpoint:", output)
            self.assertIn("training start:", output)
            self.assertIn("iter=0/0 score=", output)
            self.assertIn("eval_final=", output)


if __name__ == "__main__":
    unittest.main()
