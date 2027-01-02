"""PyTorch masked PPO training pipeline for Decode the Storm (training-only).

Runtime dependency note: this module imports PyTorch and is never imported by
`bot.py` or runtime controller modules. Runtime inference uses `rl.policy`
(stdlib + NumPy only); `export_checkpoint_to_numpy()` bridges a trained
PyTorch checkpoint to the NumPy weight format (`rl/weights/policy.npz`).

Architecture mirrors `rl/policy.py` exactly:
- global encoder: GLOBAL_DIM -> global_hidden -> activation
- shared candidate trunk over [global_embedding, drone_features,
  candidate_features]: (global_hidden + DRONE_DIM + CANDIDATE_DIM)
  -> trunk_hidden -> activation -> trunk_hidden -> activation
- actor head: trunk_hidden -> 1 logit per candidate
- value head: global_hidden -> value_hidden -> activation -> 1 scalar value

PPO data model is tick-level (joint action per tick): each `TickSample` stores
global features, old value, reward, done, and ragged per-drone decisions
(`DecisionSample` with candidate matrix, mask, chosen index, old log-prob).
During PPO updates candidate matrices are padded per minibatch; masked logits
are excluded from softmax/entropy and per-tick joint log-probs are summed over
the tick's sequential per-drone decisions before computing the clipped ratio.

Optional `TrainConfig.v2_domain_randomization` (`--v2-domain-randomization`)
uses the targeted v2 scenario generator and the training-only deterministic
50/25/25 no-heavy/mixed-heavy/heavy-heavy fleet draft sampler for training and
validation-side evaluation; runtime recruiter selection is unchanged until
WP-22.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from skyfleet.scoring import aggregate_round_scores

from .candidates import (
    ReservationState,
    commit_candidate,
    valid_mask,
)
from .controller import SkyFleetController
from .env import TrainingEnv
from .features import (
    CANDIDATE_DIM,
    DRONE_DIM,
    GLOBAL_DIM,
    coerce_mask,
    extract_candidate_matrix,
    extract_drone_features,
    extract_global_features,
)
from .policy import (
    Policy,
    PolicyConfig,
    build_policy_metadata,
    masked_argmax,
)
from .rewards import RewardCalculator, RewardConfig, shaping_schedule
from .scenario_gen import (
    VALIDATION_SEED_COUNT,
    generate_curriculum_scenario,
    generate_scenario,
    generate_v2_curriculum_scenario,
    generate_v2_scenario,
    sample_training_draft,
    train_seed,
    validation_seed,
)
from .utils import find_dock_hub

CHECKPOINT_FORMAT_VERSION = 1
DEFAULT_LOG_NAME = "metrics.jsonl"
MASKED_LOGIT_VALUE = -1.0e9


# ---------------------------------------------------------------------- config
@dataclass
class TrainConfig:
    """Hyperparameters, splits, and artifact paths for PPO training."""

    seed: int = 0
    iterations: int = 1
    train_scenarios: int = 1
    train_seed_start: int = 0
    eval_scenarios: int = 0
    eval_every: int = 1
    curriculum: bool = False
    curriculum_easy_end: float = 0.3
    curriculum_medium_end: float = 0.6
    v2_domain_randomization: bool = False

    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef_initial: float = 0.01
    entropy_coef_final: float = 0.0
    shaping_initial: float = 0.1
    shaping_final: float = 0.0
    learning_rate: float = 3.0e-4
    ppo_epochs: int = 4
    minibatch_ticks: int = 64
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True

    global_hidden: int = 64
    trunk_hidden: int = 64
    value_hidden: int = 32
    activation: str = "tanh"
    device: str = "cpu"

    checkpoint_dir: str = "training/checkpoints"
    log_dir: str = "training/logs"
    checkpoint_name: str = "policy.pt"
    best_checkpoint_name: str = "best_policy.pt"
    export_weights_path: str | None = None
    save_every: int = 1

    def __post_init__(self) -> None:
        if int(self.iterations) < 1:
            raise ValueError("iterations must be >= 1")
        if int(self.train_scenarios) < 1:
            raise ValueError("train_scenarios must be >= 1")
        if int(self.ppo_epochs) < 1:
            raise ValueError("ppo_epochs must be >= 1")
        if int(self.minibatch_ticks) < 1:
            raise ValueError("minibatch_ticks must be >= 1")
        if int(self.save_every) < 1:
            raise ValueError("save_every must be >= 1")
        if not (0.0 <= float(self.clip_eps) < 1.0):
            raise ValueError("clip_eps must be in [0, 1)")
        if float(self.gamma) <= 0.0:
            raise ValueError("gamma must be > 0")
        if not (0.0 <= float(self.gae_lambda) <= 1.0):
            raise ValueError("gae_lambda must be in [0, 1]")
        if int(self.eval_scenarios) < 0:
            raise ValueError("eval_scenarios must be >= 0")
        if int(self.eval_every) < 1:
            raise ValueError("eval_every must be >= 1")
        if not (0.0 <= float(self.curriculum_easy_end) <= 1.0):
            raise ValueError("curriculum_easy_end must be in [0, 1]")
        if not (
            float(self.curriculum_easy_end)
            <= float(self.curriculum_medium_end)
            <= 1.0
        ):
            raise ValueError(
                "curriculum_medium_end must be in "
                "[curriculum_easy_end, 1]"
            )
        self.policy_config()  # Validate network config early.

    def policy_config(self) -> PolicyConfig:
        return PolicyConfig(
            global_hidden=int(self.global_hidden),
            trunk_hidden=int(self.trunk_hidden),
            value_hidden=int(self.value_hidden),
            activation=str(self.activation),
        )


def train_scenario_seeds(config: TrainConfig, iteration: int) -> list[int]:
    """Deterministic training scenario seeds for one iteration."""
    base = int(config.train_seed_start) + int(iteration) * int(
        config.train_scenarios
    )
    return [train_seed(base + offset) for offset in range(int(config.train_scenarios))]


def validation_scenario_seeds(count: int) -> list[int]:
    """Deterministic held-out validation seeds (clamped to available suite)."""
    limit = max(0, min(int(count), VALIDATION_SEED_COUNT))
    return [validation_seed(index) for index in range(limit)]


def curriculum_level(config: TrainConfig, iteration: int) -> int:
    """Return curriculum stage: 0=easy, 1=medium, 2=full (or 2 if disabled)."""
    if not config.curriculum:
        return 2
    if float(config.curriculum_easy_end) >= 1.0:
        return 0
    if int(config.iterations) > 1:
        progress = float(iteration) / float(config.iterations - 1)
    else:
        progress = 0.0
    if progress < float(config.curriculum_easy_end):
        return 0
    if progress < float(config.curriculum_medium_end):
        return 1
    return 2


def linear_schedule(progress: float, initial: float, final: float) -> float:
    """Linear interpolation from `initial` to `final` over progress in [0, 1]."""
    p = min(1.0, max(0.0, float(progress)))
    return float(initial) * (1.0 - p) + float(final) * p


# ---------------------------------------------------------------------- torch net
class TorchPolicy(nn.Module):
    """PyTorch policy/value network mirroring `rl.policy.Policy` exactly."""

    def __init__(
        self,
        config: PolicyConfig | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        if seed is not None:
            torch.manual_seed(int(seed))
        e = self.config.global_hidden
        t = self.config.trunk_hidden
        v = self.config.value_hidden
        self.global_fc = nn.Linear(GLOBAL_DIM, e)
        self.trunk_fc1 = nn.Linear(e + DRONE_DIM + CANDIDATE_DIM, t)
        self.trunk_fc2 = nn.Linear(t, t)
        self.actor_head = nn.Linear(t, 1)
        self.value_fc1 = nn.Linear(e, v)
        self.value_head = nn.Linear(v, 1)

    # ------------------------------------------------------------------ activations / layers
    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.activation == "tanh":
            return torch.tanh(x)
        if self.config.activation == "relu":
            return torch.relu(x)
        raise ValueError(f"Unsupported activation {self.config.activation!r}.")

    def encode_global(self, global_features: torch.Tensor) -> torch.Tensor:
        """Encode features with shape (..., GLOBAL_DIM) -> (..., global_hidden)."""
        if global_features.shape[-1] != GLOBAL_DIM:
            raise ValueError(
                f"global_features last dim must be {GLOBAL_DIM}; "
                f"got shape {tuple(global_features.shape)}."
            )
        return self._activate(self.global_fc(global_features))

    def value_from_embedding(self, embedding: torch.Tensor) -> torch.Tensor:
        """Map embeddings with shape (..., global_hidden) -> scalar values (...)."""
        hidden = self._activate(self.value_fc1(embedding))
        return self.value_head(hidden).squeeze(-1)

    def value(self, global_features: torch.Tensor) -> torch.Tensor:
        """Estimate state value from features with shape (..., GLOBAL_DIM)."""
        return self.value_from_embedding(self.encode_global(global_features))

    def candidate_logits(
        self,
        global_features: torch.Tensor,
        drone_features: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score one ragged decision: (G,), (D,), (N, C) -> logits (N,)."""
        if global_features.ndim != 1 or global_features.shape[0] != GLOBAL_DIM:
            raise ValueError(
                f"global_features must have shape ({GLOBAL_DIM},); "
                f"got {tuple(global_features.shape)}."
            )
        if drone_features.ndim != 1 or drone_features.shape[0] != DRONE_DIM:
            raise ValueError(
                f"drone_features must have shape ({DRONE_DIM},); "
                f"got {tuple(drone_features.shape)}."
            )
        if (
            candidate_features.ndim != 2
            or candidate_features.shape[1] != CANDIDATE_DIM
        ):
            raise ValueError(
                f"candidate_features must have shape (N, {CANDIDATE_DIM}); "
                f"got {tuple(candidate_features.shape)}."
            )
        count = candidate_features.shape[0]
        if count == 0:
            return candidate_features.new_zeros((0,))
        embedding = self.encode_global(global_features.unsqueeze(0))
        emb_rows = embedding.expand(count, -1)
        drone_rows = drone_features.unsqueeze(0).expand(count, -1)
        trunk_input = torch.cat(
            [emb_rows, drone_rows, candidate_features], dim=-1
        )
        hidden = self._activate(self.trunk_fc1(trunk_input))
        hidden = self._activate(self.trunk_fc2(hidden))
        return self.actor_head(hidden).squeeze(-1)

    def candidate_logits_padded(
        self,
        decision_embeddings: torch.Tensor,
        drone_features: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score padded decisions: (D,E), (D,Drone), (D,M,Cand) -> (D,M)."""
        if decision_embeddings.ndim != 2:
            raise ValueError(
                "decision_embeddings must have shape (num_decisions, global_hidden)."
            )
        if drone_features.ndim != 2:
            raise ValueError(
                "drone_features must have shape (num_decisions, DRONE_DIM)."
            )
        if candidate_features.ndim != 3:
            raise ValueError(
                "candidate_features must have shape (num_decisions, max_n, CANDIDATE_DIM)."
            )
        num_decisions, max_n, _ = candidate_features.shape
        if num_decisions == 0:
            return candidate_features.new_zeros((0, max_n))
        emb = decision_embeddings.unsqueeze(1).expand(-1, max_n, -1)
        drone = drone_features.unsqueeze(1).expand(-1, max_n, -1)
        trunk_input = torch.cat([emb, drone, candidate_features], dim=-1)
        hidden = self._activate(self.trunk_fc1(trunk_input))
        hidden = self._activate(self.trunk_fc2(hidden))
        return self.actor_head(hidden).squeeze(-1)

    # ------------------------------------------------------------------ numpy bridge / metadata
    def metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        return build_policy_metadata(self.config, extra)

    def to_numpy_weights(self) -> dict[str, np.ndarray]:
        def linear_weight(module: nn.Linear) -> np.ndarray:
            return (
                module.weight.detach()
                .cpu()
                .numpy()
                .T.astype(np.float32, copy=True)
            )

        def bias(module: nn.Linear) -> np.ndarray:
            return (
                module.bias.detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=True)
            )

        return {
            "global_w": linear_weight(self.global_fc),
            "global_b": bias(self.global_fc),
            "trunk_w1": linear_weight(self.trunk_fc1),
            "trunk_b1": bias(self.trunk_fc1),
            "trunk_w2": linear_weight(self.trunk_fc2),
            "trunk_b2": bias(self.trunk_fc2),
            "actor_w": linear_weight(self.actor_head),
            "actor_b": bias(self.actor_head),
            "value_w1": linear_weight(self.value_fc1),
            "value_b1": bias(self.value_fc1),
            "value_w2": linear_weight(self.value_head),
            "value_b2": bias(self.value_head),
        }

    def to_numpy_policy(
        self, extra_metadata: dict[str, Any] | None = None
    ) -> Policy:
        return Policy.from_weight_dict(
            self.to_numpy_weights(),
            build_policy_metadata(self.config, extra_metadata),
        )

    def load_numpy_weights(self, weights: dict[str, np.ndarray]) -> None:
        validated = Policy.from_weight_dict(
            weights, build_policy_metadata(self.config)
        ).to_weight_dict()

        def copy_linear(module: nn.Linear, w_key: str, b_key: str) -> None:
            with torch.no_grad():
                module.weight.copy_(
                    torch.as_tensor(validated[w_key].T.copy())
                )
                module.bias.copy_(torch.as_tensor(validated[b_key].copy()))

        copy_linear(self.global_fc, "global_w", "global_b")
        copy_linear(self.trunk_fc1, "trunk_w1", "trunk_b1")
        copy_linear(self.trunk_fc2, "trunk_w2", "trunk_b2")
        copy_linear(self.actor_head, "actor_w", "actor_b")
        copy_linear(self.value_fc1, "value_w1", "value_b1")
        copy_linear(self.value_head, "value_w2", "value_b2")

    @classmethod
    def from_numpy_policy(cls, policy: Policy) -> "TorchPolicy":
        net = cls(policy.config)
        net.load_numpy_weights(policy.to_weight_dict())
        return net


# ---------------------------------------------------------------------- checkpoints
def save_checkpoint(
    path: str | Path,
    policy: TorchPolicy,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    iteration: int = 0,
    train_config: TrainConfig | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a PyTorch training checkpoint (`.pt`) under `training/checkpoints/`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "policy_config": asdict(policy.config),
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "iteration": int(iteration),
        "train_config": asdict(train_config) if train_config is not None else None,
        "extra": dict(extra or {}),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load and validate a PyTorch training checkpoint."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dict.")
    version = payload.get("checkpoint_format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible checkpoint_format_version {version!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}."
        )
    for key in ("policy_config", "model_state_dict"):
        if key not in payload:
            raise ValueError(f"Checkpoint missing required key {key!r}.")
    return payload


def load_torch_policy_from_checkpoint(path: str | Path) -> TorchPolicy:
    """Rebuild a TorchPolicy from a saved checkpoint."""
    payload = load_checkpoint(path)
    config = PolicyConfig(**dict(payload["policy_config"]))
    policy = TorchPolicy(config)
    policy.load_state_dict(payload["model_state_dict"])
    policy.eval()
    return policy


def export_checkpoint_to_numpy(
    checkpoint_path: str | Path,
    output_path: str | Path | None = None,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Policy:
    """Export a PyTorch checkpoint to a NumPy `Policy` / runtime weight artifact."""
    payload = load_checkpoint(checkpoint_path)
    torch_policy = load_torch_policy_from_checkpoint(checkpoint_path)
    extra = dict(extra_metadata or {})
    extra.setdefault("checkpoint_iteration", int(payload.get("iteration", 0)))
    numpy_policy = torch_policy.to_numpy_policy(extra)
    if output_path is not None:
        out = Path(output_path)
        if out.suffix == ".py":
            numpy_policy.export_python(out, extra_metadata=extra)
        else:
            numpy_policy.save(out, extra_metadata=extra)
    return numpy_policy


# ---------------------------------------------------------------------- rollout data
@dataclass
class DecisionSample:
    """One sequential per-drone candidate decision inside a tick."""

    drone_features: np.ndarray
    candidate_features: np.ndarray
    mask: np.ndarray
    action_index: int
    old_log_prob: float
    drone_id: str = ""
    kind: str = ""


@dataclass
class TickSample:
    """One tick-level transition (joint action = all decisions for the tick)."""

    tick: int
    global_features: np.ndarray
    value: float
    reward: float
    done: bool
    decisions: list[DecisionSample] = field(default_factory=list)
    episode_id: int = 0


@dataclass
class EpisodeRollout:
    """Rollout collected from one complete scenario episode."""

    scenario_id: str
    buffer: "RolloutBuffer"
    total_reward: float
    core_reward: float
    shaping_reward: float
    score: dict[str, Any]
    ticks: int
    decisions: int


@dataclass
class TrainResult:
    """Artifacts returned by `train()`."""

    policy: TorchPolicy
    history: list[dict[str, Any]]
    checkpoint_path: str | None
    log_path: str | None
    exported_weights_path: str | None
    numpy_policy: Policy | None
    best_checkpoint_path: str | None = None
    last_eval: dict[str, Any] | None = None


class RolloutBuffer:
    """Tick-level rollout storage with ragged per-drone candidate decisions."""

    def __init__(self) -> None:
        self.ticks: list[TickSample] = []

    def __len__(self) -> int:
        return len(self.ticks)

    def clear(self) -> None:
        self.ticks.clear()

    @property
    def total_decisions(self) -> int:
        return sum(len(tick.decisions) for tick in self.ticks)

    def add_tick(self, tick: TickSample) -> None:
        self.ticks.append(tick)

    def extend(self, other: "RolloutBuffer") -> None:
        self.ticks.extend(other.ticks)

    def compute_gae(
        self,
        gamma: float,
        gae_lambda: float,
        *,
        normalize_advantages: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (advantages, returns) per tick using episode-reset GAE."""
        n = len(self.ticks)
        if n == 0:
            zeros = np.zeros((0,), dtype=np.float32)
            return zeros, zeros.copy()
        values = np.asarray(
            [float(t.value) for t in self.ticks], dtype=np.float64
        )
        rewards = np.asarray(
            [float(t.reward) for t in self.ticks], dtype=np.float64
        )
        dones = np.asarray(
            [bool(t.done) for t in self.ticks], dtype=bool
        )
        advantages = np.zeros((n,), dtype=np.float64)
        next_value = 0.0
        next_gae = 0.0
        for index in range(n - 1, -1, -1):
            if dones[index]:
                next_value = 0.0
                next_gae = 0.0
            delta = (
                rewards[index]
                + float(gamma) * next_value
                - values[index]
            )
            advantages[index] = (
                delta + float(gamma) * float(gae_lambda) * next_gae
            )
            next_value = values[index]
            next_gae = advantages[index]
        returns = advantages + values
        if normalize_advantages and n > 1:
            mean = float(advantages.mean())
            std = float(advantages.std())
            if std > 1e-8:
                advantages = (advantages - mean) / (std + 1e-8)
        return (
            advantages.astype(np.float32),
            returns.astype(np.float32),
        )


# ---------------------------------------------------------------------- rollout collection
class RolloutCollector:
    """Collect tick-level rollouts from `TrainingEnv` using runtime planner pieces."""

    def __init__(
        self,
        policy: TorchPolicy,
        *,
        device: str | torch.device = "cpu",
        reward_config: RewardConfig | None = None,
        fleet_draft_sampler: Any | None = None,
    ) -> None:
        self.policy = policy
        self.device = torch.device(device)
        self.reward_config = reward_config or RewardConfig()
        self.fleet_draft_sampler = fleet_draft_sampler

    def _select_index(
        self,
        logits: torch.Tensor,
        mask: torch.Tensor,
        mask_np: np.ndarray,
        *,
        deterministic: bool,
        generator: torch.Generator | None,
    ) -> tuple[int | None, float]:
        masked_logits = logits.masked_fill(~mask, MASKED_LOGIT_VALUE)
        log_probs = torch.log_softmax(masked_logits, dim=0)
        if deterministic:
            index = masked_argmax(logits.detach().cpu().numpy(), mask_np)
        else:
            probs = torch.softmax(masked_logits, dim=0)
            sample = torch.multinomial(
                probs, num_samples=1, generator=generator
            )
            index = int(sample.item())
        if index is None:
            return None, 0.0
        return int(index), float(log_probs[index].item())

    def collect_episode(
        self,
        scenario: dict[str, Any],
        *,
        shaping_weight: float = 0.0,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        seed: int | None = None,
        fleet_draft: list[dict[str, str]] | None = None,
        reward_config: RewardConfig | None = None,
        episode_id: int = 0,
    ) -> EpisodeRollout:
        """Run one full scenario episode and return its rollout buffer."""
        env = TrainingEnv(scenario)
        env.reset(seed=seed)
        if fleet_draft is None and self.fleet_draft_sampler is not None:
            draft_seed = (
                int(seed)
                if seed is not None
                else int(scenario.get("seed", 0))
            )
            draft = self.fleet_draft_sampler(scenario, draft_seed)
        elif fleet_draft is None:
            draft = SkyFleetController(env.init_config).select_fleet(
                env.init_config
            )
        else:
            draft = fleet_draft
        if draft is None:
            draft = SkyFleetController(env.init_config).select_fleet(
                env.init_config
            )
        obs = env.reset(seed=seed, fleet_draft=draft)
        controller = SkyFleetController(env.init_config)
        predictor = controller.predictor
        scheduler = controller.scheduler
        planner = controller.planner
        candidate_generator = controller.generator

        base_reward_cfg = reward_config or self.reward_config
        reward_calc = RewardCalculator(
            env.total_possible_weighted,
            base_reward_cfg.with_shaping_weight(shaping_weight),
            initial_observation=obs,
        )

        buffer = RolloutBuffer()
        total_reward = 0.0
        core_reward = 0.0
        shaping_reward = 0.0
        decision_count = 0
        tick_count = 0
        self.policy.eval()
        device = self.device

        while not env.done:
            tick_now = int(obs.get("tick", 0))
            predictor.update(obs)
            tasks = scheduler.schedule(obs, predictor, planner)
            tasks_by_drone = {task.drone_id: task for task in tasks}
            reservations = ReservationState()
            global_features = extract_global_features(obs)
            global_tensor = torch.as_tensor(
                global_features, dtype=torch.float32, device=device
            )
            with torch.no_grad():
                tick_value = float(
                    self.policy.value(global_tensor.unsqueeze(0))
                    .reshape(-1)[0]
                    .item()
                )

            decisions: list[DecisionSample] = []
            actions: list[dict[str, Any]] = []
            tick_decision_count = 0
            for drone in obs.get("drones", []):
                if drone.get("crashed", False):
                    continue
                did = drone["id"]
                task = tasks_by_drone.get(did)
                candidates = candidate_generator.generate(
                    obs, drone, predictor, reservations
                )
                if not candidates:
                    actions.append(
                        {"type": "IDLE", "drone_id": did, "debug_label": "idle"}
                    )
                    continue
                mask = valid_mask(candidates, reservations, obs)
                valid_candidates = [
                    c for c, ok in zip(candidates, mask) if ok
                ]
                if not valid_candidates:
                    actions.append(
                        {"type": "IDLE", "drone_id": did, "debug_label": "idle"}
                    )
                    continue
                # Mirror runtime `SkyFleetController.decide`: docked drones
                # waiting for power at an outage hub hold position until power
                # returns or a pad frees instead of selecting another action.
                matching = (
                    [
                        c
                        for c in valid_candidates
                        if controller.scheduler._candidate_matches_task(c, task)
                    ]
                    if task is not None
                    else []
                )
                if (
                    not matching
                    and task is not None
                    and task.kind == "charge"
                ):
                    docked = find_dock_hub(
                        float(drone["x"]),
                        float(drone["y"]),
                        obs.get("hubs", []),
                    )
                    if docked is not None and task.hub_id == docked["id"]:
                        actions.append(
                            {
                                "type": "IDLE",
                                "drone_id": did,
                                "debug_label": "wait_power",
                            }
                        )
                        continue
                drone_features = extract_drone_features(obs, drone)
                for candidate in candidates:
                    candidate.score = float(
                        controller.heuristic_candidate_score(candidate, obs)
                    )
                policy_mask = controller.policy_candidate_mask(
                    obs, drone, candidates, mask, task=task
                )
                controller.planner.annotate_candidate_metadata(
                    candidates, drone, obs, predictor, task
                )
                candidate_features = extract_candidate_matrix(
                    obs, drone, candidates, task
                )
                mask_np = coerce_mask(policy_mask, len(candidates))
                mask_tensor = torch.as_tensor(
                    mask_np, dtype=torch.bool, device=device
                )
                with torch.no_grad():
                    drone_tensor = torch.as_tensor(
                        drone_features, dtype=torch.float32, device=device
                    )
                    candidate_tensor = torch.as_tensor(
                        candidate_features, dtype=torch.float32, device=device
                    )
                    logits = self.policy.candidate_logits(
                        global_tensor, drone_tensor, candidate_tensor
                    )
                    index, old_log_prob = self._select_index(
                        logits,
                        mask_tensor,
                        mask_np,
                        deterministic=deterministic,
                        generator=generator,
                    )
                if index is None:
                    actions.append(
                        {"type": "IDLE", "drone_id": did, "debug_label": "idle"}
                    )
                    continue
                chosen = candidates[index]
                decisions.append(
                    DecisionSample(
                        drone_features=drone_features,
                        candidate_features=candidate_features,
                        mask=mask_np,
                        action_index=int(index),
                        old_log_prob=float(old_log_prob),
                        drone_id=did,
                        kind=chosen.kind,
                    )
                )
                tick_decision_count += 1
                action = controller.expand_and_validate_candidate(
                    chosen, drone, obs, reservations
                )
                actions.append(action)
                if action.get("type") != "IDLE":
                    commit_candidate(chosen, reservations, obs)

            next_obs, info = env.step(actions)
            breakdown = reward_calc.compute(info)
            done = bool(info.done or env.done)
            buffer.add_tick(
                TickSample(
                    tick=tick_now,
                    global_features=global_features,
                    value=tick_value,
                    reward=float(breakdown.total),
                    done=done,
                    decisions=decisions,
                    episode_id=int(episode_id),
                )
            )
            total_reward += float(breakdown.total)
            core_reward += float(breakdown.core)
            shaping_reward += float(breakdown.shaping)
            decision_count += tick_decision_count
            tick_count += 1
            obs = next_obs

        score_data = dict(env.engine.get_score()) if env.engine is not None else {}
        return EpisodeRollout(
            scenario_id=str(scenario.get("id", "unknown")),
            buffer=buffer,
            total_reward=float(total_reward),
            core_reward=float(core_reward),
            shaping_reward=float(shaping_reward),
            score=score_data,
            ticks=tick_count,
            decisions=decision_count,
        )


def collect_episode(
    policy: TorchPolicy,
    scenario: dict[str, Any],
    *,
    shaping_weight: float = 0.0,
    deterministic: bool = False,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    reward_config: RewardConfig | None = None,
) -> EpisodeRollout:
    """Convenience wrapper around `RolloutCollector.collect_episode`."""
    collector = RolloutCollector(
        policy, device=device, reward_config=reward_config
    )
    return collector.collect_episode(
        scenario,
        shaping_weight=shaping_weight,
        deterministic=deterministic,
        generator=generator,
        seed=seed,
    )


# ---------------------------------------------------------------------- PPO update
def _collate_minibatch(
    buffer: RolloutBuffer,
    indices: Sequence[int],
    advantages: np.ndarray,
    returns: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    ticks = [buffer.ticks[i] for i in indices]
    global_np = np.stack([t.global_features for t in ticks]).astype(np.float32)
    indices_np = np.asarray(list(indices), dtype=np.int64)
    global_t = torch.as_tensor(global_np, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(
        advantages[indices_np], dtype=torch.float32, device=device
    )
    ret_t = torch.as_tensor(
        returns[indices_np], dtype=torch.float32, device=device
    )

    flat_decisions: list[tuple[int, DecisionSample]] = []
    for local_tick, tick in enumerate(ticks):
        for decision in tick.decisions:
            flat_decisions.append((local_tick, decision))

    result: dict[str, Any] = {
        "global": global_t,
        "advantages": adv_t,
        "returns": ret_t,
        "num_ticks": len(ticks),
        "num_decisions": len(flat_decisions),
    }
    if not flat_decisions:
        return result

    max_n = max(d.candidate_features.shape[0] for _, d in flat_decisions)
    num_decisions = len(flat_decisions)
    candidate_np = np.zeros(
        (num_decisions, max_n, CANDIDATE_DIM), dtype=np.float32
    )
    mask_np = np.zeros((num_decisions, max_n), dtype=bool)
    drone_np = np.zeros((num_decisions, DRONE_DIM), dtype=np.float32)
    action_np = np.zeros((num_decisions,), dtype=np.int64)
    old_logp_np = np.zeros((num_decisions,), dtype=np.float32)
    tick_idx_np = np.zeros((num_decisions,), dtype=np.int64)
    for row, (local_tick, decision) in enumerate(flat_decisions):
        count = decision.candidate_features.shape[0]
        candidate_np[row, :count] = decision.candidate_features
        mask_np[row, :count] = decision.mask
        drone_np[row] = decision.drone_features
        action_np[row] = decision.action_index
        old_logp_np[row] = decision.old_log_prob
        tick_idx_np[row] = local_tick

    result.update(
        {
            "candidates": torch.as_tensor(candidate_np, device=device),
            "mask": torch.as_tensor(mask_np, device=device),
            "drones": torch.as_tensor(drone_np, device=device),
            "actions": torch.as_tensor(action_np, device=device),
            "old_log_probs": torch.as_tensor(old_logp_np, device=device),
            "decision_tick_index": torch.as_tensor(
                tick_idx_np, device=device
            ),
        }
    )
    return result


def _ppo_minibatch_step(
    policy: TorchPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    config: TrainConfig,
    entropy_coef: float,
) -> dict[str, float]:
    embeddings = policy.encode_global(batch["global"])
    values = policy.value_from_embedding(embeddings)
    value_loss = 0.5 * torch.mean(
        (values - batch["returns"]) ** 2
    )

    policy_loss = values.new_zeros(())
    entropy = values.new_zeros(())
    approx_kl = 0.0
    clip_fraction = 0.0
    ratio_mean = 1.0
    if batch["num_decisions"] > 0:
        decision_tick = batch["decision_tick_index"]
        decision_embeddings = embeddings[decision_tick]
        logits = policy.candidate_logits_padded(
            decision_embeddings,
            batch["drones"],
            batch["candidates"],
        )
        mask = batch["mask"]
        masked_logits = logits.masked_fill(~mask, MASKED_LOGIT_VALUE)
        log_probs = torch.log_softmax(masked_logits, dim=1)
        probs = log_probs.exp()
        entropy_terms = torch.where(
            mask, probs * log_probs, torch.zeros_like(probs)
        )
        entropy = -entropy_terms.sum(dim=1).mean()
        selected = log_probs.gather(
            1, batch["actions"].unsqueeze(1)
        ).squeeze(1)

        num_ticks = int(batch["num_ticks"])
        new_joint = torch.zeros(
            num_ticks, dtype=torch.float32, device=values.device
        ).index_add(0, decision_tick, selected)
        old_joint = torch.zeros_like(new_joint).index_add(
            0, decision_tick, batch["old_log_probs"]
        )
        tick_has_decisions = torch.zeros(
            num_ticks, dtype=torch.bool, device=values.device
        ).index_fill(0, decision_tick, True)
        ratio = torch.exp(
            new_joint[tick_has_decisions]
            - old_joint[tick_has_decisions]
        )
        adv = batch["advantages"][tick_has_decisions]
        clipped_ratio = torch.clamp(
            ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps
        )
        surrogate = torch.minimum(ratio * adv, clipped_ratio * adv)
        policy_loss = -surrogate.mean()
        with torch.no_grad():
            approx_kl = float(
                ((ratio - 1.0) - torch.log(ratio + 1e-8)).mean().item()
            )
            clip_fraction = float(
                ((ratio - 1.0).abs() > config.clip_eps)
                .float()
                .mean()
                .item()
            )
            ratio_mean = float(ratio.mean().item())

    total_loss = (
        policy_loss
        + float(config.value_coef) * value_loss
        - float(entropy_coef) * entropy
    )
    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float(config.max_grad_norm)
        ).detach()
    )
    optimizer.step()
    return {
        "total_loss": float(total_loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "ratio_mean": ratio_mean,
        "grad_norm": grad_norm,
    }


def ppo_update(
    policy: TorchPolicy,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    config: TrainConfig,
    *,
    entropy_coef: float = 0.0,
    rng: np.random.Generator | None = None,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Run PPO epochs/minibatches over a tick-level rollout buffer."""
    if len(buffer) == 0:
        raise ValueError("Cannot run PPO update on an empty rollout buffer.")
    target_device = torch.device(
        device if device is not None else config.device
    )
    generator = rng or np.random.default_rng(int(config.seed) + 1)
    advantages, returns = buffer.compute_gae(
        config.gamma,
        config.gae_lambda,
        normalize_advantages=config.normalize_advantages,
    )
    num_ticks = len(buffer)
    policy.train()
    metric_sums: dict[str, float] = {}
    metric_count = 0
    for _epoch in range(int(config.ppo_epochs)):
        permutation = generator.permutation(num_ticks)
        for start in range(0, num_ticks, int(config.minibatch_ticks)):
            minibatch_indices = permutation[
                start : start + int(config.minibatch_ticks)
            ].tolist()
            batch = _collate_minibatch(
                buffer,
                minibatch_indices,
                advantages,
                returns,
                target_device,
            )
            step_metrics = _ppo_minibatch_step(
                policy, optimizer, batch, config, entropy_coef
            )
            for key, value in step_metrics.items():
                metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
            metric_count += 1
    if metric_count == 0:
        return {}
    return {
        key: float(total / metric_count)
        for key, total in metric_sums.items()
    }


# ---------------------------------------------------------------------- evaluation
def evaluate_policy_torch(
    policy: TorchPolicy,
    scenarios: Sequence[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
    deterministic: bool = True,
    reward_config: RewardConfig | None = None,
    fleet_draft_sampler: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a TorchPolicy deterministically on fixed scenarios."""
    collector = RolloutCollector(
        policy,
        device=device,
        reward_config=reward_config,
        fleet_draft_sampler=fleet_draft_sampler,
    )
    results: list[dict[str, Any]] = []
    policy.eval()
    with torch.no_grad():
        for scenario in scenarios:
            rollout = collector.collect_episode(
                scenario,
                shaping_weight=0.0,
                deterministic=deterministic,
            )
            score = rollout.score
            results.append(
                {
                    "scenario_id": rollout.scenario_id,
                    "score": float(score.get("total_score", 0.0)),
                    "components": dict(score.get("components", {})),
                    "stats": dict(score.get("stats", {})),
                    "runtime_ok": True,
                    "deterministic": True,
                }
            )
    scores = [float(result["score"]) for result in results]
    if scores:
        agg = aggregate_round_scores(scores)
        aggregate = {
            "scenario_count": len(results),
            "avg_score": float(agg["avg_score"]),
            "min_score": float(agg["min_score"]),
            "final_score": float(agg["final_score"]),
            "runtime_limits_ok": True,
            "deterministic_ok": True,
        }
    else:
        aggregate = {
            "scenario_count": 0,
            "avg_score": 0.0,
            "min_score": 0.0,
            "final_score": 0.0,
            "runtime_limits_ok": True,
            "deterministic_ok": True,
        }
    return {"results": results, "aggregate": aggregate}


# ---------------------------------------------------------------------- training loop
def _plain_record(record: dict[str, Any]) -> dict[str, Any]:
    plain: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, (np.floating,)):
            plain[key] = float(value)
        elif isinstance(value, (np.integer,)):
            plain[key] = int(value)
        elif isinstance(value, (bool, int, float, str)) or value is None:
            plain[key] = value
        else:
            plain[key] = float(value)
    return plain


def format_iteration_progress(
    record: dict[str, Any], total_iterations: int
) -> str:
    """Format one live per-iteration training/eval progress line."""
    last_iteration = max(0, int(total_iterations) - 1)
    parts = [
        f"iter={int(record.get('iteration', 0))}/{last_iteration}",
        f"score={float(record.get('train_mean_score', 0.0)):.2f}",
        f"reward={float(record.get('train_mean_reward', 0.0)):.4f}",
        f"delivered={float(record.get('train_mean_delivered', 0.0)):.2f}",
        f"crashes={float(record.get('train_mean_crashes', 0.0)):.2f}",
        f"loss={float(record.get('ppo_total_loss', 0.0)):.4f}",
        f"entropy={float(record.get('ppo_entropy', 0.0)):.4f}",
    ]
    if "eval_final_score" in record:
        parts.extend(
            [
                f"eval_final={float(record['eval_final_score']):.2f}",
                f"eval_avg={float(record.get('eval_avg_score', 0.0)):.2f}",
                f"eval_min={float(record.get('eval_min_score', 0.0)):.2f}",
                f"eval_best={float(record.get('eval_best_score', 0.0)):.2f}",
                f"eval_crashes={int(record.get('eval_total_crashes', 0))}",
            ]
        )
        if record.get("eval_is_new_best"):
            parts.append("NEW_BEST")
    return " ".join(parts)


def train(
    config: TrainConfig | None = None,
    *,
    scenarios: Sequence[dict[str, Any]] | None = None,
    eval_scenarios: Sequence[dict[str, Any]] | None = None,
    policy: TorchPolicy | None = None,
    reward_config: RewardConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> TrainResult:
    """Run a masked PPO training loop with checkpointing/logging/eval split."""
    cfg = config or TrainConfig()
    torch.manual_seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    device = torch.device(cfg.device)
    if policy is None:
        net = TorchPolicy(cfg.policy_config()).to(device)
    else:
        net = policy.to(device)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=float(cfg.learning_rate)
    )
    shuffle_rng = np.random.default_rng(int(cfg.seed) + 1)
    sample_generator = torch.Generator(device=device)
    sample_generator.manual_seed(int(cfg.seed))
    draft_sampler = (
        sample_training_draft if cfg.v2_domain_randomization else None
    )
    collector = RolloutCollector(
        net,
        device=device,
        reward_config=reward_config,
        fleet_draft_sampler=draft_sampler,
    )

    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / DEFAULT_LOG_NAME

    if eval_scenarios is not None:
        eval_pool = [dict(s) for s in eval_scenarios]
    else:
        eval_pool = [
            generate_scenario(seed)
            for seed in validation_scenario_seeds(cfg.eval_scenarios)
        ]

    history: list[dict[str, Any]] = []
    last_checkpoint: Path | None = None
    best_checkpoint: Path | None = None
    best_eval_score: float | None = None
    last_eval: dict[str, Any] | None = None

    with open(log_path, "w", encoding="utf-8") as log_handle:
        for iteration in range(int(cfg.iterations)):
            progress = (
                float(iteration) / float(cfg.iterations - 1)
                if cfg.iterations > 1
                else 0.0
            )
            shaping_weight = shaping_schedule(
                progress, cfg.shaping_initial, cfg.shaping_final
            )
            entropy_coef = linear_schedule(
                progress,
                cfg.entropy_coef_initial,
                cfg.entropy_coef_final,
            )
            level = 2
            if scenarios is not None:
                iter_scenarios = [dict(s) for s in scenarios]
            else:
                level = curriculum_level(cfg, iteration)
                seeds = train_scenario_seeds(cfg, iteration)
                if cfg.v2_domain_randomization:
                    if level == 2:
                        iter_scenarios = [
                            generate_v2_scenario(seed) for seed in seeds
                        ]
                    else:
                        iter_scenarios = [
                            generate_v2_curriculum_scenario(seed, level)
                            for seed in seeds
                        ]
                elif level == 2:
                    iter_scenarios = [
                        generate_scenario(seed) for seed in seeds
                    ]
                else:
                    iter_scenarios = [
                        generate_curriculum_scenario(seed, level)
                        for seed in seeds
                    ]

            buffer = RolloutBuffer()
            rollout_stats: list[EpisodeRollout] = []
            for ep_index, scenario in enumerate(iter_scenarios):
                rollout = collector.collect_episode(
                    scenario,
                    shaping_weight=shaping_weight,
                    deterministic=False,
                    generator=sample_generator,
                    episode_id=ep_index,
                )
                rollout_stats.append(rollout)
                buffer.extend(rollout.buffer)

            ppo_metrics = ppo_update(
                net,
                optimizer,
                buffer,
                cfg,
                entropy_coef=entropy_coef,
                rng=shuffle_rng,
                device=device,
            )
            episode_count = max(1, len(rollout_stats))
            mean_reward = sum(r.total_reward for r in rollout_stats) / episode_count
            mean_core = sum(r.core_reward for r in rollout_stats) / episode_count
            mean_shaping = sum(r.shaping_reward for r in rollout_stats) / episode_count
            mean_score = sum(
                float(r.score.get("total_score", 0.0)) for r in rollout_stats
            ) / episode_count
            mean_delivered = sum(
                float(
                    r.score.get("stats", {}).get("delivered_orders", 0)
                )
                for r in rollout_stats
            ) / episode_count
            mean_crashes = sum(
                float(r.score.get("stats", {}).get("crashed_drones", 0))
                for r in rollout_stats
            ) / episode_count
            record: dict[str, Any] = {
                "iteration": int(iteration),
                "progress": float(progress),
                "curriculum_level": int(level),
                "v2_domain_randomization": bool(
                    cfg.v2_domain_randomization
                ),
                "shaping_weight": float(shaping_weight),
                "entropy_coef": float(entropy_coef),
                "train_scenarios": int(len(iter_scenarios)),
                "train_ticks": int(len(buffer)),
                "train_decisions": int(buffer.total_decisions),
                "train_mean_reward": float(mean_reward),
                "train_mean_core_reward": float(mean_core),
                "train_mean_shaping_reward": float(mean_shaping),
                "train_mean_score": float(mean_score),
                "train_mean_delivered": float(mean_delivered),
                "train_mean_crashes": float(mean_crashes),
                **{
                    f"ppo_{key}": float(value)
                    for key, value in ppo_metrics.items()
                },
            }

            is_new_best = False
            if (
                eval_pool
                and int(cfg.eval_every) > 0
                and (
                    (iteration + 1) % int(cfg.eval_every) == 0
                    or iteration == int(cfg.iterations) - 1
                )
            ):
                eval_summary = evaluate_policy_torch(
                    net,
                    eval_pool,
                    device=device,
                    deterministic=True,
                    reward_config=reward_config,
                    fleet_draft_sampler=draft_sampler,
                )
                last_eval = eval_summary
                agg = eval_summary["aggregate"]
                eval_final = float(agg["final_score"])
                if best_eval_score is None or eval_final > best_eval_score + 1e-12:
                    best_eval_score = eval_final
                    is_new_best = True
                eval_results = eval_summary.get("results", [])
                eval_mean_delivered = (
                    sum(
                        float(
                            result.get("stats", {}).get(
                                "delivered_orders", 0
                            )
                        )
                        for result in eval_results
                    )
                    / max(1, len(eval_results))
                )
                eval_total_crashes = int(
                    sum(
                        int(
                            result.get("stats", {}).get(
                                "crashed_drones", 0
                            )
                        )
                        for result in eval_results
                    )
                )
                record.update(
                    {
                        "eval_scenario_count": int(agg["scenario_count"]),
                        "eval_avg_score": float(agg["avg_score"]),
                        "eval_min_score": float(agg["min_score"]),
                        "eval_final_score": eval_final,
                        "eval_best_score": float(best_eval_score),
                        "eval_is_new_best": bool(is_new_best),
                        "eval_mean_delivered": float(eval_mean_delivered),
                        "eval_total_crashes": int(eval_total_crashes),
                    }
                )

            if is_new_best:
                best_checkpoint = save_checkpoint(
                    checkpoint_dir / cfg.best_checkpoint_name,
                    net,
                    optimizer,
                    iteration=iteration,
                    train_config=cfg,
                    extra={
                        "metrics": record,
                        "best_eval_score": float(best_eval_score or 0.0),
                        "is_best": True,
                    },
                )
                record["best_checkpoint_saved"] = True

            if (
                (iteration + 1) % int(cfg.save_every) == 0
                or iteration == int(cfg.iterations) - 1
            ):
                last_checkpoint = save_checkpoint(
                    checkpoint_dir / cfg.checkpoint_name,
                    net,
                    optimizer,
                    iteration=iteration,
                    train_config=cfg,
                    extra={"metrics": record},
                )

            history.append(record)
            plain_record = _plain_record(record)
            log_handle.write(
                json.dumps(plain_record, sort_keys=True) + "\n"
            )
            log_handle.flush()
            if progress_callback is not None:
                progress_callback(plain_record)

    exported_path: Path | None = None
    numpy_policy: Policy | None = None
    if cfg.export_weights_path:
        export_source = best_checkpoint or last_checkpoint
        if export_source is None:
            raise RuntimeError("No checkpoint was saved; cannot export weights.")
        numpy_policy = export_checkpoint_to_numpy(
            export_source,
            cfg.export_weights_path,
            extra_metadata={
                "checkpoint_source": (
                    "best" if best_checkpoint is not None else "last"
                )
            },
        )
        exported_path = Path(cfg.export_weights_path)

    return TrainResult(
        policy=net,
        history=history,
        checkpoint_path=str(last_checkpoint) if last_checkpoint else None,
        log_path=str(log_path),
        exported_weights_path=str(exported_path) if exported_path else None,
        numpy_policy=numpy_policy,
        best_checkpoint_path=(
            str(best_checkpoint) if best_checkpoint is not None else None
        ),
        last_eval=last_eval,
    )


# ---------------------------------------------------------------------- smoke scenario / CLI
def make_smoke_scenario(max_ticks: int = 12) -> dict[str, Any]:
    """Tiny valid scenario for smoke-testing the full pipeline quickly."""
    return {
        "id": "smoke_tiny",
        "name": "Smoke Tiny",
        "biome": "valley",
        "seed": 4242,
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train masked PPO policy/value network for Decode the Storm."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--train-scenarios", type=int, default=1)
    parser.add_argument("--train-seed-start", type=int, default=0)
    parser.add_argument("--eval-scenarios", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Use easy -> medium -> full generated scenario curriculum.",
    )
    parser.add_argument("--curriculum-easy-end", type=float, default=0.3)
    parser.add_argument("--curriculum-medium-end", type=float, default=0.6)
    parser.add_argument(
        "--v2-domain-randomization",
        action="store_true",
        help=(
            "Use targeted v2 scenario randomization and deterministic "
            "50/25/25 no-heavy/mixed/heavy-heavy training drafts."
        ),
    )
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef-initial", type=float, default=0.01)
    parser.add_argument("--entropy-coef-final", type=float, default=0.0)
    parser.add_argument("--shaping-initial", type=float, default=0.1)
    parser.add_argument("--shaping-final", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-ticks", type=int, default=64)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument(
        "--no-advantage-norm",
        action="store_true",
        help="Disable per-buffer advantage normalization.",
    )
    parser.add_argument("--global-hidden", type=int, default=64)
    parser.add_argument("--trunk-hidden", type=int, default=64)
    parser.add_argument("--value-hidden", type=int, default=32)
    parser.add_argument("--activation", default="tanh")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-dir", default="training/checkpoints")
    parser.add_argument("--log-dir", default="training/logs")
    parser.add_argument("--checkpoint-name", default="policy.pt")
    parser.add_argument("--best-checkpoint-name", default="best_policy.pt")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument(
        "--export-weights",
        default=None,
        help="Optional path to export final checkpoint as NumPy .npz (or .py).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use a tiny synthetic scenario for a fast end-to-end smoke run.",
    )
    parser.add_argument("--smoke-ticks", type=int, default=12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        seed=args.seed,
        iterations=args.iterations,
        train_scenarios=args.train_scenarios,
        train_seed_start=args.train_seed_start,
        eval_scenarios=args.eval_scenarios,
        eval_every=args.eval_every,
        curriculum=args.curriculum,
        curriculum_easy_end=args.curriculum_easy_end,
        curriculum_medium_end=args.curriculum_medium_end,
        v2_domain_randomization=bool(args.v2_domain_randomization),
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef_initial=args.entropy_coef_initial,
        entropy_coef_final=args.entropy_coef_final,
        shaping_initial=args.shaping_initial,
        shaping_final=args.shaping_final,
        learning_rate=args.lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_ticks=args.minibatch_ticks,
        max_grad_norm=args.max_grad_norm,
        normalize_advantages=not args.no_advantage_norm,
        global_hidden=args.global_hidden,
        trunk_hidden=args.trunk_hidden,
        value_hidden=args.value_hidden,
        activation=args.activation,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        checkpoint_name=args.checkpoint_name,
        best_checkpoint_name=args.best_checkpoint_name,
        export_weights_path=args.export_weights,
        save_every=args.save_every,
    )
    train_scenarios_override = None
    eval_scenarios_override = None
    if args.smoke:
        tiny = make_smoke_scenario(max_ticks=args.smoke_ticks)
        train_scenarios_override = [tiny]
        if config.eval_scenarios > 0:
            eval_scenarios_override = [tiny]
    def _on_iteration(record: dict[str, Any]) -> None:
        print(
            format_iteration_progress(record, int(config.iterations)),
            flush=True,
        )

    print(
        f"training start: iterations={int(config.iterations)} "
        f"train_scenarios={int(config.train_scenarios)} "
        f"eval_scenarios={int(config.eval_scenarios)} "
        f"eval_every={int(config.eval_every)} "
        f"ppo_epochs={int(config.ppo_epochs)}",
        flush=True,
    )
    result = train(
        config,
        scenarios=train_scenarios_override,
        eval_scenarios=eval_scenarios_override,
        progress_callback=_on_iteration,
    )
    print(f"checkpoint: {result.checkpoint_path}")
    if result.best_checkpoint_path:
        print(f"best checkpoint: {result.best_checkpoint_path}")
    print(f"metrics log: {result.log_path}")
    if result.exported_weights_path:
        print(f"exported weights: {result.exported_weights_path}")
    if result.last_eval is not None:
        agg = result.last_eval["aggregate"]
        print(
            "eval final={final_score:.2f} avg={avg_score:.2f} "
            "min={min_score:.2f} scenarios={scenario_count}".format(**agg)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "DEFAULT_LOG_NAME",
    "TrainConfig",
    "TrainResult",
    "TorchPolicy",
    "DecisionSample",
    "TickSample",
    "EpisodeRollout",
    "RolloutBuffer",
    "RolloutCollector",
    "train_scenario_seeds",
    "validation_scenario_seeds",
    "curriculum_level",
    "linear_schedule",
    "collect_episode",
    "save_checkpoint",
    "load_checkpoint",
    "load_torch_policy_from_checkpoint",
    "export_checkpoint_to_numpy",
    "ppo_update",
    "evaluate_policy_torch",
    "train",
    "make_smoke_scenario",
    "build_arg_parser",
    "main",
]
