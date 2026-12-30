"""NumPy inference-only policy/value network for masked candidate selection.

Architecture (`POLICY_ARCH = "global_encoder_candidate_trunk_v1"`):
1. Global encoder: `h_g = act(global_features @ global_w + global_b)`
   with shape `(GLOBAL_DIM,) -> (global_hidden,)`.
2. Shared candidate trunk: for each candidate row, concatenate
   `[h_g, drone_features, candidate_features]`, then two hidden layers:
   `h_1 = act(x @ trunk_w1 + trunk_b1)`, `h_2 = act(h_1 @ trunk_w2 + trunk_b2)`.
3. Actor head: `logits = h_2 @ actor_w + actor_b` -> one scalar per candidate.
4. Critic/value head over global embedding:
   `v = act(h_g @ value_w1 + value_b1) @ value_w2 + value_b2` -> scalar.

Weights are stored as `(in_features, out_features)` matrices so forward passes
use `x @ W + b`; this mirrors PyTorch `nn.Linear` with `.weight.T`.
Masking is applied only at the logit distribution/selection layer so the same
raw logits are available to PPO training.

Runtime dependencies: Python stdlib + NumPy + local runtime modules only.
Never imports torch; weights load from `rl/weights/policy.npz` or generated
Python module with compatibility metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .features import (
    CANDIDATE_DIM,
    DRONE_DIM,
    FEATURE_SCHEMA,
    FEATURE_VERSION,
    GLOBAL_DIM,
    DecisionFeatures,
    coerce_mask,
)
from .weights import (
    POLICY_ARCH,
    POLICY_FORMAT_VERSION,
    export_python_module,
    load_python_module,
    load_weight_dict,
    save_weight_dict,
)

SUPPORTED_ACTIVATIONS = ("tanh", "relu")
WEIGHT_KEYS = (
    "global_w",
    "global_b",
    "trunk_w1",
    "trunk_b1",
    "trunk_w2",
    "trunk_b2",
    "actor_w",
    "actor_b",
    "value_w1",
    "value_b1",
    "value_w2",
    "value_b2",
)


@dataclass(frozen=True)
class PolicyConfig:
    """Hidden sizes and activation for the policy/value network."""

    global_hidden: int = 64
    trunk_hidden: int = 64
    value_hidden: int = 32
    activation: str = "tanh"

    def __post_init__(self) -> None:
        for name in ("global_hidden", "trunk_hidden", "value_hidden"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"PolicyConfig.{name} must be a positive int.")
        if self.activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {self.activation!r}; "
                f"expected one of {SUPPORTED_ACTIVATIONS}."
            )


def _activate(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(x)
    if activation == "relu":
        return np.maximum(x, np.float32(0.0))
    raise ValueError(f"Unsupported activation {activation!r}.")


def _expected_shapes(config: PolicyConfig) -> dict[str, tuple[int, ...]]:
    e = config.global_hidden
    t = config.trunk_hidden
    v = config.value_hidden
    trunk_in = e + DRONE_DIM + CANDIDATE_DIM
    return {
        "global_w": (GLOBAL_DIM, e),
        "global_b": (e,),
        "trunk_w1": (trunk_in, t),
        "trunk_b1": (t,),
        "trunk_w2": (t, t),
        "trunk_b2": (t,),
        "actor_w": (t, 1),
        "actor_b": (1,),
        "value_w1": (e, v),
        "value_b1": (v,),
        "value_w2": (v, 1),
        "value_b2": (1,),
    }


def build_policy_metadata(
    config: PolicyConfig, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build versioned compatibility metadata for exported policy weights."""
    meta: dict[str, Any] = {
        "format_version": POLICY_FORMAT_VERSION,
        "arch": POLICY_ARCH,
        "feature_version": FEATURE_VERSION,
        "feature_schema": FEATURE_SCHEMA,
        "global_dim": GLOBAL_DIM,
        "drone_dim": DRONE_DIM,
        "candidate_dim": CANDIDATE_DIM,
        "global_hidden": int(config.global_hidden),
        "trunk_hidden": int(config.trunk_hidden),
        "value_hidden": int(config.value_hidden),
        "activation": config.activation,
    }
    if extra:
        for key, value in extra.items():
            if key not in meta:
                meta[key] = value
    return meta


def _build_metadata(config: PolicyConfig) -> dict[str, Any]:
    return build_policy_metadata(config)


def _config_from_metadata(metadata: dict[str, Any]) -> PolicyConfig:
    if not isinstance(metadata, dict):
        raise ValueError("Policy metadata must be a dict.")
    if metadata.get("format_version") != POLICY_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible format_version {metadata.get('format_version')!r}; "
            f"expected {POLICY_FORMAT_VERSION}."
        )
    if metadata.get("arch") != POLICY_ARCH:
        raise ValueError(
            f"Incompatible architecture {metadata.get('arch')!r}; "
            f"expected {POLICY_ARCH!r}."
        )
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            f"Incompatible feature_version {metadata.get('feature_version')!r}; "
            f"expected {FEATURE_VERSION}."
        )
    if (
        "feature_schema" in metadata
        and metadata.get("feature_schema") != FEATURE_SCHEMA
    ):
        raise ValueError(
            f"Incompatible feature_schema {metadata.get('feature_schema')!r}; "
            f"expected {FEATURE_SCHEMA!r}."
        )
    expected_dims = {
        "global_dim": GLOBAL_DIM,
        "drone_dim": DRONE_DIM,
        "candidate_dim": CANDIDATE_DIM,
    }
    for key, expected in expected_dims.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Feature dimension mismatch for {key}: "
                f"weight metadata has {metadata.get(key)!r}, expected {expected}."
            )
    for key in ("global_hidden", "trunk_hidden", "value_hidden", "activation"):
        if key not in metadata:
            raise ValueError(f"Policy metadata missing {key!r}.")
    try:
        return PolicyConfig(
            global_hidden=int(metadata["global_hidden"]),
            trunk_hidden=int(metadata["trunk_hidden"]),
            value_hidden=int(metadata["value_hidden"]),
            activation=str(metadata["activation"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid policy architecture metadata: {exc}") from exc


def masked_softmax(
    logits: np.ndarray | list[float],
    mask: np.ndarray | list[bool] | None,
) -> np.ndarray:
    """Stable softmax over masked candidate logits (masked entries are 0.0)."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    mask_arr = coerce_mask(mask, arr.shape[0])
    probs = np.zeros(arr.shape[0], dtype=np.float32)
    if arr.shape[0] == 0 or not bool(mask_arr.any()):
        return probs
    valid = arr[mask_arr].astype(np.float64)
    shifted = valid - float(np.max(valid))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if total <= 0.0 or not math.isfinite(total):
        # Degenerate logits: fall back to uniform over valid entries.
        probs[mask_arr] = np.float32(1.0 / len(valid))
        return probs
    probs[mask_arr] = (exps / total).astype(np.float32)
    return probs


def masked_argmax(
    logits: np.ndarray | list[float],
    mask: np.ndarray | list[bool] | None,
) -> int | None:
    """Return the highest-logit valid index; ties break to lowest index."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    mask_arr = coerce_mask(mask, arr.shape[0])
    best_index: int | None = None
    best_value = -float("inf")
    for idx in range(arr.shape[0]):
        if not bool(mask_arr[idx]):
            continue
        value = float(arr[idx])
        if best_index is None or value > best_value:
            best_index = idx
            best_value = value
    return best_index


class Policy:
    """Inference-only policy/value network over masked candidate actions."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        config: PolicyConfig | None = None,
    ) -> None:
        self.config = config or PolicyConfig()
        expected = _expected_shapes(self.config)
        if not isinstance(weights, dict):
            raise ValueError("weights must be a dict of numpy arrays.")
        missing = sorted(set(expected) - set(weights))
        extra = sorted(set(weights) - set(expected))
        if missing or extra:
            raise ValueError(
                f"Weight keys mismatch: missing={missing}, extra={extra}."
            )
        validated: dict[str, np.ndarray] = {}
        for key in WEIGHT_KEYS:
            value = weights[key]
            if not isinstance(value, np.ndarray):
                raise ValueError(f"Weight {key!r} must be a numpy.ndarray.")
            arr = np.array(value, dtype=np.float32, copy=True, order="C")
            if arr.shape != expected[key]:
                raise ValueError(
                    f"Weight {key!r} has shape {arr.shape}, "
                    f"expected {expected[key]}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Weight {key!r} contains non-finite values.")
            validated[key] = arr
        self.weights = validated

    # ------------------------------------------------------------------ construction
    @classmethod
    def random_init(
        cls, config: PolicyConfig | None = None, seed: int = 0
    ) -> "Policy":
        """Create a deterministically seeded policy (Xavier-uniform weights)."""
        cfg = config or PolicyConfig()
        rng = np.random.default_rng(int(seed))
        shapes = _expected_shapes(cfg)
        weights: dict[str, np.ndarray] = {}
        for key in WEIGHT_KEYS:
            shape = shapes[key]
            if len(shape) == 2:
                fan_in, fan_out = shape
                limit = math.sqrt(6.0 / float(fan_in + fan_out))
                arr = rng.uniform(-limit, limit, size=shape)
                weights[key] = np.asarray(arr, dtype=np.float32)
            else:
                weights[key] = np.zeros(shape, dtype=np.float32)
        return cls(weights, cfg)

    def metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return compatibility metadata (optional extra keys appended)."""
        return build_policy_metadata(self.config, extra)

    def to_weight_dict(self) -> dict[str, np.ndarray]:
        """Return a copy of all weight arrays."""
        return {key: self.weights[key].copy() for key in WEIGHT_KEYS}

    def save(
        self,
        path: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save weights + metadata to `.npz`."""
        return save_weight_dict(
            path, self.to_weight_dict(), self.metadata(extra_metadata)
        )

    def export_python(
        self,
        path: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Export weights + metadata as a standalone Python module."""
        return export_python_module(
            path, self.to_weight_dict(), self.metadata(extra_metadata)
        )

    @classmethod
    def from_weight_dict(
        cls,
        weights: dict[str, np.ndarray],
        metadata: dict[str, Any] | None = None,
    ) -> "Policy":
        """Construct from weight arrays and optional compatibility metadata."""
        if metadata is None:
            config = PolicyConfig()
        else:
            config = _config_from_metadata(metadata)
        return cls(weights, config)

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        """Load from `.npz` (default) or generated `.py` weights module."""
        source = Path(path)
        if source.suffix == ".py":
            weights, metadata = load_python_module(source)
        else:
            weights, metadata = load_weight_dict(source)
        return cls.from_weight_dict(weights, metadata)

    # ------------------------------------------------------------------ inference
    def encode_global(self, global_features: np.ndarray | list[float]) -> np.ndarray:
        """Encode global features into the shared global embedding."""
        g = np.asarray(global_features, dtype=np.float32)
        if g.ndim == 2 and g.shape[0] == 1:
            g = g.reshape(-1)
        if g.ndim != 1 or g.shape[0] != GLOBAL_DIM:
            raise ValueError(
                f"global_features must have shape ({GLOBAL_DIM},); got {g.shape}."
            )
        hidden = g @ self.weights["global_w"] + self.weights["global_b"]
        return _activate(hidden, self.config.activation).astype(
            np.float32, copy=False
        )

    def candidate_logits_from_embedding(
        self,
        global_embedding: np.ndarray,
        drone_features: np.ndarray | list[float],
        candidate_features: np.ndarray | list[float],
    ) -> np.ndarray:
        """Score N candidates from a precomputed global embedding."""
        g = np.asarray(global_embedding, dtype=np.float32).reshape(-1)
        if g.shape[0] != self.config.global_hidden:
            raise ValueError(
                f"global_embedding must have shape "
                f"({self.config.global_hidden},); got {g.shape}."
            )
        d = np.asarray(drone_features, dtype=np.float32)
        if d.ndim == 2 and d.shape[0] == 1:
            d = d.reshape(-1)
        if d.ndim != 1 or d.shape[0] != DRONE_DIM:
            raise ValueError(
                f"drone_features must have shape ({DRONE_DIM},); got {d.shape}."
            )
        c = np.asarray(candidate_features, dtype=np.float32)
        if c.ndim == 1:
            c = c.reshape(1, -1)
        if c.ndim != 2 or c.shape[1] != CANDIDATE_DIM:
            raise ValueError(
                f"candidate_features must have shape (N, {CANDIDATE_DIM}); "
                f"got {c.shape}."
            )
        count = c.shape[0]
        if count == 0:
            return np.zeros((0,), dtype=np.float32)
        global_rows = np.broadcast_to(g, (count, g.shape[0]))
        drone_rows = np.broadcast_to(d, (count, d.shape[0]))
        trunk_input = np.concatenate([global_rows, drone_rows, c], axis=1)
        hidden = _activate(
            trunk_input @ self.weights["trunk_w1"] + self.weights["trunk_b1"],
            self.config.activation,
        )
        hidden = _activate(
            hidden @ self.weights["trunk_w2"] + self.weights["trunk_b2"],
            self.config.activation,
        )
        logits = hidden @ self.weights["actor_w"] + self.weights["actor_b"]
        return logits.reshape(-1).astype(np.float32, copy=False)

    def candidate_logits(
        self,
        global_features: np.ndarray | list[float],
        drone_features: np.ndarray | list[float],
        candidate_features: np.ndarray | list[float],
    ) -> np.ndarray:
        """Score N candidates from global, drone, and candidate features."""
        embedding = self.encode_global(global_features)
        return self.candidate_logits_from_embedding(
            embedding, drone_features, candidate_features
        )

    def value_from_embedding(self, global_embedding: np.ndarray) -> float:
        """Estimate scalar state value from a global embedding."""
        g = np.asarray(global_embedding, dtype=np.float32).reshape(-1)
        if g.shape[0] != self.config.global_hidden:
            raise ValueError(
                f"global_embedding must have shape "
                f"({self.config.global_hidden},); got {g.shape}."
            )
        hidden = _activate(
            g @ self.weights["value_w1"] + self.weights["value_b1"],
            self.config.activation,
        )
        out = hidden @ self.weights["value_w2"] + self.weights["value_b2"]
        return float(out.reshape(-1)[0])

    def value(self, global_features: np.ndarray | list[float]) -> float:
        """Estimate scalar state value from global state features."""
        return self.value_from_embedding(self.encode_global(global_features))

    def forward(
        self,
        global_features: np.ndarray | list[float],
        drone_features: np.ndarray | list[float],
        candidate_features: np.ndarray | list[float],
    ) -> dict[str, Any]:
        """Return global embedding, candidate logits, and scalar value."""
        embedding = self.encode_global(global_features)
        logits = self.candidate_logits_from_embedding(
            embedding, drone_features, candidate_features
        )
        value = self.value_from_embedding(embedding)
        return {
            "global_embedding": embedding,
            "logits": logits,
            "value": value,
        }

    def forward_decision(self, decision: DecisionFeatures) -> dict[str, Any]:
        """Forward pass on a `DecisionFeatures` bundle."""
        return self.forward(
            decision.global_features,
            decision.drone_features,
            decision.candidate_features,
        )

    def select_candidate(
        self,
        global_features: np.ndarray | list[float],
        drone_features: np.ndarray | list[float],
        candidate_features: np.ndarray | list[float],
        mask: np.ndarray | list[bool] | None = None,
        *,
        deterministic: bool = True,
        rng: np.random.Generator | int | None = None,
    ) -> int | None:
        """Pick a candidate index; masked entries are never selected.

        Deterministic mode uses `masked_argmax` (lowest-index tie-break).
        Stochastic mode samples from `masked_softmax` and requires an explicit
        `rng` or integer seed for reproducibility.
        """
        logits = self.candidate_logits(
            global_features, drone_features, candidate_features
        )
        if deterministic:
            return masked_argmax(logits, mask)
        probs = masked_softmax(logits, mask)
        if probs.shape[0] == 0 or float(np.sum(probs)) <= 0.0:
            return None
        if rng is None:
            raise ValueError("rng or integer seed is required for sampling.")
        generator = (
            np.random.default_rng(int(rng))
            if isinstance(rng, (int, np.integer))
            else rng
        )
        return int(generator.choice(probs.shape[0], p=probs.astype(np.float64)))

    def select_from_decision(
        self,
        decision: DecisionFeatures,
        *,
        deterministic: bool = True,
        rng: np.random.Generator | int | None = None,
    ) -> int | None:
        """Pick a candidate index from a `DecisionFeatures` bundle."""
        return self.select_candidate(
            decision.global_features,
            decision.drone_features,
            decision.candidate_features,
            decision.mask,
            deterministic=deterministic,
            rng=rng,
        )


__all__ = [
    "SUPPORTED_ACTIVATIONS",
    "WEIGHT_KEYS",
    "PolicyConfig",
    "Policy",
    "build_policy_metadata",
    "masked_softmax",
    "masked_argmax",
    "POLICY_ARCH",
    "POLICY_FORMAT_VERSION",
]
