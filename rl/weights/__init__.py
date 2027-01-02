"""Runtime policy weight format: `.npz` save/load and optional `.py` export.

Canonical runtime artifact: `rl/weights/policy.npz` (numeric arrays + JSON
metadata; loaded with `allow_pickle=False`, no pickle). An optional standalone
Python module exporter is provided for sandbox/portability use.

Metadata always includes compatibility fields:
- `format_version`: POLICY_FORMAT_VERSION
- `arch`: POLICY_ARCH
- `feature_version`: feature layout version (validated by `rl.policy`)
- `feature_schema`: named feature schema, e.g. `"v2"` (validated when present)
- `global_dim`, `drone_dim`, `candidate_dim`: feature dimensions
- hidden sizes and activation (policy-specific, validated by `rl.policy`)
"""

from __future__ import annotations

import importlib.util
import json
import pprint
from pathlib import Path
from typing import Any

import numpy as np

POLICY_FORMAT_VERSION = 1
POLICY_ARCH = "global_encoder_candidate_trunk_v1"
METADATA_KEY = "metadata_json"
_REQUIRED_METADATA_KEYS = (
    "format_version",
    "arch",
    "feature_version",
    "global_dim",
    "drone_dim",
    "candidate_dim",
)


def _as_float32_array(value: Any, key: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"Weight {key!r} must be a numpy.ndarray.")
    if value.dtype == object or value.dtype.kind not in "fiu":
        raise ValueError(
            f"Weight {key!r} must have numeric non-object dtype; got {value.dtype}."
        )
    arr = np.array(value, dtype=np.float32, copy=True, order="C")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Weight {key!r} contains non-finite values.")
    return arr


def normalize_weight_dict(weights: Any) -> dict[str, np.ndarray]:
    """Validate and canonicalize a weight dict to contiguous float32 arrays."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must be a non-empty dict of numpy arrays.")
    normalized: dict[str, np.ndarray] = {}
    for key in sorted(weights.keys()):
        if not isinstance(key, str) or not key:
            raise ValueError(f"Weight keys must be non-empty strings; got {key!r}.")
        if key == METADATA_KEY:
            raise ValueError(f"Weight key {METADATA_KEY!r} is reserved.")
        normalized[key] = _as_float32_array(weights[key], key)
    return normalized


def validate_metadata(metadata: Any) -> dict[str, Any]:
    """Validate basic compatibility metadata (format version, arch, dims)."""
    if not isinstance(metadata, dict):
        raise ValueError("Policy metadata must be a dict.")
    missing = [key for key in _REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ValueError(
            "Policy metadata missing required keys: " + ", ".join(missing)
        )
    try:
        format_version = int(metadata["format_version"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid policy metadata format_version.") from exc
    if format_version != POLICY_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible weight format_version {format_version}; "
            f"expected {POLICY_FORMAT_VERSION}."
        )
    if metadata["arch"] != POLICY_ARCH:
        raise ValueError(
            f"Incompatible policy architecture {metadata['arch']!r}; "
            f"expected {POLICY_ARCH!r}."
        )
    try:
        json.dumps(metadata, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Policy metadata must be JSON-serializable.") from exc
    return metadata


def save_weight_dict(
    path: str | Path,
    weights: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    """Save weights + metadata to a `.npz` file (no pickle)."""
    meta = validate_metadata(metadata)
    normalized = normalize_weight_dict(weights)
    meta_json = json.dumps(
        meta, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = dict(normalized)
    payload[METADATA_KEY] = np.array(meta_json, dtype=np.str_)
    with open(target, "wb") as handle:
        np.savez(handle, **payload)
    return target


def load_weight_dict(
    path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load weights + metadata from a `.npz` file with `allow_pickle=False`."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Policy weights file not found: {source}")
    try:
        with np.load(str(source), allow_pickle=False) as data:
            keys = list(data.files)
            if METADATA_KEY not in keys:
                raise ValueError(
                    f"Policy weights file {source} has no {METADATA_KEY!r} metadata."
                )
            raw_meta = data[METADATA_KEY]
            try:
                meta_text = str(raw_meta.item())
            except ValueError as exc:
                raise ValueError(
                    "Policy metadata must be a scalar JSON string."
                ) from exc
            try:
                metadata = json.loads(meta_text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Policy metadata is not valid JSON."
                ) from exc
            validate_metadata(metadata)
            weights: dict[str, np.ndarray] = {}
            for key in sorted(keys):
                if key == METADATA_KEY:
                    continue
                weights[key] = _as_float32_array(data[key], key)
    except ValueError:
        raise
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError)):
            raise
        raise ValueError(
            f"Failed to load policy weights from {source}: {exc}"
        ) from exc
    if not weights:
        raise ValueError(f"Policy weights file {source} contains no arrays.")
    return weights, metadata


def export_python_module(
    path: str | Path,
    weights: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    """Generate a standalone Python module with embedded weights (optional)."""
    meta = validate_metadata(metadata)
    normalized = normalize_weight_dict(weights)
    meta_literal = pprint.pformat(meta, width=100, sort_dicts=True)
    lines: list[str] = [
        '"""Auto-generated NumPy policy weights (no pickle). Do not edit."""',
        "",
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        "POLICY_METADATA = " + meta_literal,
        "",
        "WEIGHTS = {",
    ]
    for key in sorted(normalized.keys()):
        arr = normalized[key]
        flat = arr.reshape(-1)
        values = ", ".join(repr(float(value)) for value in flat)
        shape_repr = repr(tuple(int(dim) for dim in arr.shape))
        lines.append(
            f'    "{key}": np.array([{values}], dtype=np.float32)'
            f".reshape({shape_repr}),"
        )
    lines.extend(["}", ""])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def load_python_module(
    path: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load weights + metadata from a generated Python module."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Policy weights module not found: {source}")
    module_name = f"_rl_policy_weights_{abs(hash(str(source.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, str(source))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy weights module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "POLICY_METADATA") or not hasattr(module, "WEIGHTS"):
        raise ValueError(
            "Generated weights module must define POLICY_METADATA and WEIGHTS."
        )
    metadata = validate_metadata(module.POLICY_METADATA)
    weights = normalize_weight_dict(module.WEIGHTS)
    return weights, metadata


__all__ = [
    "POLICY_FORMAT_VERSION",
    "POLICY_ARCH",
    "METADATA_KEY",
    "normalize_weight_dict",
    "validate_metadata",
    "save_weight_dict",
    "load_weight_dict",
    "export_python_module",
    "load_python_module",
]
