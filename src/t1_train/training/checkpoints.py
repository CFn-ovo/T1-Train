"""Portable NumPy/pickle checkpointing for Brax Asymmetric PPO training and Colab resume."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Mapping

from brax.training.acme import running_statistics
import jax
import jax.numpy as jp
import numpy as np


def _to_host_numpy(tree: Any) -> Any:
    """Recursively convert JAX arrays into plain host NumPy arrays for portable pickling."""
    return jax.tree_util.tree_map(
        lambda x: np.asarray(x) if hasattr(x, "shape") else x,
        tree,
    )


def _to_jax_arrays(tree: Any) -> Any:
    """Recursively convert host NumPy arrays back into JAX arrays."""
    return jax.tree_util.tree_map(
        lambda x: jp.asarray(x) if isinstance(x, np.ndarray) else x,
        tree,
    )


def _serialize_normalizer(norm_state: Any) -> dict[str, Any]:
    return {
        "count": _to_host_numpy(norm_state.count),
        "mean": _to_host_numpy(norm_state.mean),
        "summed_variance": _to_host_numpy(norm_state.summed_variance),
        "std": _to_host_numpy(norm_state.std),
    }


def _deserialize_normalizer(data: Mapping[str, Any]) -> running_statistics.RunningStatisticsState:
    return running_statistics.RunningStatisticsState(
        count=_to_jax_arrays(data["count"]),
        mean=_to_jax_arrays(data["mean"]),
        summed_variance=_to_jax_arrays(data["summed_variance"]),
        std=_to_jax_arrays(data["std"]),
    )


def save_checkpoint(
    path: str | Path,
    *,
    params: tuple[Any, ...],
    step: int,
    config: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Save `(normalizer_params, policy_params, value_params)` checkpoint to disk."""
    norm_params = params[0]
    policy_params = params[1]
    value_params = params[2] if len(params) > 2 else None

    payload = {
        "format_version": 1,
        "step": int(step),
        "config": dict(config),
        "metrics": {k: float(v) for k, v in (metrics or {}).items() if np.isfinite(float(v))},
        "normalizer_params": _serialize_normalizer(norm_params),
        "policy_params": _to_host_numpy(policy_params),
        "value_params": _to_host_numpy(value_params) if value_params is not None else None,
    }

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(out_path)
    return out_path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load saved checkpoint and reconstruct Brax `params` tuple for resume or export."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)

    norm_state = _deserialize_normalizer(payload["normalizer_params"])
    policy_params = _to_jax_arrays(payload["policy_params"])
    value_params = (
        _to_jax_arrays(payload["value_params"]) if payload.get("value_params") is not None else None
    )

    if value_params is not None:
        brax_params = (norm_state, policy_params, value_params)
    else:
        brax_params = (norm_state, policy_params)

    return {
        "step": int(payload.get("step", 0)),
        "config": payload["config"],
        "metrics": payload.get("metrics", {}),
        "normalizer_params": norm_state,
        "policy_params": payload["policy_params"],
        "value_params": payload.get("value_params"),
        "brax_params": brax_params,
    }


def find_latest_checkpoint(run_dir: str | Path) -> Path | None:
    """Locate `latest_checkpoint.pkl` inside a training output directory if present."""
    ckpt = Path(run_dir) / "checkpoints" / "latest_checkpoint.pkl"
    return ckpt if ckpt.exists() else None
