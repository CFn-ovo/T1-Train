"""Automatic GPU/CPU detection and YAML preset resolution for Colab and local runs."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import jax
import yaml


def detect_hardware_preset() -> tuple[str, str]:
    """Inspect active JAX backend/device and pick the matching preset name.

    Returns
    -------
    tuple[str, str]
        `(preset_name, device_description)` where `preset_name` is one of
        `"a100"`, `"l4"`, `"t4"`, `"cpu"`.
    """
    devices = jax.devices()
    if not devices:
        return "cpu", "unknown-cpu"

    dev = devices[0]
    platform = str(getattr(dev, "platform", "cpu")).lower()
    kind = str(getattr(dev, "device_kind", platform))
    kind_upper = kind.upper()

    if platform == "cpu":
        return "cpu", f"CPU ({kind})"

    if any(tag in kind_upper for tag in ("A100", "H100", "H200", "B200", "A6000", "4090", "5090", "TPU")):
        return "a100", f"{platform.upper()} ({kind})"
    if any(tag in kind_upper for tag in ("L4", "A10", "V100", "3090", "4080", "3080")):
        return "l4", f"{platform.upper()} ({kind})"
    return "t4", f"{platform.upper()} ({kind})"


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML training configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def resolve_config(
    config: Mapping[str, Any],
    *,
    preset: str = "auto",
    smoke_test: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Merge base config with hardware preset and optional CLI overrides."""
    resolved = copy.deepcopy(dict(config))
    presets = resolved.get("presets", {})

    if smoke_test:
        chosen_preset = "smoke_test"
        _, hw_desc = detect_hardware_preset()
    elif preset == "auto":
        chosen_preset, hw_desc = detect_hardware_preset()
    else:
        chosen_preset = preset.lower()
        _, hw_desc = detect_hardware_preset()

    if chosen_preset not in presets:
        raise ValueError(
            f"Unknown preset '{chosen_preset}'. Available presets: {sorted(presets.keys())}"
        )

    preset_vals = presets[chosen_preset]
    ppo_cfg = resolved.setdefault("ppo", {})
    env_cfg = resolved.setdefault("env", {})

    for key, value in preset_vals.items():
        if key == "episode_length":
            env_cfg["episode_length"] = int(value)
        else:
            ppo_cfg[key] = value

    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if key in ("active_dof_mode", "episode_length"):
                env_cfg[key] = value
            elif key == "seed":
                resolved["seed"] = int(value)
            elif key == "disable_dr" and bool(value):
                env_cfg.setdefault("domain_randomization", {})["enabled"] = False
            else:
                ppo_cfg[key] = value

    resolved["resolved_preset"] = chosen_preset
    resolved["hardware_description"] = hw_desc
    return resolved, chosen_preset, hw_desc
