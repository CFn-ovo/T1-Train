"""Pure-ONNX static-graph exporter for Brax PPO Booster T1 policies.

Produces fully static-shape ONNX models strictly compatible with
XiangruiJiang/ApolloCodebase (`OnnxSession` requires static positive dimensions):
- Walk:   input [1, 78] float32 -> output [1, 23] float32
- Get-Up: input [1, 75] float32 -> output [1, 23] float32

Inactive joints (e.g. head/upper body in Walk legs12 mode, head in Get-Up body21 mode)
are zero-padded inside the ONNX graph so the exported network drops directly into
`ApolloCodebase/assets/networks/{walk,getup}/policy.onnx` with zero C++ edits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from t1_train.robot_spec import (
    ACTUATOR_NAMES,
    DEFAULT_POS_RAD,
    GETUP_ACTION_CLIP,
    GETUP_ACTION_DIM,
    GETUP_ACTION_SCALE,
    GETUP_OBS_DIM,
    JOINT_KD,
    JOINT_KP,
    NUM_JOINTS,
    READABLE_JOINT_NAMES,
    WALK_ACTION_CLIP,
    WALK_ACTION_DIM,
    WALK_ACTION_SCALE,
    WALK_OBS_DIM,
    active_indices_for_mode,
)


def _extract_mlp_layers(policy_params: Mapping[str, Any]) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Extract ordered hidden layers and final linear head from Brax Flax policy params."""
    root = policy_params["params"] if "params" in policy_params else policy_params
    mlp_dict = root["MLP_0"]
    hidden_keys = sorted(
        (k for k in mlp_dict.keys() if k.startswith("hidden_")),
        key=lambda k: int(k.split("_")[-1]),
    )
    hidden_layers: list[tuple[np.ndarray, np.ndarray]] = []
    for key in hidden_keys:
        layer = mlp_dict[key]
        hidden_layers.append(
            (
                np.asarray(layer["kernel"], dtype=np.float32),
                np.asarray(layer["bias"], dtype=np.float32),
            )
        )

    head = root["Dense_0"]
    head_layer = (
        np.asarray(head["kernel"], dtype=np.float32),
        np.asarray(head["bias"], dtype=np.float32),
    )
    return hidden_layers, head_layer


def _extract_obs_stats(
    normalizer_params: Any,
    obs_dim: int,
    policy_obs_key: str = "state",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract mean/std arrays for `policy_obs_key` from Brax RunningStatisticsState."""
    if normalizer_params is None:
        return None
    mean_tree = getattr(normalizer_params, "mean", None)
    std_tree = getattr(normalizer_params, "std", None)
    if mean_tree is None and isinstance(normalizer_params, Mapping):
        mean_tree = normalizer_params.get("mean")
        std_tree = normalizer_params.get("std")
    if mean_tree is None or std_tree is None:
        return None

    mean = mean_tree[policy_obs_key] if isinstance(mean_tree, Mapping) else mean_tree
    std = std_tree[policy_obs_key] if isinstance(std_tree, Mapping) else std_tree
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(obs_dim)
    std_arr = np.asarray(std, dtype=np.float32).reshape(obs_dim)
    # Guard constant-zero observation channels (e.g. masked head joints in Walk)
    std_arr = np.where(np.abs(std_arr) < 1e-6, 1.0, std_arr).astype(np.float32)
    return mean_arr, std_arr


def _add_activation(
    nodes: list[onnx.NodeProto],
    activation: str,
    inp: str,
    out: str,
    layer_idx: int,
) -> None:
    act = activation.lower()
    if act == "elu":
        nodes.append(helper.make_node("Elu", [inp], [out], alpha=1.0, name=f"elu_{layer_idx}"))
    elif act == "relu":
        nodes.append(helper.make_node("Relu", [inp], [out], name=f"relu_{layer_idx}"))
    elif act == "tanh":
        nodes.append(helper.make_node("Tanh", [inp], [out], name=f"tanh_{layer_idx}"))
    elif act in ("silu", "swish"):
        sig_out = f"sig_{layer_idx}"
        nodes.append(helper.make_node("Sigmoid", [inp], [sig_out], name=f"sigmoid_{layer_idx}"))
        nodes.append(helper.make_node("Mul", [inp, sig_out], [out], name=f"silu_{layer_idx}"))
    else:
        raise ValueError(f"Unsupported activation '{activation}' for ONNX export")


def expected_onnx_contract(task: str) -> tuple[list[int], list[int], float, float, str]:
    """Return (input_shape, output_shape, action_scale, action_clip, control_mode) for task."""
    t = task.lower()
    if t == "walk":
        return [1, WALK_OBS_DIM], [1, WALK_ACTION_DIM], WALK_ACTION_SCALE, WALK_ACTION_CLIP, "absolute_offset"
    if t == "getup":
        return [1, GETUP_OBS_DIM], [1, GETUP_ACTION_DIM], GETUP_ACTION_SCALE, GETUP_ACTION_CLIP, "relative_delta"
    raise ValueError(f"Unknown task '{task}'. Expected 'walk' or 'getup'.")


def export_policy_to_onnx(
    *,
    task: str,
    normalizer_params: Any,
    policy_params: Mapping[str, Any],
    output_path: str | Path,
    active_dof_mode: str,
    activation: str = "elu",
    normalize_observations: bool = True,
    action_clip: float | None = None,
    policy_obs_key: str = "state",
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build, validate, and save a static-shape ONNX model matching ApolloCodebase."""
    in_shape, out_shape, default_scale, default_clip, control_mode = expected_onnx_contract(task)
    obs_dim = in_shape[1]
    clip_val = float(default_clip if action_clip is None else action_clip)
    active_indices = active_indices_for_mode(active_dof_mode)

    hidden_layers, (head_w, head_b) = _extract_mlp_layers(policy_params)
    active_dim = head_w.shape[1]
    if active_dim != len(active_indices):
        raise ValueError(
            f"Policy head output dim ({active_dim}) does not match active_dof_mode "
            f"'{active_dof_mode}' ({len(active_indices)} joints)."
        )
    if hidden_layers[0][0].shape[0] != obs_dim:
        raise ValueError(
            f"Policy input dim ({hidden_layers[0][0].shape[0]}) does not match "
            f"expected ApolloCodebase {task} obs dim ({obs_dim})."
        )

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    curr = "obs"

    # 1. Input observation normalization: (obs - mean) / std
    if normalize_observations:
        stats = _extract_obs_stats(normalizer_params, obs_dim, policy_obs_key=policy_obs_key)
        if stats is not None:
            mean_arr, std_arr = stats
            initializers.append(numpy_helper.from_array(mean_arr.reshape(1, obs_dim), name="obs_mean"))
            initializers.append(numpy_helper.from_array(std_arr.reshape(1, obs_dim), name="obs_std"))
            nodes.append(helper.make_node("Sub", [curr, "obs_mean"], ["obs_centered"], name="norm_sub"))
            nodes.append(helper.make_node("Div", ["obs_centered", "obs_std"], ["obs_norm"], name="norm_div"))
            curr = "obs_norm"

    # 2. Hidden MLP layers
    for idx, (w, b) in enumerate(hidden_layers):
        w_name = f"hidden_{idx}_w"
        b_name = f"hidden_{idx}_b"
        mm_out = f"hidden_{idx}_mm"
        add_out = f"hidden_{idx}_add"
        act_out = f"hidden_{idx}_act"
        initializers.append(numpy_helper.from_array(w, name=w_name))
        initializers.append(numpy_helper.from_array(b.reshape(1, -1), name=b_name))
        nodes.append(helper.make_node("MatMul", [curr, w_name], [mm_out], name=f"matmul_{idx}"))
        nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out], name=f"add_{idx}"))
        _add_activation(nodes, activation, add_out, act_out, idx)
        curr = act_out

    # 3. Final linear projection -> [1, active_dim]
    initializers.append(numpy_helper.from_array(head_w, name="head_w"))
    initializers.append(numpy_helper.from_array(head_b.reshape(1, -1), name="head_b"))
    nodes.append(helper.make_node("MatMul", [curr, "head_w"], ["head_mm"], name="head_matmul"))
    nodes.append(helper.make_node("Add", ["head_mm", "head_b"], ["raw_active_action"], name="head_add"))

    # 4. Clip active actions to [-clip_val, +clip_val] (matching ApolloCodebase [-5, 5])
    initializers.append(numpy_helper.from_array(np.array(-clip_val, dtype=np.float32), name="clip_min"))
    initializers.append(numpy_helper.from_array(np.array(clip_val, dtype=np.float32), name="clip_max"))
    nodes.append(
        helper.make_node(
            "Clip",
            ["raw_active_action", "clip_min", "clip_max"],
            ["clipped_active_action"],
            name="action_clip",
        )
    )

    # 5. Scatter / zero-pad active DoFs into static [1, 23] ApolloCodebase joint vector
    scatter_mat = np.zeros((active_dim, NUM_JOINTS), dtype=np.float32)
    for col_src, joint_idx in enumerate(active_indices):
        scatter_mat[col_src, joint_idx] = 1.0
    initializers.append(numpy_helper.from_array(scatter_mat, name="dof_scatter_mat"))
    nodes.append(
        helper.make_node(
            "MatMul",
            ["clipped_active_action", "dof_scatter_mat"],
            ["action"],
            name="dof_scatter_pad",
        )
    )

    graph = helper.make_graph(
        nodes=nodes,
        name=f"booster_t1_{task.lower()}_policy",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, in_shape)],
        outputs=[helper.make_tensor_value_info("action", TensorProto.FLOAT, out_shape)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="CFn-ovo/T1-Train",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

    # Immediate ONNXRuntime static-contract self-check
    verification = verify_onnx_contract(out_path, task=task)

    metadata: dict[str, Any] = {
        "task": task.lower(),
        "onnx_path": str(out_path),
        "input_shape": in_shape,
        "output_shape": out_shape,
        "active_dof_mode": active_dof_mode,
        "active_indices": list(active_indices),
        "activation": activation,
        "normalize_observations": normalize_observations,
        "action_scale": default_scale,
        "action_clip": clip_val,
        "control_mode": control_mode,
        "control_hz": 50.0,
        "readable_joint_names": list(READABLE_JOINT_NAMES),
        "actuator_names": list(ACTUATOR_NAMES),
        "default_pos_rad": [float(v) for v in DEFAULT_POS_RAD],
        "joint_kp": [float(v) for v in JOINT_KP],
        "joint_kd": [float(v) for v in JOINT_KD],
        "ort_verification": verification,
    }
    if extra_metadata:
        metadata.update(dict(extra_metadata))

    meta_path = out_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def verify_onnx_contract(
    onnx_path: str | Path,
    *,
    task: str,
    reference_fn=None,
    num_random_samples: int = 8,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify static shapes against ApolloCodebase contract and optional JAX parity."""
    expected_in, expected_out, _, clip_val, _ = expected_onnx_contract(task)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]

    actual_in = list(inp.shape)
    actual_out = list(out.shape)
    if actual_in != expected_in:
        raise ValueError(f"ONNX input shape mismatch: actual={actual_in}, expected={expected_in}")
    if actual_out != expected_out:
        raise ValueError(f"ONNX output shape mismatch: actual={actual_out}, expected={expected_out}")

    rng = np.random.default_rng(12345)
    max_diff = 0.0
    for _ in range(num_random_samples):
        sample = rng.normal(0.0, 0.5, size=tuple(expected_in)).astype(np.float32)
        y_ort = sess.run([out.name], {inp.name: sample})[0]
        if not np.all(np.isfinite(y_ort)):
            raise ValueError("ONNX inference produced non-finite values")
        if np.max(np.abs(y_ort)) > clip_val + 1e-5:
            raise ValueError(f"ONNX output exceeded clip range [-{clip_val}, {clip_val}]")
        if reference_fn is not None:
            y_ref = np.asarray(reference_fn(sample), dtype=np.float32)
            diff = float(np.max(np.abs(y_ort - y_ref)))
            max_diff = max(max_diff, diff)

    if reference_fn is not None and max_diff > atol:
        raise AssertionError(
            f"ONNX vs JAX parity mismatch: max_abs_diff={max_diff:.6e} > atol={atol:.6e}"
        )

    return {
        "input_name": inp.name,
        "output_name": out.name,
        "input_shape": actual_in,
        "output_shape": actual_out,
        "max_abs_diff_vs_reference": max_diff if reference_fn is not None else None,
        "apollo_compatible": True,
    }


def export_checkpoint_file(
    checkpoint_path: str | Path,
    output_onnx_path: str | Path,
) -> dict[str, Any]:
    """Load a saved `.pkl` training checkpoint and export it to static ONNX."""
    from t1_train.training.checkpoints import load_checkpoint

    ckpt = load_checkpoint(checkpoint_path)
    cfg = ckpt["config"]
    task = cfg["task"]
    env_cfg = cfg["env"]
    ppo_cfg = cfg["ppo"]
    return export_policy_to_onnx(
        task=task,
        normalizer_params=ckpt["normalizer_params"],
        policy_params=ckpt["policy_params"],
        output_path=output_onnx_path,
        active_dof_mode=str(env_cfg.get("active_dof_mode", "legs12" if task == "walk" else "body21")),
        activation=str(ppo_cfg.get("activation", "elu")),
        normalize_observations=bool(ppo_cfg.get("normalize_observations", True)),
        action_clip=float(env_cfg.get("action_clip", 5.0)),
        extra_metadata={"source_checkpoint": str(checkpoint_path), "train_step": int(ckpt.get("step", 0))},
    )
