"""Brax Asymmetric PPO trainer for Booster T1 Walk and Get-Up MJX environments."""

from __future__ import annotations

import csv
import functools
import json
import time
from pathlib import Path
from typing import Any, Mapping

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jp
import numpy as np
from tensorboardX import SummaryWriter
import yaml

from t1_train.envs.base import make_domain_randomization_fn
from t1_train.envs.getup_env import T1GetUpEnv
from t1_train.envs.walk_env import T1WalkEnv
from t1_train.export_onnx import export_policy_to_onnx, verify_onnx_contract
from t1_train.robot_spec import NUM_JOINTS, active_indices_for_mode
from t1_train.training.checkpoints import find_latest_checkpoint, load_checkpoint, save_checkpoint
from t1_train.training.presets import load_yaml_config, resolve_config


ACTIVATIONS = {
    "elu": jax.nn.elu,
    "relu": jax.nn.relu,
    "tanh": jax.nn.tanh,
    "silu": jax.nn.silu,
    "swish": jax.nn.silu,
}


def _ensure_jax_brax_compat() -> None:
    """Provide `jax.device_put_replicated` via NamedSharding on JAX>=0.12 for Brax<=0.14."""
    if hasattr(jax, "device_put_replicated"):
        return

    def _device_put_replicated(x: Any, devices: Any) -> Any:
        devs = list(devices)
        mesh = jax.sharding.Mesh(np.array(devs), ("_rep",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("_rep"))

        def _rep(leaf: Any) -> jax.Array:
            arr = jp.asarray(leaf)
            stacked = jp.broadcast_to(arr, (len(devs),) + arr.shape)
            return jax.device_put(stacked, sharding)

        return jax.tree_util.tree_map(_rep, x)

    jax.device_put_replicated = _device_put_replicated  # type: ignore[attr-defined]


def build_env(config: Mapping[str, Any], *, disable_dr: bool = False):
    """Instantiate T1WalkEnv or T1GetUpEnv from config dictionary."""
    cfg = dict(config)
    if disable_dr:
        env_cfg = dict(cfg.get("env", {}))
        dr_cfg = dict(env_cfg.get("domain_randomization", {}))
        dr_cfg["enabled"] = False
        env_cfg["domain_randomization"] = dr_cfg
        cfg["env"] = env_cfg

    task = str(cfg.get("task", "")).lower()
    if task == "walk":
        return T1WalkEnv(cfg)
    if task == "getup":
        return T1GetUpEnv(cfg)
    raise ValueError(f"Unsupported task '{task}'. Expected 'walk' or 'getup'.")


def train_task(
    config_path: str | Path,
    *,
    output_dir: str | Path,
    preset: str = "auto",
    smoke_test: bool = False,
    resume_path: str | Path | None = None,
    auto_resume: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train Walk or Get-Up policy with Brax Asymmetric PPO and export ONNX + logs."""
    _ensure_jax_brax_compat()
    raw_cfg = load_yaml_config(config_path)
    cfg, chosen_preset, hw_desc = resolve_config(
        raw_cfg, preset=preset, smoke_test=smoke_test, overrides=overrides
    )

    task = str(cfg["task"]).lower()
    env_cfg = cfg["env"]
    ppo_cfg = cfg["ppo"]
    active_dof_mode = str(env_cfg["active_dof_mode"])
    activation_name = str(ppo_cfg.get("activation", "elu")).lower()
    if activation_name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{activation_name}'")

    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    tb_dir = out_dir / "tb"
    apollo_net_dir = out_dir / "apollo_ready" / "assets" / "networks" / task
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)
    apollo_net_dir.mkdir(parents=True, exist_ok=True)

    # Persist resolved configuration for full reproducibility
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    # Optional resume from explicit path or latest checkpoint inside output_dir
    restore_params = None
    resumed_from = None
    if resume_path is not None:
        loaded = load_checkpoint(resume_path)
        restore_params = loaded["brax_params"]
        resumed_from = str(resume_path)
    elif auto_resume:
        latest = find_latest_checkpoint(out_dir)
        if latest is not None:
            loaded = load_checkpoint(latest)
            restore_params = loaded["brax_params"]
            resumed_from = str(latest)

    train_env = build_env(cfg, disable_dr=False)
    eval_env = build_env(cfg, disable_dr=True)
    rand_fn = make_domain_randomization_fn(train_env)

    # Ensure batch_size * num_minibatches is valid for chosen num_envs / unroll_length
    num_envs = int(ppo_cfg["num_envs"])
    batch_size = int(ppo_cfg["batch_size"])
    num_minibatches = int(ppo_cfg["num_minibatches"])
    unroll_length = int(ppo_cfg["unroll_length"])
    num_timesteps = int(ppo_cfg["num_timesteps"])
    num_evals = int(ppo_cfg["num_evals"])
    episode_length = int(env_cfg["episode_length"])
    num_eval_envs = min(64, max(4, num_envs))

    print(
        f"[T1-Train] task={task} | preset={chosen_preset} | hardware={hw_desc} | "
        f"dof={active_dof_mode} ({train_env.action_size} active / {NUM_JOINTS} exported) | "
        f"envs={num_envs} | steps={num_timesteps:,}"
    )
    if resumed_from:
        print(f"[T1-Train] Resuming parameters from: {resumed_from}")

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(int(x) for x in ppo_cfg["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(int(x) for x in ppo_cfg["value_hidden_layer_sizes"]),
        activation=ACTIVATIONS[activation_name],
        policy_obs_key="state",
        value_obs_key="privileged_state",
        distribution_type="normal",
        noise_std_type="scalar",
        init_noise_std=0.8,
        state_dependent_std=False,
    )

    writer = SummaryWriter(logdir=str(tb_dir))
    csv_path = out_dir / "train_metrics.csv"
    metrics_history: list[dict[str, float]] = []
    best_state = {"reward": -float("inf"), "step": 0}
    start_time = time.time()

    def progress_fn(num_steps: int, metrics: Mapping[str, Any]) -> None:
        elapsed = time.time() - start_time
        row: dict[str, float] = {
            "step": float(num_steps),
            "wall_time_s": float(elapsed),
        }
        for key, val in sorted(metrics.items()):
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fval):
                row[key] = fval
                writer.add_scalar(key, fval, int(num_steps))

        metrics_history.append(row)
        writer.flush()

        # Rewrite CSV with union of all keys seen so columns remain consistent
        all_keys: list[str] = []
        for r in metrics_history:
            for k in r.keys():
                if k not in all_keys:
                    all_keys.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            for r in metrics_history:
                w.writerow(r)

        ep_rew = row.get("eval/episode_reward", float("nan"))
        print(
            f"[step {int(num_steps):>10,d} | {elapsed:6.1f}s] "
            f"eval/episode_reward={ep_rew:.3f}"
        )

    def policy_params_fn(current_step: int, make_policy, params) -> None:
        last_metrics = metrics_history[-1] if metrics_history else {}
        ep_rew = float(last_metrics.get("eval/episode_reward", -float("inf")))

        save_checkpoint(
            ckpt_dir / "latest_checkpoint.pkl",
            params=params,
            step=int(current_step),
            config=cfg,
            metrics=last_metrics,
        )
        if ep_rew >= best_state["reward"] or best_state["step"] == 0:
            best_state["reward"] = ep_rew
            best_state["step"] = int(current_step)
            save_checkpoint(
                ckpt_dir / "best_checkpoint.pkl",
                params=params,
                step=int(current_step),
                config=cfg,
                metrics=last_metrics,
            )

    make_inference_fn, final_params, final_metrics = ppo.train(
        environment=train_env,
        eval_env=eval_env,
        num_timesteps=num_timesteps,
        num_evals=num_evals,
        num_envs=num_envs,
        num_eval_envs=num_eval_envs,
        episode_length=episode_length,
        action_repeat=1,
        unroll_length=unroll_length,
        batch_size=batch_size,
        num_minibatches=num_minibatches,
        num_updates_per_batch=int(ppo_cfg["num_updates_per_batch"]),
        learning_rate=float(ppo_cfg["learning_rate"]),
        entropy_cost=float(ppo_cfg["entropy_cost"]),
        discounting=float(ppo_cfg["discounting"]),
        gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
        clipping_epsilon=float(ppo_cfg.get("clipping_epsilon", 0.2)),
        reward_scaling=float(ppo_cfg.get("reward_scaling", 1.0)),
        max_grad_norm=float(ppo_cfg.get("max_grad_norm", 1.0)),
        normalize_observations=bool(ppo_cfg.get("normalize_observations", True)),
        normalize_observations_std_eps=1e-4,
        deterministic_eval=True,
        network_factory=network_factory,
        randomization_fn=rand_fn,
        seed=int(cfg.get("seed", 42)),
        progress_fn=progress_fn,
        policy_params_fn=policy_params_fn,
        restore_params=restore_params,
    )

    writer.close()

    # Save final checkpoint
    final_ckpt_path = save_checkpoint(
        ckpt_dir / "final_checkpoint.pkl",
        params=final_params,
        step=num_timesteps,
        config=cfg,
        metrics=metrics_history[-1] if metrics_history else {},
    )
    save_checkpoint(
        ckpt_dir / "latest_checkpoint.pkl",
        params=final_params,
        step=num_timesteps,
        config=cfg,
        metrics=metrics_history[-1] if metrics_history else {},
    )

    # Export static ONNX policy & verify exact numerical parity against JAX policy
    export_params = final_params
    best_ckpt = ckpt_dir / "best_checkpoint.pkl"
    if best_ckpt.exists() and best_state["reward"] > float(
        (metrics_history[-1] if metrics_history else {}).get("eval/episode_reward", -float("inf"))
    ):
        export_params = load_checkpoint(best_ckpt)["brax_params"]

    onnx_path = out_dir / "policy.onnx"
    meta = export_policy_to_onnx(
        task=task,
        normalizer_params=export_params[0],
        policy_params=export_params[1],
        output_path=onnx_path,
        active_dof_mode=active_dof_mode,
        activation=activation_name,
        normalize_observations=bool(ppo_cfg.get("normalize_observations", True)),
        action_clip=float(env_cfg.get("action_clip", 5.0)),
        extra_metadata={
            "preset": chosen_preset,
            "hardware": hw_desc,
            "num_timesteps": num_timesteps,
            "best_eval_reward": best_state["reward"],
            "best_eval_step": best_state["step"],
        },
    )

    # Parity verification against exact Brax JAX deterministic policy
    det_policy = make_inference_fn((export_params[0], export_params[1]), deterministic=True)
    active_idx = np.asarray(active_indices_for_mode(active_dof_mode), dtype=np.int64)
    clip_val = float(env_cfg.get("action_clip", 5.0))
    priv_dim = train_env.observation_size["privileged_state"]

    def jax_ref_fn(obs_batch_np: np.ndarray) -> np.ndarray:
        obs_dict = {
            "state": jp.asarray(obs_batch_np),
            "privileged_state": jp.zeros((obs_batch_np.shape[0], priv_dim), dtype=jp.float32),
        }
        act_active, _ = det_policy(obs_dict, jax.random.PRNGKey(0))
        act_clipped = np.clip(np.asarray(act_active, dtype=np.float32), -clip_val, clip_val)
        out_23 = np.zeros((obs_batch_np.shape[0], NUM_JOINTS), dtype=np.float32)
        out_23[:, active_idx] = act_clipped
        return out_23

    parity = verify_onnx_contract(onnx_path, task=task, reference_fn=jax_ref_fn, atol=1e-4)
    meta["ort_verification"] = parity
    onnx_path.with_suffix(".metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    # Also copy into drop-in ApolloCodebase directory layout:
    # <output_dir>/apollo_ready/assets/networks/<task>/policy.onnx
    apollo_onnx_path = apollo_net_dir / "policy.onnx"
    apollo_onnx_path.write_bytes(onnx_path.read_bytes())

    summary = {
        "task": task,
        "preset": chosen_preset,
        "hardware": hw_desc,
        "num_timesteps": num_timesteps,
        "wall_time_s": time.time() - start_time,
        "final_checkpoint": str(final_ckpt_path),
        "onnx_path": str(onnx_path),
        "apollo_dropin_onnx_path": str(apollo_onnx_path),
        "metrics_csv": str(csv_path),
        "tensorboard_dir": str(tb_dir),
        "ort_verification": parity,
        "best_eval_reward": best_state["reward"],
        "best_eval_step": best_state["step"],
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[T1-Train] Done! ONNX exported to {onnx_path} "
        f"(JAX vs ORT max_abs_diff={parity['max_abs_diff_vs_reference']:.2e})"
    )
    return summary
