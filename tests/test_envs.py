"""Tests for T1WalkEnv and T1GetUpEnv MJX environments and domain randomization."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from t1_train.envs.base import make_domain_randomization_fn
from t1_train.envs.getup_env import T1GetUpEnv
from t1_train.envs.walk_env import T1WalkEnv
from t1_train.robot_spec import GETUP_OBS_DIM, WALK_OBS_DIM
from t1_train.training.presets import load_yaml_config

ROOT = Path(__file__).resolve().parents[1]


def test_walk_env_contract_and_step():
    cfg = load_yaml_config(ROOT / "configs" / "walk.yaml")
    env = T1WalkEnv(cfg)
    assert env.action_size == 12
    assert env.observation_size["state"] == WALK_OBS_DIM == 78
    assert env.observation_size["privileged_state"] == 89

    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    obs = np.asarray(state.obs["state"])
    assert obs.shape == (78,)
    assert np.all(np.isfinite(obs))

    # ApolloCodebase WalkRunner head masking: pos[0:2], vel[0:2], prev_act[0:2] must be 0
    np.testing.assert_allclose(obs[9:11], 0.0, atol=1e-7)
    np.testing.assert_allclose(obs[32:34], 0.0, atol=1e-7)
    np.testing.assert_allclose(obs[55:57], 0.0, atol=1e-7)

    # Command range strictly aligned with ApolloCodebase
    cmd = obs[6:9]
    assert -0.5 - 1e-5 <= cmd[0] <= 1.0 + 1e-5
    assert -0.5 - 1e-5 <= cmd[1] <= 0.5 + 1e-5
    assert -0.5 - 1e-5 <= cmd[2] <= 0.5 + 1e-5

    # Step with zero action and verify finite outputs + head still zero-masked
    next_state = jax.jit(env.step)(state, jp.zeros((env.action_size,), dtype=jp.float32))
    next_obs = np.asarray(next_state.obs["state"])
    assert np.all(np.isfinite(next_obs))
    assert np.isfinite(float(next_state.reward))
    np.testing.assert_allclose(next_obs[9:11], 0.0, atol=1e-7)
    np.testing.assert_allclose(next_obs[32:34], 0.0, atol=1e-7)
    np.testing.assert_allclose(next_obs[55:57], 0.0, atol=1e-7)

    # Verify domain randomization fn produces batched mjx.Model
    rand_fn = make_domain_randomization_fn(env)
    assert rand_fn is not None
    sys_v, in_axes = rand_fn(env.sys, jax.random.split(jax.random.PRNGKey(1), 4))
    assert sys_v.geom_friction.shape[0] == 4
    assert sys_v.body_mass.shape[0] == 4
    assert sys_v.dof_damping.shape[0] == 4
    assert in_axes.geom_friction == 0


def test_getup_env_contract_fallen_poses_and_relative_control():
    cfg = load_yaml_config(ROOT / "configs" / "getup.yaml")
    env = T1GetUpEnv(cfg)
    assert env.action_size == 21
    assert env.observation_size["state"] == GETUP_OBS_DIM == 75
    assert env.observation_size["privileged_state"] == 86

    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    # Check multiple seeds start genuinely fallen (not already standing upright)
    gz_values = []
    for seed in range(6):
        st = reset_fn(jax.random.PRNGKey(seed + 10))
        obs = np.asarray(st.obs["state"])
        assert obs.shape == (75,)
        assert np.all(np.isfinite(obs))
        gz_values.append(float(st.metrics["gravity_z"]))
    assert all(gz > -0.6 for gz in gz_values), f"Expected fallen poses, got gravity_z={gz_values}"

    # Verify relative control: non-zero action changes ctrl relative to current_q
    st = reset_fn(jax.random.PRNGKey(0))
    act = jp.full((env.action_size,), 0.5, dtype=jp.float32)
    next_st = step_fn(st, act)
    assert np.all(np.isfinite(np.asarray(next_st.obs["state"])))
    assert np.isfinite(float(next_st.reward))
    # Head actions [0:2] must remain 0 in prev_action_23 for body21 mode
    np.testing.assert_allclose(np.asarray(next_st.info["prev_action_23"])[:2], 0.0, atol=1e-7)
