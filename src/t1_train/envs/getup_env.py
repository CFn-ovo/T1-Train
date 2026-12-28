"""Booster T1 Get-Up Recovery MJX environment aligned with ApolloCodebase + RCSSServerMJ.

Actor observation (`obs["state"]`, shape (75,)):
    [0:3]   gyro_body_rad_s
    [3:6]   projected_gravity_body
    [6:29]  q_rad - DEFAULT_POS_RAD   (all 23 joints)
    [29:52] dq_rad_s                  (all 23 joints)
    [52:75] previous_action           (all 23 joints)

Critic observation (`obs["privileged_state"]`, shape (86,)):
    concat([clean_actor_obs(75), privileged_tail(11)])

Action decoding (CRITICAL — matches ApolloCodebase GetupRunner::decode_action):
    action_23 = scatter(clip(action, -5.0, 5.0), active_indices)
    target_q  = current_q + action_23 * 0.6     (RELATIVE joint position control!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

from brax.envs import base as brax_base
import jax
import jax.numpy as jp
from mujoco import mjx

from t1_train.envs.base import (
    T1MjxBaseEnv,
    projected_gravity_body,
    quat_from_euler_xyz,
    quat_rotate_inv,
)
from t1_train.robot_spec import (
    GETUP_ACTION_SCALE,
    GETUP_OBS_DIM,
    NUM_JOINTS,
    UPRIGHT_GRAVITY_Z_THRESHOLD,
)

PRIVILEGED_EXTRA_DIM = 11


class T1GetUpEnv(T1MjxBaseEnv):
    """Supine / prone / side-lying fall-recovery MJX environment for Booster T1."""

    def __init__(self, config: Mapping[str, Any], xml_path: str | Path | None = None):
        super().__init__(config, xml_path=xml_path)
        self._action_scale = float(self.env_cfg.get("action_scale", GETUP_ACTION_SCALE))
        self._relative_control = bool(self.env_cfg.get("relative_control", True))
        self._upright_gz = float(
            self.env_cfg.get("upright_gravity_z_threshold", UPRIGHT_GRAVITY_Z_THRESHOLD)
        )
        self._target_height = float(self.env_cfg.get("target_torso_height", 0.64))

        pose_probs = self.env_cfg.get("init_pose_probs", {})
        p_sup = float(pose_probs.get("supine", 0.40))
        p_pro = float(pose_probs.get("prone", 0.40))
        p_side = float(pose_probs.get("side", 0.20))
        total = max(p_sup + p_pro + p_side, 1e-6)
        self._p_supine = p_sup / total
        self._p_prone = p_pro / total
        self._init_joint_noise = float(self.env_cfg.get("init_pose_joint_noise_rad", 0.25))
        self._action_delay_prob = float(self.dr_cfg.get("action_delay_prob", 0.5)) if self._dr_enabled else 0.0

    @property
    def observation_size(self) -> Dict[str, int]:
        return {
            "state": GETUP_OBS_DIM,
            "privileged_state": GETUP_OBS_DIM + PRIVILEGED_EXTRA_DIM,
        }

    def _sample_fallen_qpos(self, rng: jax.Array) -> jax.Array:
        """Sample diverse supine, prone, or left/right side-lying initial poses on the turf."""
        k_mode, k_side, k_yaw, k_jit, k_q = jax.random.split(rng, 5)
        u = jax.random.uniform(k_mode, ())
        yaw = jax.random.uniform(k_yaw, (), minval=-jp.pi, maxval=jp.pi)
        jitter = jax.random.uniform(k_jit, (2,), minval=-0.15, maxval=0.15)
        side_sign = jp.where(jax.random.uniform(k_side, ()) < 0.5, 1.0, -1.0)

        # Supine: lying on back (pitch = -pi/2)
        q_supine = quat_from_euler_xyz(jitter[0], -0.5 * jp.pi + jitter[1], yaw)
        z_supine = jp.array(0.22, dtype=jp.float32)

        # Prone: lying face down (pitch = +pi/2)
        q_prone = quat_from_euler_xyz(jitter[0], 0.5 * jp.pi + jitter[1], yaw)
        z_prone = jp.array(0.24, dtype=jp.float32)

        # Side-lying: roll = ±pi/2
        q_side = quat_from_euler_xyz(side_sign * 0.5 * jp.pi + jitter[0], jitter[1], yaw)
        z_side = jp.array(0.24, dtype=jp.float32)

        is_supine = u < self._p_supine
        is_prone = (u >= self._p_supine) & (u < self._p_supine + self._p_prone)

        root_quat = jp.where(is_supine, q_supine, jp.where(is_prone, q_prone, q_side))
        root_z = jp.where(is_supine, z_supine, jp.where(is_prone, z_prone, z_side))
        root_pos = jp.array([0.0, 0.0, root_z], dtype=jp.float32)

        joint_noise = jax.random.uniform(
            k_q, (NUM_JOINTS,), minval=-self._init_joint_noise, maxval=self._init_joint_noise
        )
        joint_q = jp.clip(self._default_qpos + joint_noise, self._joint_lower, self._joint_upper)
        # Keep head near neutral
        joint_q = joint_q.at[:2].set(0.0)
        return jp.concatenate([root_pos, root_quat, joint_q])

    def _build_obs(
        self,
        data: mjx.Data,
        prev_action_23: jax.Array,
        contacts: jax.Array,
        rng: jax.Array,
    ) -> Dict[str, jax.Array]:
        quat = data.qpos[3:7]
        gyro_clean = data.qvel[3:6]
        grav_clean = projected_gravity_body(quat)
        q_rel_clean = data.qpos[7 : 7 + NUM_JOINTS] - self._default_qpos
        dq_clean = data.qvel[6 : 6 + NUM_JOINTS]

        gyro_n, grav_n, q_rel_n, dq_n = self._add_sensor_noise(
            rng, gyro_clean, grav_clean, q_rel_clean, dq_clean
        )

        actor_obs = jp.concatenate([gyro_n, grav_n, q_rel_n, dq_n, prev_action_23])
        clean_obs = jp.concatenate([gyro_clean, grav_clean, q_rel_clean, dq_clean, prev_action_23])
        zero_push = jp.zeros((2,), dtype=jp.float32)
        priv_obs = jp.concatenate([clean_obs, self._privileged_tail(data, contacts, zero_push)])
        return {"state": actor_obs, "privileged_state": priv_obs}

    def reset(self, rng: jax.Array) -> brax_base.State:
        rng, k_pose, k_obs, k_delay = jax.random.split(rng, 4)

        qpos = self._sample_fallen_qpos(k_pose)
        qvel = jp.zeros((self.mj_model.nv,), dtype=jp.float32)
        init_ctrl = qpos[7 : 7 + NUM_JOINTS]

        data = mjx.make_data(self.sys)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=init_ctrl)
        data = mjx.forward(self.sys, data)
        # Settle briefly (2 control cycles = 40 ms) so contact constraints initialize cleanly
        data = self._step_physics(data, init_ctrl)
        data = data.replace(qvel=jp.zeros_like(data.qvel))
        data = mjx.forward(self.sys, data)

        prev_action_23 = jp.zeros((NUM_JOINTS,), dtype=jp.float32)
        _, contacts = self._foot_clearances_and_contacts(data)
        use_delay = jax.random.uniform(k_delay, ()) < self._action_delay_prob
        obs = self._build_obs(data, prev_action_23, contacts, k_obs)

        metrics = {
            "upright": jp.array(0.0, dtype=jp.float32),
            "torso_height": data.qpos[2],
            "gravity_z": projected_gravity_body(data.qpos[3:7])[2],
            "stand_success": jp.array(0.0, dtype=jp.float32),
        }
        info = {
            "rng": rng,
            "step": jp.array(0, dtype=jp.int32),
            "prev_action_23": prev_action_23,
            "use_action_delay": use_delay,
        }
        return brax_base.State(
            pipeline_state=data,
            obs=obs,
            reward=jp.array(0.0, dtype=jp.float32),
            done=jp.array(0.0, dtype=jp.float32),
            metrics=metrics,
            info=info,
        )

    def step(self, state: brax_base.State, action: jax.Array) -> brax_base.State:
        rng, k_obs = jax.random.split(state.info["rng"], 2)
        step_idx = state.info["step"] + 1
        prev_action_23 = state.info["prev_action_23"]
        action_23 = self._expand_action(action)

        applied_act_23 = jp.where(state.info["use_action_delay"], prev_action_23, action_23)
        current_q = state.pipeline_state.qpos[7 : 7 + NUM_JOINTS]
        if self._relative_control:
            # Exact match to ApolloCodebase GetupRunner::decode_action:
            # target_rad = current_pos_rad + action * 0.6
            q_target = current_q + applied_act_23 * self._action_scale
        else:
            q_target = self._default_qpos + applied_act_23 * self._action_scale
        q_target = jp.clip(q_target, self._joint_lower, self._joint_upper)

        data = self._step_physics(state.pipeline_state, q_target)

        quat = data.qpos[3:7]
        grav_body = projected_gravity_body(quat)
        lin_vel_body = quat_rotate_inv(quat, data.qvel[0:3])
        ang_vel_body = data.qvel[3:6]
        q = data.qpos[7 : 7 + NUM_JOINTS]
        dq = data.qvel[6 : 6 + NUM_JOINTS]
        _, contacts = self._foot_clearances_and_contacts(data)

        # Shaped dense recovery rewards guiding fallen -> crouching -> standing upright
        # uprightness in [0, 1]: 1 when gravity_body.z == -1.0
        upright_progress = jp.clip((-grav_body[2] + 1.0) * 0.5, 0.0, 1.0)
        height_progress = jp.clip((data.qpos[2] - 0.18) / (self._target_height - 0.18), 0.0, 1.0)
        is_upright = grav_body[2] < self._upright_gz
        is_standing = is_upright & (data.qpos[2] > 0.56)
        up_gate = (is_upright & (data.qpos[2] > 0.48)).astype(jp.float32)

        pose_err = jp.mean(jp.square(q[2:] - self._default_qpos[2:]))
        rew_pose_up = jp.exp(-pose_err / 0.25) * up_gate
        rew_feet = 0.5 * jp.sum(contacts.astype(jp.float32)) * upright_progress
        rew_lin_xy_up = jp.sum(jp.square(lin_vel_body[:2])) * up_gate
        rew_ang_vel = jp.sum(jp.square(ang_vel_body))
        rew_action_rate = jp.sum(jp.square(action_23 - prev_action_23))
        rew_torques = jp.sum(jp.square(data.qfrc_actuator[6:]))
        rew_limits = self._joint_limit_penalty(q)
        rew_dof_vel = jp.sum(jp.square(dq))

        has_nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        done = has_nan.astype(jp.float32)

        w = self.rew_cfg
        reward = (
            float(w.get("upright", 3.0)) * jp.square(upright_progress)
            + float(w.get("torso_height", 4.0)) * height_progress
            + float(w.get("stand_bonus", 2.5)) * is_standing.astype(jp.float32)
            + float(w.get("default_pose_when_up", 1.5)) * rew_pose_up
            + float(w.get("feet_on_ground", 0.8)) * rew_feet
            + float(w.get("lin_vel_xy_when_up", -0.6)) * rew_lin_xy_up
            + float(w.get("ang_vel_penalty", -0.05)) * rew_ang_vel
            + float(w.get("action_rate", -0.02)) * rew_action_rate
            + float(w.get("torques", -0.0001)) * rew_torques
            + float(w.get("dof_pos_limits", -1.0)) * rew_limits
            + float(w.get("dof_vel_penalty", -0.002)) * rew_dof_vel
        )
        reward = jp.where(has_nan, jp.array(-10.0, dtype=jp.float32), reward)

        obs = self._build_obs(data, action_23, contacts, k_obs)

        metrics = {
            **state.metrics,
            "upright": is_upright.astype(jp.float32),
            "torso_height": data.qpos[2],
            "gravity_z": grav_body[2],
            "stand_success": is_standing.astype(jp.float32),
        }
        info = {
            **state.info,
            "rng": rng,
            "step": step_idx,
            "prev_action_23": action_23,
        }
        return state.replace(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )
