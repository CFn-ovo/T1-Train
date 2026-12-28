"""Booster T1 Omnidirectional Walk MJX environment aligned with ApolloCodebase + RCSSServerMJ.

Actor observation (`obs["state"]`, shape (78,)):
    [0:3]   gyro_body_rad_s
    [3:6]   projected_gravity_body
    [6:9]   velocity_command [vx, vy, wz]  (vx in [-0.5, 1.0], vy in [-0.5, 0.5], wz in [-0.5, 0.5])
    [9:32]  q_rad - DEFAULT_POS_RAD        (head indices [0:2] zeroed, matching WalkRunner)
    [32:55] dq_rad_s                       (head indices [0:2] zeroed, matching WalkRunner)
    [55:78] previous_action                (head indices [0:2] zeroed, matching WalkRunner)

Critic observation (`obs["privileged_state"]`, shape (89,)):
    concat([clean_actor_obs(78), privileged_tail(11)])

Action decoding (matching ApolloCodebase WalkRunner::decode_action):
    action_23 = scatter(clip(action, -5.0, 5.0), active_indices)
    target_q  = DEFAULT_POS_RAD + action_23 * 0.25
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

from brax.envs import base as brax_base
import jax
import jax.numpy as jp
from mujoco import mjx

from t1_train.envs.base import T1MjxBaseEnv, projected_gravity_body, quat_rotate_inv
from t1_train.robot_spec import (
    NUM_JOINTS,
    WALK_ACTION_SCALE,
    WALK_OBS_DIM,
)

PRIVILEGED_EXTRA_DIM = 11


class T1WalkEnv(T1MjxBaseEnv):
    """Omnidirectional walking + push recovery MJX environment for Booster T1."""

    def __init__(self, config: Mapping[str, Any], xml_path: str | Path | None = None):
        super().__init__(config, xml_path=xml_path)
        self._action_scale = float(self.env_cfg.get("action_scale", WALK_ACTION_SCALE))

        cmd_cfg = self.env_cfg.get("command", {})
        self._vx_range = tuple(float(x) for x in cmd_cfg.get("vx_range", [-0.5, 1.0]))
        self._vy_range = tuple(float(x) for x in cmd_cfg.get("vy_range", [-0.5, 0.5]))
        self._wz_range = tuple(float(x) for x in cmd_cfg.get("wz_range", [-0.5, 0.5]))
        self._stand_still_prob = float(cmd_cfg.get("stand_still_prob", 0.12))
        self._resample_interval = int(cmd_cfg.get("resample_interval_steps", 250))

        self._target_height = float(self.env_cfg.get("target_torso_height", 0.64))
        self._min_height = float(self.env_cfg.get("min_torso_height", 0.34))
        self._max_tilt_gz = float(self.env_cfg.get("max_tilt_gravity_z", -0.45))
        self._gait_period = float(self.env_cfg.get("gait_period_s", 0.72))
        self._target_swing_height = float(self.env_cfg.get("target_foot_swing_height", 0.095))

        self._push_enabled = bool(self.dr_cfg.get("push_enabled", True)) and self._dr_enabled
        self._push_interval = int(self.dr_cfg.get("push_interval_steps", 150))
        self._push_vel_xy_max = float(self.dr_cfg.get("push_vel_xy_max", 0.45))
        self._action_delay_prob = float(self.dr_cfg.get("action_delay_prob", 0.5)) if self._dr_enabled else 0.0

        # Hip yaw & roll indices for gentle deviation regularization (matches natural soccer gait)
        self._hip_yaw_roll_idx = jp.array([12, 13, 18, 19], dtype=jp.int32)

    @property
    def observation_size(self) -> Dict[str, int]:
        return {
            "state": WALK_OBS_DIM,
            "privileged_state": WALK_OBS_DIM + PRIVILEGED_EXTRA_DIM,
        }

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        vx = jax.random.uniform(k1, (), minval=self._vx_range[0], maxval=self._vx_range[1])
        vy = jax.random.uniform(k2, (), minval=self._vy_range[0], maxval=self._vy_range[1])
        wz = jax.random.uniform(k3, (), minval=self._wz_range[0], maxval=self._wz_range[1])
        cmd = jp.array([vx, vy, wz], dtype=jp.float32)
        is_stand = jax.random.uniform(k4, ()) < self._stand_still_prob
        # Zero very small velocity commands to create crisp stand-still transitions
        small_cmd = (jp.linalg.norm(cmd[:2]) < 0.08) & (jp.abs(cmd[2]) < 0.08)
        return jp.where(is_stand | small_cmd, jp.zeros((3,), dtype=jp.float32), cmd)

    def _build_obs(
        self,
        data: mjx.Data,
        command: jax.Array,
        prev_action_23: jax.Array,
        contacts: jax.Array,
        push_xy: jax.Array,
        rng: jax.Array,
    ) -> Dict[str, jax.Array]:
        quat = data.qpos[3:7]
        gyro_clean = data.qvel[3:6]
        grav_clean = projected_gravity_body(quat)
        q_rel_clean = data.qpos[7 : 7 + NUM_JOINTS] - self._default_qpos
        dq_clean = data.qvel[6 : 6 + NUM_JOINTS]

        # ApolloCodebase WalkRunner explicitly zeroes head indices [0:2] in pos/vel/prev_action
        q_rel_clean = q_rel_clean.at[:2].set(0.0)
        dq_clean = dq_clean.at[:2].set(0.0)
        prev_act_masked = prev_action_23.at[:2].set(0.0)

        gyro_n, grav_n, q_rel_n, dq_n = self._add_sensor_noise(
            rng, gyro_clean, grav_clean, q_rel_clean, dq_clean
        )
        q_rel_n = q_rel_n.at[:2].set(0.0)
        dq_n = dq_n.at[:2].set(0.0)

        actor_obs = jp.concatenate([gyro_n, grav_n, command, q_rel_n, dq_n, prev_act_masked])
        clean_obs = jp.concatenate([gyro_clean, grav_clean, command, q_rel_clean, dq_clean, prev_act_masked])
        priv_obs = jp.concatenate([clean_obs, self._privileged_tail(data, contacts, push_xy)])
        return {"state": actor_obs, "privileged_state": priv_obs}

    def reset(self, rng: jax.Array) -> brax_base.State:
        rng, k_q, k_dq, k_cmd, k_obs, k_delay = jax.random.split(rng, 6)

        qpos = jp.concatenate([self._default_root_pos, self._default_root_quat, self._default_qpos])
        qvel = jp.zeros((self.mj_model.nv,), dtype=jp.float32)

        if self._dr_enabled:
            q_noise = float(self.dr_cfg.get("init_qpos_noise_rad", 0.05))
            dq_noise = float(self.dr_cfg.get("init_qvel_noise", 0.05))
            rand_q = self._default_qpos + jax.random.uniform(
                k_q, (NUM_JOINTS,), minval=-q_noise, maxval=q_noise
            )
            rand_q = jp.clip(rand_q, self._joint_lower, self._joint_upper)
            qpos = qpos.at[7 : 7 + NUM_JOINTS].set(rand_q)
            qvel = qvel.at[6:].set(
                jax.random.uniform(k_dq, (NUM_JOINTS,), minval=-dq_noise, maxval=dq_noise)
            )

        data = mjx.make_data(self.sys)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=self._default_qpos)
        data = mjx.forward(self.sys, data)

        command = self._sample_command(k_cmd)
        prev_action_23 = jp.zeros((NUM_JOINTS,), dtype=jp.float32)
        _, contacts = self._foot_clearances_and_contacts(data)
        lf_pos, rf_pos = self._foot_positions(data)
        push_xy = jp.zeros((2,), dtype=jp.float32)
        use_delay = jax.random.uniform(k_delay, ()) < self._action_delay_prob

        obs = self._build_obs(data, command, prev_action_23, contacts, push_xy, k_obs)

        metrics = {
            "reward_tracking_lin": jp.array(0.0, dtype=jp.float32),
            "reward_tracking_ang": jp.array(0.0, dtype=jp.float32),
            "reward_orientation": jp.array(0.0, dtype=jp.float32),
            "reward_feet_air": jp.array(0.0, dtype=jp.float32),
            "torso_height": data.qpos[2],
            "lin_vel_err": jp.array(0.0, dtype=jp.float32),
        }
        info = {
            "rng": rng,
            "step": jp.array(0, dtype=jp.int32),
            "command": command,
            "prev_action_23": prev_action_23,
            "prev_feet_xy": jp.stack([lf_pos[:2], rf_pos[:2]], axis=0),
            "feet_air_time": jp.zeros((2,), dtype=jp.float32),
            "last_contacts": contacts,
            "use_action_delay": use_delay,
            "last_push_xy": push_xy,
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
        rng, k_cmd, k_push, k_obs = jax.random.split(state.info["rng"], 4)
        step_idx = state.info["step"] + 1
        prev_action_23 = state.info["prev_action_23"]
        action_23 = self._expand_action(action)

        # Optional 1-control-step latency randomization for Sim2Sim robustness
        applied_act_23 = jp.where(state.info["use_action_delay"], prev_action_23, action_23)
        q_target = jp.clip(
            self._default_qpos + applied_act_23 * self._action_scale,
            self._joint_lower,
            self._joint_upper,
        )

        data = state.pipeline_state

        # Periodic random planar velocity push for disturbance rejection
        push_xy = jp.zeros((2,), dtype=jp.float32)
        if self._push_enabled:
            do_push = (step_idx % self._push_interval) == 0
            rand_push = jax.random.uniform(
                k_push, (2,), minval=-self._push_vel_xy_max, maxval=self._push_vel_xy_max
            )
            push_xy = jp.where(do_push, rand_push, push_xy)
            new_qvel = data.qvel.at[:2].add(push_xy)
            data = data.replace(qvel=new_qvel)

        data = self._step_physics(data, q_target)

        # Resample velocity commands periodically
        command = state.info["command"]
        resample = (step_idx % self._resample_interval) == 0
        command = jp.where(resample, self._sample_command(k_cmd), command)

        # Kinematics & contacts
        quat = data.qpos[3:7]
        grav_body = projected_gravity_body(quat)
        lin_vel_body = quat_rotate_inv(quat, data.qvel[0:3])
        ang_vel_body = data.qvel[3:6]
        q = data.qpos[7 : 7 + NUM_JOINTS]
        clearances, contacts = self._foot_clearances_and_contacts(data)
        lf_pos, rf_pos = self._foot_positions(data)
        feet_xy = jp.stack([lf_pos[:2], rf_pos[:2]], axis=0)
        feet_vel_xy = (feet_xy - state.info["prev_feet_xy"]) / self.control_dt

        # Gait phase clock for periodic bipedal foot lift when moving
        is_moving = (jp.linalg.norm(command[:2]) > 0.08) | (jp.abs(command[2]) > 0.08)
        phase = (step_idx.astype(jp.float32) * self.control_dt) / self._gait_period
        left_swing = jp.sin(2.0 * jp.pi * phase) > 0.0
        right_swing = ~left_swing
        swing_mask = jp.array([left_swing, right_swing], dtype=jp.float32)

        # Air-time reward on touchdown
        first_contact = (state.info["feet_air_time"] > 0.0) & contacts
        feet_air_time = state.info["feet_air_time"] + self.control_dt
        rew_air_time = jp.sum(
            jp.clip(feet_air_time - 0.18, -0.1, 0.35) * first_contact.astype(jp.float32)
        ) * is_moving.astype(jp.float32)
        feet_air_time = feet_air_time * (~contacts).astype(jp.float32)

        # Foot clearance reward aligned with reference swing phase
        clearance_err = jp.square(
            jp.clip(clearances, 0.0, self._target_swing_height) - self._target_swing_height * swing_mask
        )
        rew_clearance = jp.exp(-jp.sum(clearance_err) / 0.005) * is_moving.astype(jp.float32)

        # Foot slip penalty while in contact
        feet_speed_sq = jp.sum(jp.square(feet_vel_xy), axis=-1)
        rew_slip = jp.sum(feet_speed_sq * contacts.astype(jp.float32))

        # Core tracking rewards
        sigma = float(self.rew_cfg.get("tracking_sigma", 0.20))
        lin_vel_err_sq = jp.sum(jp.square(command[:2] - lin_vel_body[:2]))
        ang_vel_err_sq = jp.square(command[2] - ang_vel_body[2])
        rew_track_lin = jp.exp(-lin_vel_err_sq / sigma)
        rew_track_ang = jp.exp(-ang_vel_err_sq / sigma)

        # Posture, stability & regularization terms
        rew_orient = jp.sum(jp.square(grav_body[:2]))
        rew_height = jp.square(data.qpos[2] - self._target_height)
        rew_vz = jp.square(lin_vel_body[2])
        rew_wxy = jp.sum(jp.square(ang_vel_body[:2]))
        rew_stand_still = jp.sum(jp.abs(q[11:] - self._default_qpos[11:])) * (~is_moving).astype(jp.float32)
        rew_action_rate = jp.sum(jp.square(action_23 - prev_action_23))
        rew_torques = jp.sum(jp.square(data.qfrc_actuator[6:]))
        rew_limits = self._joint_limit_penalty(q)
        rew_hip_dev = jp.sum(jp.square(q[self._hip_yaw_roll_idx] - self._default_qpos[self._hip_yaw_roll_idx]))

        # Fall / NaN termination
        fallen = (data.qpos[2] < self._min_height) | (grav_body[2] > self._max_tilt_gz)
        has_nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        done = (fallen | has_nan).astype(jp.float32)

        w = self.rew_cfg
        reward = (
            float(w.get("tracking_lin_vel", 2.0)) * rew_track_lin
            + float(w.get("tracking_ang_vel", 1.2)) * rew_track_ang
            + float(w.get("alive", 0.6)) * (1.0 - done)
            + float(w.get("orientation", -2.5)) * rew_orient
            + float(w.get("torso_height", -3.0)) * rew_height
            + float(w.get("lin_vel_z", -1.5)) * rew_vz
            + float(w.get("ang_vel_xy", -0.15)) * rew_wxy
            + float(w.get("feet_air_time", 1.0)) * rew_air_time
            + float(w.get("feet_phase_clearance", 0.8)) * rew_clearance
            + float(w.get("feet_slip", -0.3)) * rew_slip
            + float(w.get("stand_still", -0.8)) * rew_stand_still
            + float(w.get("action_rate", -0.025)) * rew_action_rate
            + float(w.get("torques", -0.00015)) * rew_torques
            + float(w.get("dof_pos_limits", -1.5)) * rew_limits
            + float(w.get("joint_deviation_hip_yaw_roll", -0.15)) * rew_hip_dev
            + float(w.get("termination", -10.0)) * done
        )
        reward = jp.where(has_nan, jp.array(-10.0, dtype=jp.float32), reward)

        obs = self._build_obs(data, command, action_23, contacts, push_xy, k_obs)

        metrics = {
            **state.metrics,
            "reward_tracking_lin": rew_track_lin,
            "reward_tracking_ang": rew_track_ang,
            "reward_orientation": rew_orient,
            "reward_feet_air": rew_air_time,
            "torso_height": data.qpos[2],
            "lin_vel_err": jp.sqrt(lin_vel_err_sq + 1e-8),
        }
        info = {
            **state.info,
            "rng": rng,
            "step": step_idx,
            "command": command,
            "prev_action_23": action_23,
            "prev_feet_xy": feet_xy,
            "feet_air_time": feet_air_time,
            "last_contacts": contacts,
            "last_push_xy": push_xy,
        }
        return state.replace(
            pipeline_state=data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=info,
        )
