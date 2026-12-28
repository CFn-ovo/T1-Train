"""Shared MJX base environment, math utilities, and domain randomization for Booster T1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Tuple

from brax.envs import base as brax_base
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from t1_train.assets_builder import assets_t1_dir, build_t1_scene_xmls
from t1_train.robot_spec import (
    DEFAULT_POS_RAD,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    JOINT_LOWER_RAD,
    JOINT_UPPER_RAD,
    NUM_JOINTS,
    active_indices_for_mode,
)


def quat_conj(q: jax.Array) -> jax.Array:
    """Conjugate of a wxyz quaternion."""
    return jp.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def quat_mul(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return jp.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=q1.dtype,
    )


def quat_rotate(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate 3D vector `v` by unit quaternion `q` (wxyz)."""
    q_vec = q[1:4]
    t = 2.0 * jp.cross(q_vec, v)
    return v + q[0] * t + jp.cross(q_vec, t)


def quat_rotate_inv(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate world-frame 3D vector `v` into local body frame using `q` (wxyz)."""
    return quat_rotate(quat_conj(q), v)


def quat_from_euler_xyz(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
    """Construct wxyz quaternion from intrinsic ZYX (yaw-pitch-roll) Euler angles."""
    cr = jp.cos(0.5 * roll)
    sr = jp.sin(0.5 * roll)
    cp = jp.cos(0.5 * pitch)
    sp = jp.sin(0.5 * pitch)
    cy = jp.cos(0.5 * yaw)
    sy = jp.sin(0.5 * yaw)
    return jp.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=jp.float32,
    )


def projected_gravity_body(quat_wxyz: jax.Array) -> jax.Array:
    """Project world gravity (0, 0, -1) into torso body frame.

    Matches ApolloCodebase `build_imu_obs`: standing upright -> (0, 0, -1).
    """
    return quat_rotate_inv(quat_wxyz, jp.array([0.0, 0.0, -1.0], dtype=jp.float32))


class T1MjxBaseEnv(brax_base.Env):
    """Base Brax-compatible MJX environment for Booster T1 aligned with RCSSServerMJ."""

    def __init__(self, config: Mapping[str, Any], xml_path: str | Path | None = None):
        self.cfg = dict(config)
        self.env_cfg = dict(config.get("env", {}))
        self.dr_cfg = dict(self.env_cfg.get("domain_randomization", {}))
        self.rew_cfg = dict(self.env_cfg.get("rewards", {}))

        resolved_xml = self._resolve_xml_path(xml_path or self.cfg.get("xml_path"))
        self.xml_path = resolved_xml
        self.mj_model = mujoco.MjModel.from_xml_path(str(resolved_xml))
        self.sys = mjx.put_model(self.mj_model)

        self.sim_dt = float(self.env_cfg.get("sim_dt", self.mj_model.opt.timestep))
        self.n_substeps = int(self.env_cfg.get("n_substeps", 4))
        self.control_dt = self.sim_dt * self.n_substeps

        self.active_dof_mode = str(self.env_cfg.get("active_dof_mode", "legs12"))
        self.active_indices_tuple = active_indices_for_mode(self.active_dof_mode)
        self._active_indices = jp.array(self.active_indices_tuple, dtype=jp.int32)
        self._action_clip = float(self.env_cfg.get("action_clip", 5.0))
        self._action_scale = float(self.env_cfg.get("action_scale", 0.25))

        # Cached constant JAX arrays
        self._default_root_pos = jp.array(DEFAULT_ROOT_POS, dtype=jp.float32)
        self._default_root_quat = jp.array(DEFAULT_ROOT_QUAT_WXYZ, dtype=jp.float32)
        self._default_qpos = jp.array(DEFAULT_POS_RAD, dtype=jp.float32)
        self._joint_lower = jp.array(JOINT_LOWER_RAD, dtype=jp.float32)
        self._joint_upper = jp.array(JOINT_UPPER_RAD, dtype=jp.float32)

        # Important MuJoCo element IDs
        self.floor_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.left_foot_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
        self.right_foot_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")
        self.foot_half_height = float(self.mj_model.geom_size[self.left_foot_geom_id, 2])

        # Soft joint limit margin (90% of range)
        q_mid = 0.5 * (self._joint_lower + self._joint_upper)
        q_half = 0.5 * (self._joint_upper - self._joint_lower)
        self._soft_lower = q_mid - 0.90 * q_half
        self._soft_upper = q_mid + 0.90 * q_half

        self._dr_enabled = bool(self.dr_cfg.get("enabled", True))

    @staticmethod
    def _resolve_xml_path(xml_path: str | Path | None) -> Path:
        if xml_path is not None:
            p = Path(xml_path)
            if p.exists():
                return p.resolve()
            candidate = assets_t1_dir().parents[1] / p
            if candidate.exists():
                return candidate.resolve()
        default_mjx = assets_t1_dir() / "t1_mjx.xml"
        if not default_mjx.exists():
            build_t1_scene_xmls()
        return default_mjx.resolve()

    @property
    def dt(self) -> float:
        return self.control_dt

    @property
    def backend(self) -> str:
        return "mjx"

    @property
    def action_size(self) -> int:
        return len(self.active_indices_tuple)

    def _expand_action(self, active_action: jax.Array) -> jax.Array:
        """Clip active action to [-clip, +clip] and scatter into 23-DoF vector."""
        clipped = jp.clip(active_action, -self._action_clip, self._action_clip)
        return jp.zeros((NUM_JOINTS,), dtype=jp.float32).at[self._active_indices].set(clipped)

    def _step_physics(self, data: mjx.Data, ctrl: jax.Array) -> mjx.Data:
        """Advance MJX simulation by `n_substeps` with constant target position `ctrl`."""
        data = data.replace(ctrl=ctrl)

        def body_fn(d, _):
            return mjx.step(self.sys, d), None

        data, _ = jax.lax.scan(body_fn, data, None, length=self.n_substeps)
        return data

    def _foot_positions(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        return data.geom_xpos[self.left_foot_geom_id], data.geom_xpos[self.right_foot_geom_id]

    def _foot_clearances_and_contacts(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        lf_pos, rf_pos = self._foot_positions(data)
        clearances = jp.array(
            [lf_pos[2] - self.foot_half_height, rf_pos[2] - self.foot_half_height],
            dtype=jp.float32,
        )
        contacts = clearances < 0.014
        return clearances, contacts

    def _add_sensor_noise(
        self,
        rng: jax.Array,
        gyro: jax.Array,
        gravity: jax.Array,
        q_rel: jax.Array,
        dq: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        if not self._dr_enabled:
            return gyro, gravity, q_rel, dq
        r1, r2, r3, r4 = jax.random.split(rng, 4)
        gyro = gyro + float(self.dr_cfg.get("obs_gyro_noise_std", 0.0)) * jax.random.normal(r1, gyro.shape)
        gravity = gravity + float(self.dr_cfg.get("obs_gravity_noise_std", 0.0)) * jax.random.normal(r2, gravity.shape)
        gravity = gravity / (jp.linalg.norm(gravity) + 1e-6)
        q_rel = q_rel + float(self.dr_cfg.get("obs_qpos_noise_std", 0.0)) * jax.random.normal(r3, q_rel.shape)
        dq = dq + float(self.dr_cfg.get("obs_qvel_noise_std", 0.0)) * jax.random.normal(r4, dq.shape)
        return gyro, gravity, q_rel, dq

    def _joint_limit_penalty(self, q: jax.Array) -> jax.Array:
        below = jp.clip(self._soft_lower - q, 0.0, None)
        above = jp.clip(q - self._soft_upper, 0.0, None)
        return jp.sum(below + above)

    def _privileged_tail(self, data: mjx.Data, contacts: jax.Array, push_xy: jax.Array) -> jax.Array:
        """Privileged critic-only state: body linvel[3], torso height[1], contacts[2], push[2], DR[3]."""
        quat = data.qpos[3:7]
        lin_vel_body = quat_rotate_inv(quat, data.qvel[0:3])
        torso_z = jp.array([data.qpos[2]], dtype=jp.float32)
        floor_fric = jp.array([self.sys.geom_friction[self.floor_geom_id, 0]], dtype=jp.float32)
        torso_mass = jp.array([self.sys.body_mass[self.torso_body_id] / 12.0], dtype=jp.float32)
        mean_damp = jp.array([jp.mean(self.sys.dof_damping[6:]) * 100.0], dtype=jp.float32)
        return jp.concatenate(
            [
                lin_vel_body,
                torso_z,
                contacts.astype(jp.float32),
                push_xy,
                floor_fric,
                torso_mass,
                mean_damp,
            ]
        )


def make_domain_randomization_fn(
    env: T1MjxBaseEnv,
) -> Callable[[mjx.Model, jax.Array], Tuple[mjx.Model, mjx.Model]] | None:
    """Create a Brax-compatible MJX model domain randomization function."""
    dr_cfg = env.dr_cfg
    if not bool(dr_cfg.get("enabled", True)):
        return None

    fric_low, fric_high = [float(x) for x in dr_cfg.get("friction_range", [0.65, 1.25])]
    mass_low, mass_high = [float(x) for x in dr_cfg.get("torso_mass_offset_kg", [-1.5, 1.5])]
    damp_low, damp_high = [float(x) for x in dr_cfg.get("dof_damping_scale_range", [0.85, 1.15])]

    floor_id = env.floor_geom_id
    lf_id = env.left_foot_geom_id
    rf_id = env.right_foot_geom_id
    torso_id = env.torso_body_id

    def rand_fn(sys: mjx.Model, rng: jax.Array) -> Tuple[mjx.Model, mjx.Model]:
        @jax.vmap
        def _randomize_one(key: jax.Array):
            k1, k2, k3 = jax.random.split(key, 3)

            fric = jax.random.uniform(k1, (), minval=fric_low, maxval=fric_high)
            geom_friction = sys.geom_friction.at[floor_id, 0].set(fric)
            geom_friction = geom_friction.at[lf_id, 0].set(fric)
            geom_friction = geom_friction.at[rf_id, 0].set(fric)

            mass_delta = jax.random.uniform(k2, (), minval=mass_low, maxval=mass_high)
            body_mass = sys.body_mass.at[torso_id].add(mass_delta)

            damp_scale = jax.random.uniform(k3, (NUM_JOINTS,), minval=damp_low, maxval=damp_high)
            dof_damping = sys.dof_damping.at[6:].multiply(damp_scale)
            return geom_friction, body_mass, dof_damping

        geom_friction, body_mass, dof_damping = _randomize_one(rng)

        in_axes = jax.tree_util.tree_map(lambda _: None, sys)
        in_axes = in_axes.tree_replace(
            {
                "geom_friction": 0,
                "body_mass": 0,
                "dof_damping": 0,
            }
        )
        sys_v = sys.tree_replace(
            {
                "geom_friction": geom_friction,
                "body_mass": body_mass,
                "dof_damping": dof_damping,
            }
        )
        return sys_v, in_axes

    return rand_fn
