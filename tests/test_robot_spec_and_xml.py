"""Tests for Booster T1 robot specification, XML asset parity, and PD torque equivalence."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from t1_train.assets_builder import assets_t1_dir, build_t1_scene_xmls
from t1_train.robot_spec import (
    ACTUATOR_NAMES,
    DEFAULT_POS_RAD,
    JOINT_KD,
    JOINT_KP,
    JOINT_TORQUE_LIMITS,
    MJCF_JOINT_NAMES,
    NUM_JOINTS,
    SIM_DT,
    T1_JOINTS,
)


def test_t1_spec_matches_apollo_and_rcsssmj():
    assert NUM_JOINTS == 23
    assert len(T1_JOINTS) == 23
    assert len(ACTUATOR_NAMES) == 23
    assert ACTUATOR_NAMES[0] == "he1"
    assert ACTUATOR_NAMES[10] == "te1"
    assert ACTUATOR_NAMES[11] == "lle1"
    assert ACTUATOR_NAMES[17] == "rle1"
    assert ACTUATOR_NAMES[22] == "rle6"

    raw_xml = assets_t1_dir() / "t1_rcsssmj_raw.xml"
    assert raw_xml.exists()
    root = ET.parse(raw_xml).getroot()
    xml_joints = [el.attrib["name"] for el in root.iter("joint") if "name" in el.attrib]
    assert tuple(xml_joints) == MJCF_JOINT_NAMES


def test_cpu_and_mjx_xml_parity_and_pd_torque():
    cpu_xml, mjx_xml = build_t1_scene_xmls()
    m_cpu = mujoco.MjModel.from_xml_path(str(cpu_xml))
    m_mjx = mujoco.MjModel.from_xml_path(str(mjx_xml))

    assert m_cpu.nq == 30 and m_cpu.nv == 29 and m_cpu.nu == 23
    assert m_mjx.nq == 30 and m_mjx.nv == 29 and m_mjx.nu == 23
    assert np.isclose(m_cpu.opt.timestep, SIM_DT)
    assert np.isclose(m_mjx.opt.timestep, SIM_DT)
    np.testing.assert_allclose(m_cpu.body_mass, m_mjx.body_mass, atol=1e-7)

    # Verify exact joint ordering matches qpos[7:30]
    for idx, j in enumerate(T1_JOINTS):
        jid = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_JOINT, j.mjcf_joint_name)
        assert m_cpu.jnt_qposadr[jid] == 7 + idx
        assert m_cpu.jnt_dofadr[jid] == 6 + idx

    # Verify foot clearance at home keyframe is non-penetrating and near 0
    d_cpu = mujoco.MjData(m_cpu)
    mujoco.mj_resetDataKeyframe(m_cpu, d_cpu, 0)
    mujoco.mj_forward(m_cpu, d_cpu)
    lf_id = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    foot_bottom_z = d_cpu.geom_xpos[lf_id, 2] - m_cpu.geom_size[lf_id, 2]
    assert -1e-3 < foot_bottom_z < 5e-3

    # Verify gyro sensor matches freejoint body angular velocity qvel[3:6]
    d_cpu.qvel[3:6] = np.array([0.12, -0.34, 0.56])
    mujoco.mj_forward(m_cpu, d_cpu)
    np.testing.assert_allclose(d_cpu.sensor("torso_gyro").data, d_cpu.qvel[3:6], atol=1e-6)

    # Verify exact RCSSServerMJ PD torque law: clip(kp*(q_target - q) - kd*dq, -lim, +lim)
    mujoco.mj_resetDataKeyframe(m_cpu, d_cpu, 0)
    target = DEFAULT_POS_RAD.copy()
    target[11] += 0.25
    target[14] += 0.30
    d_cpu.qvel[6:] = 0.25
    d_cpu.ctrl[:] = target
    mujoco.mj_forward(m_cpu, d_cpu)
    expected_tau = np.clip(
        JOINT_KP * (target - d_cpu.qpos[7:]) - JOINT_KD * d_cpu.qvel[6:],
        -JOINT_TORQUE_LIMITS,
        JOINT_TORQUE_LIMITS,
    )
    np.testing.assert_allclose(d_cpu.qfrc_actuator[6:], expected_tau, atol=1e-5)

    # Verify MJX compiles and matches CPU standing trajectory closely over 20 steps
    mujoco.mj_resetDataKeyframe(m_cpu, d_cpu, 0)
    for _ in range(20):
        d_cpu.ctrl[:] = DEFAULT_POS_RAD
        mujoco.mj_step(m_cpu, d_cpu)

    mx = mjx.put_model(m_mjx)
    dx = mjx.make_data(mx).replace(
        qpos=jp.array(m_mjx.key_qpos[0]),
        ctrl=jp.array(DEFAULT_POS_RAD),
    )
    step_fn = jax.jit(mjx.step)
    for _ in range(20):
        dx = step_fn(mx, dx)

    assert not bool(jp.isnan(dx.qpos).any())
    assert abs(float(dx.qpos[2]) - float(d_cpu.qpos[2])) < 5e-3
