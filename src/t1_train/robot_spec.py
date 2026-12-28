"""Single source of truth for Booster T1 joint ordering, PD gains, and ONNX contracts.

Every joint name, actuator name, default standing pose, PD gain, action scale, and
observation/action dimension in this module is aligned verbatim with:
- RCSSServerMJ (`rcsssmj==0.2.1`, `resources/robots/T1/robot.xml`)
- XiangruiJiang/ApolloCodebase (`src/robot/t1_robot_model.cc`, `src/behavior/policy_common.h`,
  `src/behavior/walk_runner.cc`, `src/behavior/getup_runner.cc`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class JointSpec:
    """Metadata for one Booster T1 revolute joint."""

    index: int
    readable_name: str      # ApolloCodebase logical name (e.g. "Head_yaw")
    mjcf_joint_name: str    # RCSSServerMJ robot.xml joint name (e.g. "AAHead_yaw")
    actuator_name: str      # RCSSServerMJ S-expression effector name (e.g. "he1")
    sensor_pos_name: str    # RCSSServerMJ HJ perception name (e.g. "q_hj1")
    sensor_vel_name: str    # RCSSServerMJ jointvel sensor name (e.g. "dq_hj1")
    default_pos_rad: float  # ApolloCodebase kDefaultPosRad[i]
    kp: float               # ApolloCodebase T1RobotModel::joint_kp
    kd: float               # ApolloCodebase T1RobotModel::joint_kd
    torque_limit: float     # RCSSServerMJ robot.xml joint class actuatorfrcrange
    lower_rad: float        # RCSSServerMJ robot.xml joint range lower
    upper_rad: float        # RCSSServerMJ robot.xml joint range upper
    group: str              # "head" | "arm" | "waist" | "leg"


# Exact 23-joint ordering matching both RCSSServerMJ robot.xml and ApolloCodebase.
T1_JOINTS: Tuple[JointSpec, ...] = (
    # Head (0..1)
    JointSpec(0,  "Head_yaw",             "AAHead_yaw",          "he1",  "q_hj1",  "dq_hj1",   0.0,  10.0,  1.0,  7.0, -1.57, 1.57, "head"),
    JointSpec(1,  "Head_pitch",           "Head_pitch",          "he2",  "q_hj2",  "dq_hj2",   0.0,  20.0,  1.0,  7.0, -0.35, 1.22, "head"),
    # Left arm (2..5)
    JointSpec(2,  "Left_Shoulder_Pitch",  "Left_Shoulder_Pitch", "lae1", "q_laj1", "dq_laj1",  0.0,  45.0,  2.5, 18.0, -3.31, 1.22, "arm"),
    JointSpec(3,  "Left_Shoulder_Roll",   "Left_Shoulder_Roll",  "lae2", "q_laj2", "dq_laj2", -1.4,  45.0,  2.5, 18.0, -1.74, 1.57, "arm"),
    JointSpec(4,  "Left_Elbow_Pitch",     "Left_Elbow_Pitch",    "lae3", "q_laj3", "dq_laj3",  0.0,  30.0,  1.2, 18.0, -2.27, 2.27, "arm"),
    JointSpec(5,  "Left_Elbow_Yaw",       "Left_Elbow_Yaw",      "lae4", "q_laj4", "dq_laj4", -0.4,  30.0,  1.2, 18.0, -2.44, 0.00, "arm"),
    # Right arm (6..9)
    JointSpec(6,  "Right_Shoulder_Pitch", "Right_Shoulder_Pitch","rae1", "q_raj1", "dq_raj1",  0.0,  45.0,  2.5, 18.0, -3.31, 1.22, "arm"),
    JointSpec(7,  "Right_Shoulder_Roll",  "Right_Shoulder_Roll", "rae2", "q_raj2", "dq_raj2",  1.4,  45.0,  2.5, 18.0, -1.57, 1.74, "arm"),
    JointSpec(8,  "Right_Elbow_Pitch",    "Right_Elbow_Pitch",   "rae3", "q_raj3", "dq_raj3",  0.0,  30.0,  1.2, 18.0, -2.27, 2.27, "arm"),
    JointSpec(9,  "Right_Elbow_Yaw",      "Right_Elbow_Yaw",     "rae4", "q_raj4", "dq_raj4",  0.4,  30.0,  1.2, 18.0,  0.00, 2.44, "arm"),
    # Waist (10)
    JointSpec(10, "Waist",                "Waist",               "te1",  "q_tj1",  "dq_tj1",   0.0,  85.0,  5.0, 30.0, -1.57, 1.57, "waist"),
    # Left leg (11..16)
    JointSpec(11, "Left_Hip_Pitch",       "Left_Hip_Pitch",      "lle1", "q_llj1", "dq_llj1", -0.2, 130.0, 10.0, 45.0, -1.80, 1.57, "leg"),
    JointSpec(12, "Left_Hip_Roll",        "Left_Hip_Roll",       "lle2", "q_llj2", "dq_llj2",  0.0,  90.0,  8.0, 30.0, -0.20, 1.57, "leg"),
    JointSpec(13, "Left_Hip_Yaw",         "Left_Hip_Yaw",        "lle3", "q_llj3", "dq_llj3",  0.0,  70.0,  3.0, 30.0, -1.00, 1.00, "leg"),
    JointSpec(14, "Left_Knee_Pitch",      "Left_Knee_Pitch",     "lle4", "q_llj4", "dq_llj4",  0.4, 140.0,  6.0, 60.0,  0.00, 2.34, "leg"),
    JointSpec(15, "Left_Ankle_Pitch",     "Left_Ankle_Pitch",    "lle5", "q_llj5", "dq_llj5", -0.2,  45.0,  2.0, 20.0, -0.87, 0.35, "leg"),
    JointSpec(16, "Left_Ankle_Roll",      "Left_Ankle_Roll",     "lle6", "q_llj6", "dq_llj6",  0.0,  40.0,  1.8, 15.0, -0.44, 0.44, "leg"),
    # Right leg (17..22)
    JointSpec(17, "Right_Hip_Pitch",      "Right_Hip_Pitch",     "rle1", "q_rlj1", "dq_rlj1", -0.2, 130.0, 10.0, 45.0, -1.80, 1.57, "leg"),
    JointSpec(18, "Right_Hip_Roll",       "Right_Hip_Roll",      "rle2", "q_rlj2", "dq_rlj2",  0.0,  90.0,  8.0, 30.0, -1.57, 0.20, "leg"),
    JointSpec(19, "Right_Hip_Yaw",        "Right_Hip_Yaw",       "rle3", "q_rlj3", "dq_rlj3",  0.0,  70.0,  3.0, 30.0, -1.00, 1.00, "leg"),
    JointSpec(20, "Right_Knee_Pitch",     "Right_Knee_Pitch",    "rle4", "q_rlj4", "dq_rlj4",  0.4, 140.0,  6.0, 60.0,  0.00, 2.34, "leg"),
    JointSpec(21, "Right_Ankle_Pitch",    "Right_Ankle_Pitch",   "rle5", "q_rlj5", "dq_rlj5", -0.2,  45.0,  2.0, 20.0, -0.87, 0.35, "leg"),
    JointSpec(22, "Right_Ankle_Roll",     "Right_Ankle_Roll",    "rle6", "q_rlj6", "dq_rlj6",  0.0,  40.0,  1.8, 15.0, -0.44, 0.44, "leg"),
)

NUM_JOINTS: int = len(T1_JOINTS)  # 23
assert NUM_JOINTS == 23

# Simulation timing matching RCSSServerMJ (world.xml timestep=0.005, n_substeps=4 -> 50 Hz)
SIM_DT: float = 0.005
N_SUBSTEPS: int = 4
CONTROL_DT: float = SIM_DT * N_SUBSTEPS  # 0.02 s (50 Hz)

# Nominal standing torso spawn height from RCSSServerMJ T1/robot.xml (with default pose slight crouch)
DEFAULT_ROOT_POS = np.array([0.0, 0.0, 0.666], dtype=np.float32)
DEFAULT_ROOT_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

# Vectorized parameter arrays (float32)
DEFAULT_POS_RAD = np.array([j.default_pos_rad for j in T1_JOINTS], dtype=np.float32)
JOINT_KP = np.array([j.kp for j in T1_JOINTS], dtype=np.float32)
JOINT_KD = np.array([j.kd for j in T1_JOINTS], dtype=np.float32)
JOINT_TORQUE_LIMITS = np.array([j.torque_limit for j in T1_JOINTS], dtype=np.float32)
JOINT_LOWER_RAD = np.array([j.lower_rad for j in T1_JOINTS], dtype=np.float32)
JOINT_UPPER_RAD = np.array([j.upper_rad for j in T1_JOINTS], dtype=np.float32)

READABLE_JOINT_NAMES: Tuple[str, ...] = tuple(j.readable_name for j in T1_JOINTS)
MJCF_JOINT_NAMES: Tuple[str, ...] = tuple(j.mjcf_joint_name for j in T1_JOINTS)
ACTUATOR_NAMES: Tuple[str, ...] = tuple(j.actuator_name for j in T1_JOINTS)
SENSOR_POS_NAMES: Tuple[str, ...] = tuple(j.sensor_pos_name for j in T1_JOINTS)

SENSOR_POS_TO_INDEX = {j.sensor_pos_name: j.index for j in T1_JOINTS}
READABLE_TO_INDEX = {j.readable_name: j.index for j in T1_JOINTS}

# Joint index subsets for configurable active DoF training modes
HEAD_INDICES: Tuple[int, ...] = (0, 1)
UPPER_BODY_INDICES: Tuple[int, ...] = tuple(range(2, 11))
LEG_INDICES: Tuple[int, ...] = tuple(range(11, 23))
BODY_INDICES: Tuple[int, ...] = tuple(range(2, 23))
ALL_INDICES: Tuple[int, ...] = tuple(range(0, 23))

DOF_MODE_TO_INDICES = {
    "legs12": LEG_INDICES,
    "body21": BODY_INDICES,
    "all23": ALL_INDICES,
}

# ApolloCodebase ONNX static tensor contracts & action decoding constants
WALK_OBS_DIM: int = 78          # 6 (IMU) + 3 (cmd) + 23 (q-q0) + 23 (dq) + 23 (prev_act)
WALK_ACTION_DIM: int = 23       # Always exported as static [1, 23]
WALK_ACTION_SCALE: float = 0.25
WALK_ACTION_CLIP: float = 5.0
WALK_CMD_LOW = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
WALK_CMD_HIGH = np.array([1.0, 0.5, 0.5], dtype=np.float32)

GETUP_OBS_DIM: int = 75         # 6 (IMU) + 23 (q-q0) + 23 (dq) + 23 (prev_act)
GETUP_ACTION_DIM: int = 23      # Always exported as static [1, 23]
GETUP_ACTION_SCALE: float = 0.6 # Relative control: target_q = current_q + action * 0.6
GETUP_ACTION_CLIP: float = 5.0
UPRIGHT_GRAVITY_Z_THRESHOLD: float = -0.85  # Standing: gravity_body.z ~ -1.0 (~32 deg cone)
FALLEN_GRAVITY_Z_THRESHOLD: float = -0.60   # Trigger get-up in state machine (~53 deg tilt)


def active_indices_for_mode(mode: str) -> Tuple[int, ...]:
    """Return sorted active joint indices for a named DoF control mode."""
    if mode not in DOF_MODE_TO_INDICES:
        raise ValueError(
            f"Unsupported active_dof_mode '{mode}'. Expected one of {sorted(DOF_MODE_TO_INDICES)}."
        )
    return DOF_MODE_TO_INDICES[mode]
