"""Standard MuJoCo CPU Sim2Sim evaluator, dataset exporter, and offline video renderer.

Evaluates exported static ONNX policies (`walk/policy.onnx` or `getup/policy.onnx`)
using the verbatim RCSSServerMJ Booster T1 physics model (`t1_rcsssmj_scene.xml`) at
50 Hz (`timestep=0.005`, `n_substeps=4`).

Exports:
- `eval_summary.json`        Aggregate Sim2Sim metrics
- `eval_episodes.csv`        Per-scenario episode statistics
- `rollout_trajectories.npz` Full time-series state/action/torque arrays per scenario
- `rollout_sample.csv`       Tabular 50 Hz trajectory for the primary showcase scenario
- `eval_plots.png`           Diagnostic kinematics & tracking plots
- `train_curves.png`         Training reward/loss curves (when `train_metrics.csv` is supplied)
- `eval_demo.mp4`            Offline MuJoCo EGL rendered video
"""

from __future__ import annotations

import os

# Default to headless EGL before importing MuJoCo on Linux / Colab servers
os.environ.setdefault("MUJOCO_GL", "egl")

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort

from t1_train.assets_builder import assets_t1_dir, build_t1_scene_xmls
from t1_train.export_onnx import verify_onnx_contract
from t1_train.robot_spec import (
    CONTROL_DT,
    DEFAULT_POS_RAD,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    GETUP_ACTION_CLIP,
    GETUP_ACTION_SCALE,
    JOINT_LOWER_RAD,
    JOINT_UPPER_RAD,
    N_SUBSTEPS,
    NUM_JOINTS,
    READABLE_JOINT_NAMES,
    UPRIGHT_GRAVITY_Z_THRESHOLD,
    WALK_ACTION_CLIP,
    WALK_ACTION_SCALE,
)


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return v + q[0] * t + np.cross(qv, t)


def _quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _quat_rotate_np(_quat_conj_np(q), v)


def _quat_from_euler_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


class OnnxPolicyController:
    """Exact NumPy/ONNXRuntime replica of ApolloCodebase WalkRunner / GetupRunner."""

    def __init__(self, onnx_path: str | Path, task: str):
        self.task = task.lower()
        self.onnx_path = Path(onnx_path)
        self.contract = verify_onnx_contract(self.onnx_path, task=self.task)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.prev_action = np.zeros((NUM_JOINTS,), dtype=np.float32)

    def reset(self) -> None:
        self.prev_action.fill(0.0)

    def step(
        self,
        *,
        gyro_rad_s: np.ndarray,
        quat_wxyz: np.ndarray,
        q_rad: np.ndarray,
        dq_rad_s: np.ndarray,
        command: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(obs, clipped_action_23, target_q_rad_23)` matching ApolloCodebase."""
        grav_body = _quat_rotate_inv_np(
            np.asarray(quat_wxyz, dtype=np.float64), np.array([0.0, 0.0, -1.0], dtype=np.float64)
        ).astype(np.float32)
        gyro = np.asarray(gyro_rad_s, dtype=np.float32)
        q_rel = np.asarray(q_rad, dtype=np.float32) - DEFAULT_POS_RAD
        dq = np.asarray(dq_rad_s, dtype=np.float32)
        prev = self.prev_action.copy()

        if self.task == "walk":
            cmd = np.zeros((3,), dtype=np.float32) if command is None else np.asarray(command, dtype=np.float32)
            cmd = np.array(
                [
                    np.clip(cmd[0], -0.5, 1.0),
                    np.clip(cmd[1], -0.5, 0.5),
                    np.clip(cmd[2], -0.5, 0.5),
                ],
                dtype=np.float32,
            )
            q_rel[:2] = 0.0
            dq[:2] = 0.0
            prev[:2] = 0.0
            obs = np.concatenate([gyro, grav_body, cmd, q_rel, dq, prev], axis=0).astype(np.float32)
            raw_act = self.session.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0][0]
            act = np.clip(raw_act, -WALK_ACTION_CLIP, WALK_ACTION_CLIP).astype(np.float32)
            self.prev_action = act.copy()
            q_target = np.clip(DEFAULT_POS_RAD + act * WALK_ACTION_SCALE, JOINT_LOWER_RAD, JOINT_UPPER_RAD)
            return obs, act, q_target

        if self.task == "getup":
            obs = np.concatenate([gyro, grav_body, q_rel, dq, prev], axis=0).astype(np.float32)
            raw_act = self.session.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0][0]
            act = np.clip(raw_act, -GETUP_ACTION_CLIP, GETUP_ACTION_CLIP).astype(np.float32)
            self.prev_action = act.copy()
            # Exact ApolloCodebase GetupRunner relative control: target = current_q + act * 0.6
            q_target = np.clip(
                np.asarray(q_rad, dtype=np.float32) + act * GETUP_ACTION_SCALE,
                JOINT_LOWER_RAD,
                JOINT_UPPER_RAD,
            )
            return obs, act, q_target

        raise ValueError(f"Unsupported task '{self.task}'")


def _resolve_eval_xml(xml_path: str | Path | None) -> Path:
    if xml_path is not None:
        p = Path(xml_path)
        if p.exists():
            return p.resolve()
    default_cpu = assets_t1_dir() / "t1_rcsssmj_scene.xml"
    if not default_cpu.exists():
        build_t1_scene_xmls()
    return default_cpu.resolve()


def _init_getup_pose(data: mujoco.MjData, model: mujoco.MjModel, pose_name: str) -> None:
    mujoco.mj_resetData(model, data)
    q = DEFAULT_POS_RAD.copy()
    if pose_name == "supine_face_up":
        quat = _quat_from_euler_np(0.0, -0.5 * np.pi, 0.0)
        z = 0.22
    elif pose_name == "prone_face_down":
        quat = _quat_from_euler_np(0.0, 0.5 * np.pi, 0.0)
        z = 0.24
    elif pose_name == "side_left":
        quat = _quat_from_euler_np(0.5 * np.pi, 0.0, 0.0)
        z = 0.24
    elif pose_name == "side_right":
        quat = _quat_from_euler_np(-0.5 * np.pi, 0.0, 0.0)
        z = 0.24
    else:
        raise ValueError(f"Unknown getup pose '{pose_name}'")

    data.qpos[0:3] = np.array([0.0, 0.0, z], dtype=np.float64)
    data.qpos[3:7] = quat
    data.qpos[7 : 7 + NUM_JOINTS] = q
    data.qvel[:] = 0.0
    data.ctrl[:] = q
    mujoco.mj_forward(model, data)
    for _ in range(N_SUBSTEPS):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _run_single_episode(
    model: mujoco.MjModel,
    controller: OnnxPolicyController,
    *,
    scenario_name: str,
    num_steps: int,
    command: Sequence[float] | None = None,
    push_step: int | None = None,
    push_vel_xy: tuple[float, float] = (0.35, -0.25),
    renderer: mujoco.Renderer | None = None,
    video_stride: int = 2,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[np.ndarray]]:
    data = mujoco.MjData(model)
    controller.reset()

    if controller.task == "walk":
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[0:3] = DEFAULT_ROOT_POS
        data.qpos[3:7] = DEFAULT_ROOT_QUAT_WXYZ
        data.qpos[7 : 7 + NUM_JOINTS] = DEFAULT_POS_RAD
        data.qvel[:] = 0.0
        data.ctrl[:] = DEFAULT_POS_RAD
        mujoco.mj_forward(model, data)
    else:
        _init_getup_pose(data, model, scenario_name)

    cmd_vec = np.zeros((3,), dtype=np.float32) if command is None else np.asarray(command, dtype=np.float32)

    times = np.zeros((num_steps,), dtype=np.float32)
    cmds = np.zeros((num_steps, 3), dtype=np.float32)
    root_pos = np.zeros((num_steps, 3), dtype=np.float32)
    root_quat = np.zeros((num_steps, 4), dtype=np.float32)
    root_linvel_body = np.zeros((num_steps, 3), dtype=np.float32)
    gyro_body = np.zeros((num_steps, 3), dtype=np.float32)
    grav_body_arr = np.zeros((num_steps, 3), dtype=np.float32)
    qpos_arr = np.zeros((num_steps, NUM_JOINTS), dtype=np.float32)
    qvel_arr = np.zeros((num_steps, NUM_JOINTS), dtype=np.float32)
    act_arr = np.zeros((num_steps, NUM_JOINTS), dtype=np.float32)
    target_arr = np.zeros((num_steps, NUM_JOINTS), dtype=np.float32)
    torque_arr = np.zeros((num_steps, NUM_JOINTS), dtype=np.float32)
    upright_arr = np.zeros((num_steps,), dtype=np.bool_)
    frames: list[np.ndarray] = []

    survived_steps = 0
    fell = False
    first_upright_step: int | None = None

    for t in range(num_steps):
        if push_step is not None and t == push_step:
            data.qvel[0] += push_vel_xy[0]
            data.qvel[1] += push_vel_xy[1]

        quat = data.qpos[3:7].copy()
        gyro = data.qvel[3:6].copy()
        q = data.qpos[7 : 7 + NUM_JOINTS].copy()
        dq = data.qvel[6 : 6 + NUM_JOINTS].copy()

        _, act, q_target = controller.step(
            gyro_rad_s=gyro,
            quat_wxyz=quat,
            q_rad=q,
            dq_rad_s=dq,
            command=cmd_vec,
        )

        data.ctrl[:] = q_target
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(model, data)

        quat_after = data.qpos[3:7].copy()
        grav_after = _quat_rotate_inv_np(quat_after, np.array([0.0, 0.0, -1.0]))
        linvel_after = _quat_rotate_inv_np(quat_after, data.qvel[0:3])
        is_upright = bool(grav_after[2] < UPRIGHT_GRAVITY_Z_THRESHOLD and data.qpos[2] > 0.50)

        times[t] = (t + 1) * CONTROL_DT
        cmds[t] = cmd_vec
        root_pos[t] = data.qpos[0:3]
        root_quat[t] = quat_after
        root_linvel_body[t] = linvel_after
        gyro_body[t] = data.qvel[3:6]
        grav_body_arr[t] = grav_after
        qpos_arr[t] = data.qpos[7 : 7 + NUM_JOINTS]
        qvel_arr[t] = data.qvel[6 : 6 + NUM_JOINTS]
        act_arr[t] = act
        target_arr[t] = q_target
        torque_arr[t] = data.qfrc_actuator[6 : 6 + NUM_JOINTS]
        upright_arr[t] = is_upright

        if renderer is not None and (t % video_stride == 0):
            renderer.update_scene(data, camera="track_diag")
            frames.append(renderer.render())

        if is_upright and first_upright_step is None:
            first_upright_step = t + 1

        survived_steps = t + 1
        if controller.task == "walk":
            if data.qpos[2] < 0.34 or grav_after[2] > -0.45:
                fell = True
                break

    sl = slice(0, survived_steps)
    traj = {
        "time_s": times[sl],
        "command": cmds[sl],
        "root_pos": root_pos[sl],
        "root_quat_wxyz": root_quat[sl],
        "root_linvel_body": root_linvel_body[sl],
        "gyro_body": gyro_body[sl],
        "projected_gravity": grav_body_arr[sl],
        "qpos": qpos_arr[sl],
        "qvel": qvel_arr[sl],
        "action": act_arr[sl],
        "q_target": target_arr[sl],
        "torque": torque_arr[sl],
        "upright": upright_arr[sl],
    }

    lin_err = np.linalg.norm(traj["root_linvel_body"][:, :2] - traj["command"][:, :2], axis=-1)
    ang_err = np.abs(traj["gyro_body"][:, 2] - traj["command"][:, 2])
    torque_rms = float(np.sqrt(np.mean(np.square(traj["torque"]))))

    if controller.task == "walk":
        ep_summary = {
            "scenario": scenario_name,
            "cmd_vx": float(cmd_vec[0]),
            "cmd_vy": float(cmd_vec[1]),
            "cmd_wz": float(cmd_vec[2]),
            "steps": survived_steps,
            "duration_s": round(survived_steps * CONTROL_DT, 3),
            "survived_full": not fell,
            "lin_vel_rmse_mps": round(float(np.sqrt(np.mean(np.square(lin_err)))), 4),
            "ang_vel_rmse_radps": round(float(np.sqrt(np.mean(np.square(ang_err)))), 4),
            "mean_torso_height_m": round(float(np.mean(traj["root_pos"][:, 2])), 4),
            "final_distance_m": round(float(np.linalg.norm(traj["root_pos"][-1, :2])), 4),
            "torque_rms_nm": round(torque_rms, 4),
        }
    else:
        final_tail = max(1, min(25, survived_steps))
        final_upright_ratio = float(np.mean(traj["upright"][-final_tail:]))
        succeeded = final_upright_ratio >= 0.8
        ep_summary = {
            "scenario": scenario_name,
            "steps": survived_steps,
            "duration_s": round(survived_steps * CONTROL_DT, 3),
            "succeeded": succeeded,
            "time_to_upright_s": (
                round(first_upright_step * CONTROL_DT, 3) if first_upright_step is not None else -1.0
            ),
            "final_upright_ratio": round(final_upright_ratio, 4),
            "max_torso_height_m": round(float(np.max(traj["root_pos"][:, 2])), 4),
            "final_torso_height_m": round(float(traj["root_pos"][-1, 2]), 4),
            "final_gravity_z": round(float(traj["projected_gravity"][-1, 2]), 4),
            "torque_rms_nm": round(torque_rms, 4),
        }

    return ep_summary, traj, frames


def _write_sample_csv(csv_path: Path, traj: dict[str, np.ndarray]) -> None:
    headers = [
        "time_s",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        "root_x",
        "root_y",
        "root_z",
        "vx_body",
        "vy_body",
        "wz_body",
        "gravity_z",
        "upright",
    ]
    for name in READABLE_JOINT_NAMES:
        headers.append(f"q_{name}")
    for name in READABLE_JOINT_NAMES:
        headers.append(f"target_{name}")

    n = len(traj["time_s"])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n):
            row = [
                f"{traj['time_s'][i]:.4f}",
                f"{traj['command'][i, 0]:.4f}",
                f"{traj['command'][i, 1]:.4f}",
                f"{traj['command'][i, 2]:.4f}",
                f"{traj['root_pos'][i, 0]:.5f}",
                f"{traj['root_pos'][i, 1]:.5f}",
                f"{traj['root_pos'][i, 2]:.5f}",
                f"{traj['root_linvel_body'][i, 0]:.5f}",
                f"{traj['root_linvel_body'][i, 1]:.5f}",
                f"{traj['gyro_body'][i, 2]:.5f}",
                f"{traj['projected_gravity'][i, 2]:.5f}",
                int(traj["upright"][i]),
            ]
            row.extend(f"{v:.5f}" for v in traj["qpos"][i])
            row.extend(f"{v:.5f}" for v in traj["q_target"][i])
            writer.writerow(row)


def _plot_eval_diagnostics(
    plot_path: Path,
    task: str,
    showcase_name: str,
    traj: dict[str, np.ndarray],
) -> None:
    t = traj["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    if task == "walk":
        axes[0].plot(t, traj["root_linvel_body"][:, 0], label="vx actual (m/s)")
        axes[0].plot(t, traj["command"][:, 0], "--", label="vx cmd (m/s)")
        axes[0].plot(t, traj["root_linvel_body"][:, 1], label="vy actual (m/s)")
        axes[0].plot(t, traj["gyro_body"][:, 2], label="wz actual (rad/s)")
        axes[0].set_ylabel("Velocity")
        axes[0].set_title(f"Booster T1 Walk Sim2Sim Evaluation ({showcase_name})")
        axes[0].legend(loc="upper right", ncol=2)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, traj["root_pos"][:, 2], label="torso height z (m)")
        axes[1].plot(t, -traj["projected_gravity"][:, 2], label="uprightness (-g_z)")
        axes[1].axhline(0.64, color="gray", linestyle=":", label="target height")
        axes[1].set_ylabel("Height / Upright")
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(t, traj["qpos"][:, 11], label="L_Hip_Pitch")
        axes[2].plot(t, traj["qpos"][:, 14], label="L_Knee_Pitch")
        axes[2].plot(t, traj["qpos"][:, 17], label="R_Hip_Pitch")
        axes[2].plot(t, traj["qpos"][:, 20], label="R_Knee_Pitch")
        axes[2].set_ylabel("Joint Angle (rad)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right", ncol=2)
        axes[2].grid(True, alpha=0.3)
    else:
        axes[0].plot(t, traj["root_pos"][:, 2], label="torso height z (m)")
        axes[0].axhline(0.64, color="gray", linestyle=":", label="target height")
        axes[0].set_ylabel("Height (m)")
        axes[0].set_title(f"Booster T1 Get-Up Sim2Sim Evaluation ({showcase_name})")
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, traj["projected_gravity"][:, 2], label="projected gravity_z")
        axes[1].axhline(
            UPRIGHT_GRAVITY_Z_THRESHOLD,
            color="green",
            linestyle="--",
            label=f"Apollo upright threshold ({UPRIGHT_GRAVITY_Z_THRESHOLD})",
        )
        axes[1].set_ylabel("Gravity Z")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(t, np.sqrt(np.mean(np.square(traj["torque"]), axis=-1)), label="RMS joint torque (Nm)")
        axes[2].set_ylabel("Torque RMS (Nm)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right")
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)


def plot_training_curves(train_csv: str | Path, output_png: str | Path) -> Path | None:
    """Plot training reward & key diagnostics from `train_metrics.csv`."""
    csv_path = Path(train_csv)
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    steps = np.array([float(r["step"]) for r in rows], dtype=np.float64)
    rewards = np.array([float(r.get("eval/episode_reward", "nan")) for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, rewards, marker="o", linewidth=2, label="eval/episode_reward")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Booster T1 MJX + Brax PPO Training Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out_path = Path(output_png)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def evaluate_onnx_policy(
    *,
    onnx_path: str | Path,
    task: str,
    output_dir: str | Path,
    xml_path: str | Path | None = None,
    episode_steps: int = 250,
    render_video: bool = True,
    video_width: int = 640,
    video_height: int = 480,
    train_metrics_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run full MuJoCo CPU Sim2Sim evaluation and export CSV/NPZ/JSON/PNG/MP4 artifacts."""
    task_l = task.lower()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_xml = _resolve_eval_xml(xml_path)
    model = mujoco.MjModel.from_xml_path(str(resolved_xml))
    controller = OnnxPolicyController(onnx_path, task=task_l)

    renderer: mujoco.Renderer | None = None
    if render_video:
        try:
            renderer = mujoco.Renderer(model, height=video_height, width=video_width)
        except Exception as exc:  # noqa: BLE001
            print(f"[T1-Eval] Warning: offline GL renderer unavailable ({exc}); skipping MP4.")
            renderer = None

    if task_l == "walk":
        scenarios = [
            ("forward_0.6", (0.6, 0.0, 0.0), None),
            ("fast_forward_1.0", (1.0, 0.0, 0.0), None),
            ("backward_-0.4", (-0.4, 0.0, 0.0), None),
            ("strafe_left_0.4", (0.0, 0.4, 0.0), None),
            ("turn_left_0.45", (0.0, 0.0, 0.45), None),
            ("stand_still", (0.0, 0.0, 0.0), None),
            ("forward_with_push", (0.6, 0.0, 0.0), max(20, episode_steps // 3)),
        ]
    elif task_l == "getup":
        scenarios = [
            ("supine_face_up", None, None),
            ("prone_face_down", None, None),
            ("side_left", None, None),
            ("side_right", None, None),
        ]
    else:
        raise ValueError(f"Unsupported task '{task}'")

    episode_rows: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}
    all_video_frames: list[np.ndarray] = []
    showcase_name = scenarios[0][0]
    showcase_traj: dict[str, np.ndarray] | None = None

    try:
        for idx, (name, cmd, push_step) in enumerate(scenarios):
            record_this = renderer is not None and (idx < 3)
            ep_summary, traj, frames = _run_single_episode(
                model,
                controller,
                scenario_name=name,
                num_steps=episode_steps,
                command=cmd,
                push_step=push_step,
                renderer=renderer if record_this else None,
                video_stride=2,
            )
            episode_rows.append(ep_summary)
            for k, arr in traj.items():
                npz_payload[f"{name}__{k}"] = arr
            if showcase_traj is None:
                showcase_traj = traj
            if frames:
                all_video_frames.extend(frames)
    finally:
        if renderer is not None:
            renderer.close()

    # 1. Save eval_episodes.csv
    episodes_csv = out_dir / "eval_episodes.csv"
    with episodes_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)

    # 2. Save rollout_trajectories.npz & rollout_sample.csv
    npz_path = out_dir / "rollout_trajectories.npz"
    np.savez_compressed(npz_path, **npz_payload)

    sample_csv = out_dir / "rollout_sample.csv"
    assert showcase_traj is not None
    _write_sample_csv(sample_csv, showcase_traj)

    # 3. Save diagnostic plots
    eval_plot_path = out_dir / "eval_plots.png"
    _plot_eval_diagnostics(eval_plot_path, task_l, showcase_name, showcase_traj)

    train_csv_candidate = (
        Path(train_metrics_csv)
        if train_metrics_csv is not None
        else Path(onnx_path).parent / "train_metrics.csv"
    )
    train_plot_path = plot_training_curves(train_csv_candidate, out_dir / "train_curves.png")

    # 4. Save MP4 demo video
    video_path: Path | None = None
    if all_video_frames:
        video_path = out_dir / "eval_demo.mp4"
        imageio.mimsave(str(video_path), all_video_frames, fps=25, macro_block_size=1)

    # 5. Save aggregate eval_summary.json
    if task_l == "walk":
        aggregate = {
            "survival_rate": round(float(np.mean([r["survived_full"] for r in episode_rows])), 4),
            "mean_duration_s": round(float(np.mean([r["duration_s"] for r in episode_rows])), 4),
            "mean_lin_vel_rmse_mps": round(float(np.mean([r["lin_vel_rmse_mps"] for r in episode_rows])), 4),
            "mean_ang_vel_rmse_radps": round(float(np.mean([r["ang_vel_rmse_radps"] for r in episode_rows])), 4),
            "mean_torso_height_m": round(float(np.mean([r["mean_torso_height_m"] for r in episode_rows])), 4),
        }
    else:
        aggregate = {
            "success_rate": round(float(np.mean([r["succeeded"] for r in episode_rows])), 4),
            "mean_final_torso_height_m": round(float(np.mean([r["final_torso_height_m"] for r in episode_rows])), 4),
            "mean_final_gravity_z": round(float(np.mean([r["final_gravity_z"] for r in episode_rows])), 4),
        }

    summary = {
        "task": task_l,
        "onnx_path": str(onnx_path),
        "eval_xml_path": str(resolved_xml),
        "contract": controller.contract,
        "aggregate": aggregate,
        "episodes": episode_rows,
        "artifacts": {
            "eval_episodes_csv": str(episodes_csv),
            "rollout_trajectories_npz": str(npz_path),
            "rollout_sample_csv": str(sample_csv),
            "eval_plots_png": str(eval_plot_path),
            "train_curves_png": str(train_plot_path) if train_plot_path else None,
            "eval_demo_mp4": str(video_path) if video_path else None,
        },
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[T1-Eval] Completed {task_l} evaluation -> {summary_path} | aggregate={aggregate}")
    return summary
