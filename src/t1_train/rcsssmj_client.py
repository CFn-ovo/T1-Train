"""Minimal Python RCSSServerMJ TCP client for testing Booster T1 Walk + Get-Up ONNX policies.

Implements the exact RCSSServerMJ 0.2.x wire protocol:
- 4-byte unsigned big-endian length-prefixed UTF-8 S-expressions (TCP_NODELAY)
- Init handshake: `(init T1 <team_name> <player_no>)`
- Parses `(time ...)`, `(quat ...)`, `(pos ...)`, `(GYR ...)`, and `(HJ ...)` perceptions
- Encodes 23 joint motor commands `(<actuator> <q_deg> 0 <kp> <kd> 0)` + `(syn)`
- Mirrors ApolloCodebase's MotionManager state machine: switches to Get-Up when
  `gravity_body.z > -0.60` and returns to Walk once upright (`gravity_body.z < -0.85`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import socket
import struct
from typing import Any, Sequence

import numpy as np

from t1_train.eval import OnnxPolicyController, _quat_rotate_inv_np
from t1_train.robot_spec import (
    ACTUATOR_NAMES,
    DEFAULT_POS_RAD,
    FALLEN_GRAVITY_Z_THRESHOLD,
    JOINT_KD,
    JOINT_KP,
    NUM_JOINTS,
    SENSOR_POS_TO_INDEX,
    UPRIGHT_GRAVITY_Z_THRESHOLD,
)

_NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_RE_TIME = re.compile(rf"\(time\s*\(now\s+({_NUM})\)\)")
_RE_QUAT = re.compile(
    rf"\(quat\s*\(n\s+[^\s)]+\)\s*\(q\s+({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\)\)"
)
_RE_POS = re.compile(
    rf"\(pos\s*\(n\s+[^\s)]+\)\s*\(p\s+({_NUM})\s+({_NUM})\s+({_NUM})\)\)"
)
_RE_GYR = re.compile(
    rf"\(GYR\s*\(n\s+[^\s)]+\)\s*\(rt\s+({_NUM})\s+({_NUM})\s+({_NUM})\)\)"
)
_RE_HJ = re.compile(
    rf"\(HJ\s*\(n\s+([^\s)]+)\)\s*\(ax\s+({_NUM})\)(?:\s*\(vx\s+({_NUM})\))?\)"
)


@dataclass
class PerceptionFrame:
    """Parsed sensor packet from one RCSSServerMJ simulation cycle."""

    server_time: float = 0.0
    pos_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    quat_wxyz: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    gyro_rad_s: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    q_rad: np.ndarray = field(default_factory=lambda: DEFAULT_POS_RAD.copy())
    dq_rad_s: np.ndarray = field(default_factory=lambda: np.zeros(NUM_JOINTS, dtype=np.float32))
    joints_seen: int = 0


def parse_rcsssmj_perception(raw_message: str) -> PerceptionFrame:
    """Parse one S-expression perception frame received from RCSSServerMJ."""
    frame = PerceptionFrame()

    m_time = _RE_TIME.search(raw_message)
    if m_time:
        frame.server_time = float(m_time.group(1))

    m_quat = _RE_QUAT.search(raw_message)
    if m_quat:
        frame.quat_wxyz = np.array(
            [float(m_quat.group(i)) for i in range(1, 5)],
            dtype=np.float32,
        )

    m_pos = _RE_POS.search(raw_message)
    if m_pos:
        frame.pos_m = np.array(
            [float(m_pos.group(i)) for i in range(1, 4)],
            dtype=np.float32,
        )

    m_gyr = _RE_GYR.search(raw_message)
    if m_gyr:
        # RCSSServerMJ reports GYR in deg/s -> convert to rad/s matching ApolloCodebase
        frame.gyro_rad_s = np.radians(
            np.array([float(m_gyr.group(i)) for i in range(1, 4)], dtype=np.float32)
        ).astype(np.float32)

    seen = 0
    for m_hj in _RE_HJ.finditer(raw_message):
        sensor_name = m_hj.group(1)
        idx = SENSOR_POS_TO_INDEX.get(sensor_name)
        if idx is None:
            continue
        frame.q_rad[idx] = math.radians(float(m_hj.group(2)))
        if m_hj.group(3) is not None:
            frame.dq_rad_s[idx] = math.radians(float(m_hj.group(3)))
        seen += 1
    frame.joints_seen = seen
    return frame


def encode_t1_action_frame(
    q_targets_rad: Sequence[float] | np.ndarray,
    *,
    beam: tuple[float, float, float] | None = None,
) -> str:
    """Encode 23 joint targets (radians) into RCSSServerMJ S-expression with `(syn)`."""
    if len(q_targets_rad) != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} joint targets, got {len(q_targets_rad)}")

    parts: list[str] = []
    if beam is not None:
        parts.append(f"(beam {beam[0]:.4f} {beam[1]:.4f} {beam[2]:.2f})")

    for i in range(NUM_JOINTS):
        q_deg = math.degrees(float(q_targets_rad[i]))
        parts.append(
            f"({ACTUATOR_NAMES[i]} {q_deg:.4f} 0 {JOINT_KP[i]:.2f} {JOINT_KD[i]:.2f} 0)"
        )
    parts.append("(syn)")
    return "".join(parts)


class TcpLpmSocket:
    """4-byte big-endian length-prefixed TCP socket matching RCSSServerMJ."""

    def __init__(self, host: str = "127.0.0.1", port: int = 60000, timeout: float = 10.0):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        self._sock = sock

    def send_str(self, msg: str) -> None:
        assert self._sock is not None
        payload = msg.encode("utf-8")
        self._sock.sendall(struct.pack("!I", len(payload)) + payload)

    def recv_str(self) -> str:
        assert self._sock is not None
        header = self._recv_exact(4)
        (size,) = struct.unpack("!I", header)
        if size == 0:
            return ""
        return self._recv_exact(size).decode("utf-8", errors="replace")

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            chunk = self._sock.recv(remaining)
            if not chunk:
                raise ConnectionError("RCSSServerMJ closed connection unexpectedly")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._sock.close()
            self._sock = None

    def __enter__(self) -> "TcpLpmSocket":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def run_rcsssmj_client(
    *,
    host: str = "127.0.0.1",
    port: int = 60000,
    team_name: str = "T1Train",
    player_no: int = 1,
    walk_onnx: str | Path | None = None,
    getup_onnx: str | Path | None = None,
    mode: str = "auto",
    command: Sequence[float] = (0.5, 0.0, 0.0),
    max_steps: int = 250,
    beam_pose: tuple[float, float, float] | None = (-2.0, 0.0, 0.0),
    log_dir: str | Path | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Connect to a live RCSSServerMJ instance and step Booster T1 ONNX policies."""
    mode_l = mode.lower()
    if mode_l not in ("auto", "walk", "getup"):
        raise ValueError(f"Unsupported client mode '{mode}'. Expected auto|walk|getup.")

    walk_ctrl = OnnxPolicyController(walk_onnx, task="walk") if walk_onnx is not None else None
    getup_ctrl = OnnxPolicyController(getup_onnx, task="getup") if getup_onnx is not None else None
    if mode_l == "walk" and walk_ctrl is None:
        raise ValueError("--walk-onnx is required when mode='walk'")
    if mode_l == "getup" and getup_ctrl is None:
        raise ValueError("--getup-onnx is required when mode='getup'")
    if mode_l == "auto" and walk_ctrl is None and getup_ctrl is None:
        raise ValueError("Provide at least one of --walk-onnx or --getup-onnx")

    cmd_vec = np.asarray(command, dtype=np.float32)
    active_state = "getup" if mode_l == "getup" else "walk"
    prev_state = ""

    telemetry: list[dict[str, Any]] = []
    joints_seen_min = NUM_JOINTS

    with TcpLpmSocket(host=host, port=port, timeout=timeout) as sock:
        init_msg = f"(init T1 {team_name} {int(player_no)})"
        sock.send_str(init_msg)

        for step_idx in range(max_steps):
            raw = sock.recv_str()
            frame = parse_rcsssmj_perception(raw)
            joints_seen_min = min(joints_seen_min, frame.joints_seen)

            grav_body = _quat_rotate_inv_np(
                frame.quat_wxyz.astype(np.float64), np.array([0.0, 0.0, -1.0], dtype=np.float64)
            )
            gz = float(grav_body[2])

            if mode_l == "auto":
                if active_state != "getup" and getup_ctrl is not None and gz > FALLEN_GRAVITY_Z_THRESHOLD:
                    active_state = "getup"
                elif active_state == "getup" and walk_ctrl is not None and gz < UPRIGHT_GRAVITY_Z_THRESHOLD:
                    active_state = "walk"
                elif walk_ctrl is None:
                    active_state = "getup"

            if active_state != prev_state:
                if walk_ctrl is not None:
                    walk_ctrl.reset()
                if getup_ctrl is not None:
                    getup_ctrl.reset()
                prev_state = active_state

            if active_state == "getup" and getup_ctrl is not None:
                _, _, q_targets = getup_ctrl.step(
                    gyro_rad_s=frame.gyro_rad_s,
                    quat_wxyz=frame.quat_wxyz,
                    q_rad=frame.q_rad,
                    dq_rad_s=frame.dq_rad_s,
                )
            elif walk_ctrl is not None:
                _, _, q_targets = walk_ctrl.step(
                    gyro_rad_s=frame.gyro_rad_s,
                    quat_wxyz=frame.quat_wxyz,
                    q_rad=frame.q_rad,
                    dq_rad_s=frame.dq_rad_s,
                    command=cmd_vec,
                )
            else:
                q_targets = DEFAULT_POS_RAD

            action_msg = encode_t1_action_frame(
                q_targets,
                beam=beam_pose if step_idx == 0 else None,
            )
            sock.send_str(action_msg)

            telemetry.append(
                {
                    "step": step_idx,
                    "server_time": round(frame.server_time, 4),
                    "active_policy": active_state,
                    "pos_x": round(float(frame.pos_m[0]), 4),
                    "pos_y": round(float(frame.pos_m[1]), 4),
                    "pos_z": round(float(frame.pos_m[2]), 4),
                    "gravity_z": round(gz, 4),
                    "joints_seen": frame.joints_seen,
                }
            )

    summary = {
        "host": host,
        "port": port,
        "team_name": team_name,
        "player_no": player_no,
        "mode": mode_l,
        "steps_completed": len(telemetry),
        "min_joints_seen": joints_seen_min,
        "final_server_time": telemetry[-1]["server_time"] if telemetry else 0.0,
        "final_pos_m": (
            [telemetry[-1]["pos_x"], telemetry[-1]["pos_y"], telemetry[-1]["pos_z"]]
            if telemetry
            else [0.0, 0.0, 0.0]
        ),
        "final_gravity_z": telemetry[-1]["gravity_z"] if telemetry else 0.0,
        "policy_counts": {
            "walk": sum(1 for r in telemetry if r["active_policy"] == "walk"),
            "getup": sum(1 for r in telemetry if r["active_policy"] == "getup"),
        },
    }

    if log_dir is not None:
        out = Path(log_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "rcsssmj_telemetry.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(telemetry[0].keys()))
            writer.writeheader()
            writer.writerows(telemetry)
        (out / "rcsssmj_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
