"""Live headless RCSSServerMJ server + Python T1 ONNX client integration test."""

from __future__ import annotations

from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import jax
import jax.numpy as jp
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import networks as ppo_networks

from t1_train.export_onnx import export_policy_to_onnx
from t1_train.rcsssmj_client import (
    encode_t1_action_frame,
    parse_rcsssmj_perception,
    run_rcsssmj_client,
)
from t1_train.robot_spec import DEFAULT_POS_RAD, GETUP_OBS_DIM, WALK_OBS_DIM


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_dummy_onnx(path: Path, task: str, obs_dim: int, active_dof_mode: str, active_dim: int) -> Path:
    net = ppo_networks.make_ppo_networks(
        observation_size={"state": obs_dim, "privileged_state": obs_dim + 11},
        action_size=active_dim,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32),
        value_hidden_layer_sizes=(32, 32),
        activation=jax.nn.elu,
        policy_obs_key="state",
        value_obs_key="privileged_state",
        distribution_type="normal",
        state_dependent_std=False,
    )
    policy_params = net.policy_network.init(jax.random.PRNGKey(0))
    # Zero out final layer weights so the dummy policy holds the safe default standing pose cleanly
    policy_params["params"]["Dense_0"]["kernel"] = jp.zeros_like(
        policy_params["params"]["Dense_0"]["kernel"]
    )
    policy_params["params"]["Dense_0"]["bias"] = jp.zeros_like(
        policy_params["params"]["Dense_0"]["bias"]
    )
    norm_state = running_statistics.init_state(
        {
            "state": specs.Array((obs_dim,), jp.dtype("float32")),
            "privileged_state": specs.Array((obs_dim + 11,), jp.dtype("float32")),
        }
    )
    export_policy_to_onnx(
        task=task,
        normalizer_params=norm_state,
        policy_params=policy_params,
        output_path=path,
        active_dof_mode=active_dof_mode,
        activation="elu",
        normalize_observations=True,
    )
    return path


def test_perception_parser_and_action_encoder():
    msg = (
        "(time (now 1.24))"
        "(pos (n torso_pos) (p 0.1 -0.2 0.65))"
        "(quat (n torso_quat) (q 1.0 0.0 0.0 0.0))"
        "(GYR (n torso_gyro) (rt 10.0 -5.0 2.0))"
        "(HJ (n q_hj1) (ax 15.0) (vx 30.0))"
        "(HJ (n q_llj4) (ax 22.92) (vx -10.0))"
    )
    frame = parse_rcsssmj_perception(msg)
    assert abs(frame.server_time - 1.24) < 1e-5
    assert frame.joints_seen == 2
    assert abs(frame.q_rad[0] - 0.261799) < 1e-3
    assert abs(frame.q_rad[14] - 0.4) < 1e-2

    encoded = encode_t1_action_frame(DEFAULT_POS_RAD, beam=(-1.0, 0.0, 0.0))
    assert encoded.startswith("(beam -1.0000 0.0000 0.00)(he1 ")
    assert "(lle4 " in encoded and "(rle6 " in encoded
    assert encoded.endswith("(syn)")


def test_live_headless_rcsssmj_walk_and_getup_client(tmp_path: Path):
    walk_onnx = _make_dummy_onnx(tmp_path / "walk.onnx", "walk", WALK_OBS_DIM, "legs12", 12)
    getup_onnx = _make_dummy_onnx(tmp_path / "getup.onnx", "getup", GETUP_OBS_DIM, "body21", 21)

    srv_bin = shutil.which("rcssservermj")
    if srv_bin is None:
        candidate = Path(sys.executable).parent / "rcssservermj"
        assert candidate.exists(), "rcssservermj executable not found in active Python env"
        srv_bin = str(candidate)

    aport = _free_port()
    mport = _free_port()

    proc = subprocess.Popen(
        [
            srv_bin,
            "--host",
            "127.0.0.1",
            "--aport",
            str(aport),
            "--mport",
            str(mport),
            "--sequential",
            "--sync",
            "--no-realtime",
            "--no-render",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        # Wait briefly for TCP listener to open
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"rcssservermj exited early:\n{out}")
            try:
                with socket.create_connection(("127.0.0.1", aport), timeout=0.2):
                    pass
                break
            except OSError:
                time.sleep(0.1)

        log_dir = tmp_path / "rcsssmj_logs"
        summary = run_rcsssmj_client(
            host="127.0.0.1",
            port=aport,
            team_name="T1TrainTest",
            player_no=1,
            walk_onnx=walk_onnx,
            getup_onnx=getup_onnx,
            mode="auto",
            command=(0.5, 0.0, 0.0),
            max_steps=40,
            log_dir=log_dir,
            timeout=10.0,
        )
        assert summary["steps_completed"] == 40
        assert summary["min_joints_seen"] == 23
        assert summary["final_server_time"] >= 0.5
        assert (log_dir / "rcsssmj_telemetry.csv").exists()
        assert (log_dir / "rcsssmj_summary.json").exists()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
