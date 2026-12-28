"""End-to-end smoke tests: Brax PPO training, resume, static ONNX export, and MuJoCo CPU eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from t1_train.eval import evaluate_onnx_policy
from t1_train.export_onnx import export_checkpoint_file
from t1_train.training.train import train_task

ROOT = Path(__file__).resolve().parents[1]


def test_walk_smoke_train_resume_export_and_eval(tmp_path: Path):
    run_dir = tmp_path / "walk_run"

    # 1. Smoke train Walk (legs12 -> static [1, 78] -> [1, 23] ONNX)
    summary = train_task(
        ROOT / "configs" / "walk.yaml",
        output_dir=run_dir,
        smoke_test=True,
    )
    onnx_path = Path(summary["onnx_path"])
    apollo_onnx = Path(summary["apollo_dropin_onnx_path"])
    assert onnx_path.exists()
    assert apollo_onnx.exists()
    assert Path(summary["metrics_csv"]).exists()
    assert summary["ort_verification"]["apollo_compatible"] is True
    assert summary["ort_verification"]["input_shape"] == [1, 78]
    assert summary["ort_verification"]["output_shape"] == [1, 23]
    assert summary["ort_verification"]["max_abs_diff_vs_reference"] < 1e-4

    # Verify legs12 zero-padding on head + arms + waist [0:11] inside exported ONNX
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_obs = np.random.default_rng(7).normal(0.0, 0.5, size=(1, 78)).astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: sample_obs})[0]
    assert y.shape == (1, 23)
    np.testing.assert_allclose(y[0, :11], 0.0, atol=1e-7)

    # 2. Verify auto-resume & standalone checkpoint export
    resumed = train_task(
        ROOT / "configs" / "walk.yaml",
        output_dir=run_dir,
        smoke_test=True,
        auto_resume=True,
    )
    assert Path(resumed["final_checkpoint"]).exists()
    reexported = tmp_path / "reexported_walk.onnx"
    meta = export_checkpoint_file(resumed["final_checkpoint"], reexported)
    assert meta["ort_verification"]["input_shape"] == [1, 78]
    assert meta["ort_verification"]["output_shape"] == [1, 23]

    # 3. Run MuJoCo CPU Sim2Sim evaluation + CSV/NPZ/plots/MP4
    eval_dir = run_dir / "eval"
    eval_summary = evaluate_onnx_policy(
        onnx_path=onnx_path,
        task="walk",
        output_dir=eval_dir,
        episode_steps=30,
        render_video=True,
        video_width=320,
        video_height=240,
    )
    artifacts = eval_summary["artifacts"]
    assert Path(artifacts["eval_episodes_csv"]).exists()
    assert Path(artifacts["rollout_trajectories_npz"]).exists()
    assert Path(artifacts["rollout_sample_csv"]).exists()
    assert Path(artifacts["eval_plots_png"]).exists()
    assert Path(artifacts["train_curves_png"]).exists()
    assert artifacts["eval_demo_mp4"] is not None
    assert Path(artifacts["eval_demo_mp4"]).stat().st_size > 1000

    npz = np.load(artifacts["rollout_trajectories_npz"])
    assert "forward_0.6__qpos" in npz
    assert npz["forward_0.6__qpos"].shape[1] == 23


def test_getup_smoke_train_export_and_eval(tmp_path: Path):
    run_dir = tmp_path / "getup_run"

    summary = train_task(
        ROOT / "configs" / "getup.yaml",
        output_dir=run_dir,
        smoke_test=True,
    )
    onnx_path = Path(summary["onnx_path"])
    assert onnx_path.exists()
    assert Path(summary["apollo_dropin_onnx_path"]).exists()
    assert summary["ort_verification"]["input_shape"] == [1, 75]
    assert summary["ort_verification"]["output_shape"] == [1, 23]
    assert summary["ort_verification"]["max_abs_diff_vs_reference"] < 1e-4

    # Verify body21 zero-padding on head [0:2] inside exported ONNX
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_obs = np.random.default_rng(9).normal(0.0, 0.5, size=(1, 75)).astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: sample_obs})[0]
    assert y.shape == (1, 23)
    np.testing.assert_allclose(y[0, :2], 0.0, atol=1e-7)

    eval_dir = run_dir / "eval"
    eval_summary = evaluate_onnx_policy(
        onnx_path=onnx_path,
        task="getup",
        output_dir=eval_dir,
        episode_steps=30,
        render_video=True,
        video_width=320,
        video_height=240,
    )
    artifacts = eval_summary["artifacts"]
    assert Path(artifacts["eval_episodes_csv"]).exists()
    assert Path(artifacts["rollout_trajectories_npz"]).exists()
    assert Path(artifacts["rollout_sample_csv"]).exists()
    assert Path(artifacts["eval_plots_png"]).exists()
    assert artifacts["eval_demo_mp4"] is not None
    assert Path(artifacts["eval_demo_mp4"]).stat().st_size > 1000
    assert json.loads((eval_dir / "eval_summary.json").read_text())["task"] == "getup"
