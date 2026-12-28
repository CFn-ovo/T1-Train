"""Unified CLI entrypoint for Booster T1 MJX training, ONNX export, evaluation, and RCSSServerMJ client."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="t1-train",
        description="Booster T1 MJX + Brax PPO Walk/Get-Up training and RCSSServerMJ deployment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # build-assets
    p_assets = sub.add_parser("build-assets", help="Regenerate CPU and MJX T1 scene XMLs")
    p_assets.add_argument("--asset-dir", type=Path, default=None, help="Path to assets/t1 directory")

    # train
    p_train = sub.add_parser("train", help="Train Walk or Get-Up policy with Brax Asymmetric PPO")
    p_train.add_argument("--config", type=Path, required=True, help="YAML config (configs/walk.yaml or configs/getup.yaml)")
    p_train.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints, ONNX, CSV, and TensorBoard")
    p_train.add_argument("--preset", type=str, default="auto", choices=["auto", "a100", "l4", "t4", "cpu", "smoke_test"])
    p_train.add_argument("--smoke-test", action="store_true", help="Run tiny fast end-to-end smoke test")
    p_train.add_argument("--resume", type=Path, default=None, help="Explicit checkpoint .pkl path to resume from")
    p_train.add_argument("--auto-resume", action="store_true", help="Resume from output_dir/checkpoints/latest_checkpoint.pkl if present")
    p_train.add_argument("--active-dof-mode", type=str, default=None, choices=["legs12", "body21", "all23"])
    p_train.add_argument("--num-timesteps", type=int, default=None, help="Override total training environment steps")
    p_train.add_argument("--num-envs", type=int, default=None, help="Override parallel MJX environment count")
    p_train.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    p_train.add_argument("--disable-dr", action="store_true", help="Disable domain randomization")

    # export
    p_exp = sub.add_parser("export", help="Export a saved .pkl checkpoint to static ApolloCodebase ONNX")
    p_exp.add_argument("--checkpoint", type=Path, required=True, help="Input .pkl checkpoint")
    p_exp.add_argument("--output", type=Path, required=True, help="Output .onnx path")

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate exported ONNX policy in standard MuJoCo CPU (Sim2Sim)")
    p_eval.add_argument("--task", type=str, required=True, choices=["walk", "getup"])
    p_eval.add_argument("--onnx", type=Path, required=True, help="Path to policy.onnx")
    p_eval.add_argument("--output-dir", type=Path, required=True, help="Directory for CSV, NPZ, plots, and MP4")
    p_eval.add_argument("--xml-path", type=Path, default=None, help="Optional MuJoCo CPU scene XML")
    p_eval.add_argument("--episode-steps", type=int, default=250, help="Control steps (50 Hz) per eval scenario")
    p_eval.add_argument("--no-video", action="store_true", help="Skip MP4 video rendering")
    p_eval.add_argument("--train-csv", type=Path, default=None, help="Optional train_metrics.csv to plot training curves")

    # client
    p_cli = sub.add_parser("client", help="Run Python T1 ONNX test client against a live RCSSServerMJ server")
    p_cli.add_argument("--host", type=str, default="127.0.0.1")
    p_cli.add_argument("--port", type=int, default=60000)
    p_cli.add_argument("--team", type=str, default="T1Train")
    p_cli.add_argument("--player-no", type=int, default=1)
    p_cli.add_argument("--walk-onnx", type=Path, default=None)
    p_cli.add_argument("--getup-onnx", type=Path, default=None)
    p_cli.add_argument("--mode", type=str, default="auto", choices=["auto", "walk", "getup"])
    p_cli.add_argument("--vx", type=float, default=0.5)
    p_cli.add_argument("--vy", type=float, default=0.0)
    p_cli.add_argument("--wz", type=float, default=0.0)
    p_cli.add_argument("--max-steps", type=int, default=250)
    p_cli.add_argument("--log-dir", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-assets":
        from t1_train.assets_builder import build_t1_scene_xmls

        cpu_xml, mjx_xml = build_t1_scene_xmls(args.asset_dir)
        print(json.dumps({"cpu_xml": str(cpu_xml), "mjx_xml": str(mjx_xml)}, indent=2))
        return 0

    if args.command == "train":
        from t1_train.training.train import train_task

        overrides = {
            "active_dof_mode": args.active_dof_mode,
            "num_timesteps": args.num_timesteps,
            "num_envs": args.num_envs,
            "seed": args.seed,
            "disable_dr": args.disable_dr,
        }
        summary = train_task(
            args.config,
            output_dir=args.output_dir,
            preset=args.preset,
            smoke_test=args.smoke_test,
            resume_path=args.resume,
            auto_resume=args.auto_resume,
            overrides=overrides,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "export":
        from t1_train.export_onnx import export_checkpoint_file

        meta = export_checkpoint_file(args.checkpoint, args.output)
        print(json.dumps(meta["ort_verification"], indent=2))
        return 0

    if args.command == "eval":
        from t1_train.eval import evaluate_onnx_policy

        summary = evaluate_onnx_policy(
            onnx_path=args.onnx,
            task=args.task,
            output_dir=args.output_dir,
            xml_path=args.xml_path,
            episode_steps=args.episode_steps,
            render_video=not args.no_video,
            train_metrics_csv=args.train_csv,
        )
        print(json.dumps(summary["aggregate"], indent=2))
        return 0

    if args.command == "client":
        from t1_train.rcsssmj_client import run_rcsssmj_client

        summary = run_rcsssmj_client(
            host=args.host,
            port=args.port,
            team_name=args.team,
            player_no=args.player_no,
            walk_onnx=args.walk_onnx,
            getup_onnx=args.getup_onnx,
            mode=args.mode,
            command=(args.vx, args.vy, args.wz),
            max_steps=args.max_steps,
            log_dir=args.log_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
