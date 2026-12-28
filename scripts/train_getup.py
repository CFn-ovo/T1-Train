#!/usr/bin/env python3
"""Convenience launcher for Booster T1 Get-Up MJX + Brax PPO training."""

from pathlib import Path
import sys

from t1_train.cli import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    extra = sys.argv[1:]
    argv = ["train", "--config", str(root / "configs" / "getup.yaml")]
    if "--output-dir" not in extra:
        argv.extend(["--output-dir", str(root / "runs" / "getup")])
    argv.extend(extra)
    raise SystemExit(main(argv))
