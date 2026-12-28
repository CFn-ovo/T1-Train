#!/usr/bin/env python3
"""Convenience launcher for MuJoCo CPU Sim2Sim ONNX evaluation, plots, and MP4 export."""

import sys

from t1_train.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["eval", *sys.argv[1:]]))
