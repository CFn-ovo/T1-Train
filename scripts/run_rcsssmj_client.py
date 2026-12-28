#!/usr/bin/env python3
"""Convenience launcher for running the Python T1 ONNX agent against RCSSServerMJ."""

import sys

from t1_train.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["client", *sys.argv[1:]]))
