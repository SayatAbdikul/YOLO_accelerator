#!/usr/bin/env python3
"""Run the Argus golden-model regression (lint-free, zero external deps).

Delegates to sw/tests/run.py. Use `pytest sw/tests` for the same tests under
pytest. Exit code is non-zero on any failure (suitable for CI).
"""
import os
import runpy
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.argv = [os.path.join(REPO, "sw", "tests", "run.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
