#!/usr/bin/env python3
"""Zero-dependency test runner for the Argus golden model.

Discovers and runs every ``test_*`` function in the ``test_*.py`` modules in this
directory. Use this when pytest isn't installed; ``pytest sw/tests`` also works.

    python3 sw/tests/run.py
"""
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))   # sw/  -> import argus
sys.path.insert(0, HERE)                                        # tests/ -> import test_*


def main() -> int:
    modules = sorted(f[:-3] for f in os.listdir(HERE)
                     if f.startswith("test_") and f.endswith(".py"))
    total = passed = 0
    failures = []
    t0 = time.time()
    for modname in modules:
        mod = importlib.import_module(modname)
        tests = sorted(n for n in dir(mod) if n.startswith("test_")
                       and callable(getattr(mod, n)))
        for name in tests:
            total += 1
            try:
                getattr(mod, name)()
                passed += 1
                print(f"  PASS  {modname}.{name}")
            except Exception:                       # noqa: BLE001
                failures.append((modname, name, traceback.format_exc()))
                print(f"  FAIL  {modname}.{name}")
    dt = time.time() - t0
    print(f"\n{passed}/{total} passed in {dt:.2f}s")
    for modname, name, tb in failures:
        print(f"\n===== FAILURE: {modname}.{name} =====\n{tb}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
