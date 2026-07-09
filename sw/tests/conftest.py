"""Put the `argus` package on sys.path for pytest (sw/ is the parent dir)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
