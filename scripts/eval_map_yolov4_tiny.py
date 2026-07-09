#!/usr/bin/env python3
"""Phase-1 mAP gate for YOLOv4-tiny (the primary target). Reuses the model-agnostic
eval in eval_map_tiny_yolov3.main with v4-tiny's nearest-upsample ONNX, heads, and
anchors. See scripts/import_yolov4_tiny.py for the bilinear→nearest adaptation
(Argus's architecture commits to nearest upsample) and docs/06 §4b.

    python3 scripts/eval_map_yolov4_tiny.py [n_eval] [conf]   # default 300 images
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # import sibling scripts

from eval_map_tiny_yolov3 import main
from import_yolov4_tiny import MODEL, HEADS, ANCHORS, STRIDES, prepare_model

CACHE_DIR = os.path.join(ROOT, "build/phase1/yolov4_tiny/map_cache")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    cf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    raise SystemExit(main(n_eval=n, conf=cf, model_path=MODEL, heads=HEADS,
                          anchors=ANCHORS, strides=STRIDES, name="yolov4_tiny",
                          cache_dir=CACHE_DIR, prepare=prepare_model))
