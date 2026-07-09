#!/usr/bin/env python3
"""Phase-1 end-to-end pipeline driver.

Builds the synthetic nano-YOLO, runs the bit-exact golden model (dumping per-layer
golden vectors for Phase-2 RTL co-sim), compiles it to descriptors + packed
weights, and reports the roofline. This is the artifact-producing entry point;
`scripts/run_tests.py` is the verification entry point.

    python3 scripts/run_phase1.py
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "sw"))

import numpy as np
from argus import refnet, compiler, decode


def main() -> int:
    golden_dir = os.path.join(REPO, "dv", "golden")
    build_dir = os.path.join(REPO, "build", "phase1")

    print("== Argus-130 Phase 1 — build / quantize / golden / compile ==\n")
    g = refnet.build_quant_graph()
    ops_used = sorted({L.op for L in g.layers})
    print(f"nano-YOLO: {len(g.layers)} layers, ops={ops_used}")
    print(f"  input {g.input_shape}  heads={g.output_names}  classes={g.num_classes}\n")

    x = g.input_qp.quantize(refnet.sample_input())
    env = g.run(x, dump_dir=golden_dir)
    print(f"golden model ran; per-layer vectors dumped to {os.path.relpath(golden_dir, REPO)}/")
    for o in g.output_names:
        arr, qp = env[o]
        print(f"  head {o:7s} {tuple(arr.shape)} int8[{arr.min()},{arr.max()}] "
              f"scale={float(qp.scale):.4g} zp={int(qp.zero_point)}")

    cm = compiler.compile_graph(g)
    info = cm.write(build_dir)
    s = cm.stats
    print(f"\ncompiled -> {os.path.relpath(build_dir, REPO)}/  "
          f"({len(cm.descriptors)} descriptors, {len(cm.weight_blob)} weight bytes)")
    print(f"  MACs/frame      : {s['macs']:,}")
    print(f"  bytes/frame     : {s['frame_bytes']:,} "
          f"(weights {s['weight_bytes']:,} + in {s['input_bytes']:,} + out {s['output_bytes']:,})")
    print(f"  roofline fps    : {s['fps_bandwidth_bound']}  "
          f"compute-bound@50MHz {s['fps_compute_bound_50MHz']}")

    heads = [env[o][1].dequantize(env[o][0]) for o in g.output_names]
    dets = decode.detect(heads, g.anchors, g.strides, g.num_classes, conf_thresh=0.3)
    print(f"\nfirmware decode+NMS: {len(dets)} detections (synthetic weights -> sanity only)")
    print("\nPhase-1 pipeline OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
