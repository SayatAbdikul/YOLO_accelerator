#!/usr/bin/env python3
"""Argus-130 performance report — the RTL-grounded cycle model applied to the
real target networks (YOLOv3-tiny, YOLOv4-tiny) and the nano reference.

The traffic side of the model is validated to the flit against cycle-accurate
RTL (sw/tests/test_cycle_model.py vs the instrumented tb_argus_nano). Here we
apply it to the 416x416 real nets — which the RTL stack can now run because
W-axis tiling clears spatial dims > PMAX (§19) and multi-flit ADDR clears the
> 16-bit far addresses of a real device image (§20).

Outputs, per net:
  * external traffic the chip actually moves (weights + haloed input re-reads +
    params + LUTs + descriptors + drains), in words and link flits;
  * the spatial-tiling HALO OVERHEAD (input re-read vs the bare activation);
  * link-bound vs compute-bound time, and the resulting fps at f_core = 50 MHz
    over a sweep of GPIO link clocks;
  * a cross-check against the Phase-1 idealized roofline.

Run:  python3 scripts/perf_report.py
Needs onnx + onnxruntime + the cached models in sw/quant/_models/ (synthetic
calibration — quant *values* don't affect traffic/cycle counts, only topology
and weight sizes do). Falls back to nano-only if onnx is unavailable.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from argus import refnet, compiler                        # noqa: E402
from perf import cycle_model as cm                        # noqa: E402

NETS = [
    ("yolov3-tiny", "sw/quant/_models/tiny-yolov3-11.onnx",
     ["convolution_output1", "convolution_output"], (1, 3, 416, 416)),
    ("yolov4-tiny", "sw/quant/_models/yolov4-tiny-nearest.onnx",
     ["conv2d_17", "conv2d_20"], (1, 3, 416, 416)),
]
LINK_CLOCKS = [10e6, 15e6, 20e6]      # GPIO link flit rates to sweep
F_CORE = 50e6


def _bare_activation_words(g, cm_, shapes):
    """Input words if every layer read its input ONCE with no halo (the roofline
    assumption) — the denominator for the tiling halo-overhead ratio."""
    total = 0
    for L in g.layers:
        for nm in L.inputs:
            _, Ci, Hi, Wi = shapes[nm]
            total += cm.ceil_div(Ci, cm.ARRAY_N) * Hi * Wi
    return total


def _import_net(path, heads, shape):
    from quant import import_onnx as imp
    rng = np.random.default_rng(0)
    calib = [rng.random(shape, dtype=np.float32) for _ in range(2)]
    g, _, _ = imp.import_onnx(os.path.join(ROOT, path), calib,
                              output_tensors=heads, input_shape=shape)
    return g


def _report(name, g, cmpl, shapes):
    r = cm.analyze(g, cmpl, shapes,
                   link=cm.Link(ext_aw=32, len_w=32, f_link_hz=15e6),
                   f_core_hz=F_CORE)
    # halo overhead: actual input fills vs bare single-read activation
    fills = sum(L["rd_words"] for L in r["layers"] if L["op"] != "CONV") \
        + sum(L["rd_words"]
              - cmpl.memmap["weights"][L["name"]]["bytes"] // (cm.DW // 8)
              - cmpl.memmap["params"][L["name"]]["bytes"] // (cm.DW // 8)
              - 256 // (cm.DW // 8)
              for L in r["layers"] if L["op"] == "CONV")
    bare = _bare_activation_words(g, cmpl, shapes)
    halo = fills / bare if bare else 1.0
    wmb = sum(cmpl.memmap["weights"][L.name]["bytes"]
              for L in g.layers if L.name in cmpl.memmap["weights"]) / 1e6

    print(f"\n=== {name} ===")
    print(f"  layers={r['nrec']}  MACs={r['macs']/1e9:.3f} G  "
          f"packed weights={wmb:.2f} MB")
    print(f"  external traffic : read {r['rd_words']:>9,d} w  "
          f"drain {r['wr_words']:>9,d} w  total {r['total_flits']:>11,d} flits "
          f"(EXT_AW=32, {(r['rd_words']+r['wr_words'])*16/1e6:.2f} MB)")
    print(f"  tiling halo      : input re-read {halo:.2f}x the bare activation "
          f"(spatial-tiling overhead the roofline ignores)")
    print(f"  compute          : {r['compute_cyc']/1e6:.2f} M core-cycles "
          f"-> {r['t_compute']*1e3:.1f} ms @ {F_CORE/1e6:.0f} MHz "
          f"(bound {1/r['t_compute']:.2f} fps)")
    print(f"  link @  flits={r['total_flits']/1e6:.2f} M:")
    for fl in LINK_CLOCKS:
        rr = cm.analyze(g, cmpl, shapes,
                        link=cm.Link(ext_aw=32, len_w=32, f_link_hz=fl),
                        f_core_hz=F_CORE)
        print(f"      {fl/1e6:4.0f} MHz GPIO : link {rr['t_link']*1e3:6.1f} ms "
              f"(bound {1/rr['t_link']:4.2f} fps) | "
              f"fps serial {rr['fps_serial']:4.2f}  overlap {rr['fps_overlap']:4.2f}")
    # roofline cross-check
    st = cmpl.stats
    print(f"  roofline (Phase-1): bw {st['fps_bandwidth_bound']}  "
          f"compute {st['fps_compute_bound_50MHz']} fps  "
          f"(idealized: no halo / control / param-fetch / serialization)")
    return r


def main():
    print("Argus-130 RTL-grounded performance model")
    print("  traffic AND latency validated vs tb_argus_nano cyc to <=1.5% on "
          "full nets (see sw/tests/test_cycle_model.py)")
    print(f"  FSM feed ceiling {cm.fsm_flit_ceiling_hz(F_CORE, 8)/1e6:.0f} MHz "
          f"(NF/(NF+2)*{F_CORE/1e6:.0f}MHz) >> GPIO -> firmly link-bound "
          f"(~85-90% of cyc is link transfer, compute ~10%)")

    # nano reference (16x16)
    refnet.INPUT_SHAPE = (1, 3, 16, 16)
    g = refnet.build_quant_graph()
    _report("nano_yolo (16x16, reference)", g, compiler.compile_graph(g),
            compiler.infer_shapes(g))

    try:
        from quant import import_onnx as _imp  # noqa: F401
    except Exception as e:
        print(f"\n[skip real nets: onnx unavailable: {e}]")
        return 0
    for name, path, heads, shape in NETS:
        if not os.path.exists(os.path.join(ROOT, path)):
            print(f"\n[skip {name}: {path} not cached]")
            continue
        g = _import_net(path, heads, shape)
        _report(name, g, compiler.compile_graph(g), compiler.infer_shapes(g))
    return 0


if __name__ == "__main__":
    sys.exit(main())
