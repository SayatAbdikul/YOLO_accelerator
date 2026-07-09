#!/usr/bin/env python3
"""Phase-1 primary target: import YOLOv4-tiny from ONNX, score the INT8 graph against
the onnxruntime float oracle, dump golden vectors, print the roofline, and check
end-to-end detection agreement.

    python3 scripts/import_yolov4_tiny.py            # downloads + adapts the model if absent

What it proves beyond YOLOv3-tiny: the toolchain maps the **CSP route-group** (a
channel `Slice` — new op this session, OP.SLICE) and the **stride-2 SAME stem convs**
(asymmetric pad, descriptor-v0.1 item) onto the frozen Graph IR, and the bit-exact
golden model reproduces the float ONNX within rounding.

Upsample note: the readily-available clean export (Kalray, HF) uses *bilinear* Resize,
but Argus's architecture commits to **nearest** upsample (decision: index-replication,
no interpolation datapath) — as canonical Darknet YOLOv4-tiny does. So we adapt the one
Resize node to nearest (asymmetric/floor == np.repeat 2×) and validate v4-tiny *as it
runs on Argus*. The float oracle runs the same adapted model, so fidelity/mAP deltas are
clean. See docs/06 §4b.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))

SRC_MODEL = os.path.join(ROOT, "sw/quant/_models/yolov4-tiny.onnx")
MODEL = os.path.join(ROOT, "sw/quant/_models/yolov4-tiny-nearest.onnx")
URL = "https://huggingface.co/Kalray/yolov4-tiny/resolve/main/yolov4-tiny.onnx"
HEADS = ["conv2d_17", "conv2d_20"]                 # large(13x13,/32), small(26x26,/16)
SHAPE = (1, 3, 416, 416)
# Standard YOLOv4-tiny COCO anchors. 13×13 head uses mask 3,4,5; 26×26 uses mask 1,2,3.
ANCHORS = [[(81, 82), (135, 169), (344, 319)], [(23, 27), (37, 58), (81, 82)]]
STRIDES = [32, 16]
GOLDEN_DIR = os.path.join(ROOT, "dv/golden")
OUT_DIR = os.path.join(ROOT, "build/phase1/yolov4_tiny")


def prepare_model():
    """Download the Kalray export if absent and write the nearest-upsample variant."""
    if not (os.path.exists(SRC_MODEL) and os.path.getsize(SRC_MODEL) > 1_000_000):
        os.makedirs(os.path.dirname(SRC_MODEL), exist_ok=True)
        print(f"downloading {URL}\n  -> {SRC_MODEL}")
        urllib.request.urlretrieve(URL, SRC_MODEL)
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 1_000_000:
        return
    import onnx
    m = onnx.load(SRC_MODEL)
    n_patched = 0
    for n in m.graph.node:
        if n.op_type == "Resize":
            for a in n.attribute:
                if a.name == "mode":
                    a.s = b"nearest"
                if a.name == "coordinate_transformation_mode":
                    a.s = b"asymmetric"          # == index replication for integer 2x
                if a.name == "nearest_mode":
                    a.s = b"floor"
            n_patched += 1
    onnx.save(m, MODEL)
    print(f"adapted {n_patched} Resize node(s) bilinear→nearest -> {os.path.basename(MODEL)}")


def _calib_inputs(n_calib, rng):
    try:
        from quant import images
        paths = images.fetch_coco_val(os.path.join(ROOT, "build/coco_cache"), n=n_calib + 2)
        batch = images.load_batch(paths, size=SHAPE[2])
        if len(batch) >= 8:
            return batch[:n_calib], batch[min(n_calib, len(batch) - 1)], "COCO-val"
    except Exception as e:
        print(f"      (real images unavailable: {e}; using synthetic)")
    syn = [rng.random(SHAPE, dtype=np.float32) for _ in range(n_calib + 1)]
    return syn[:n_calib], syn[n_calib], "synthetic"


def main(n_calib=24, seed=0):
    try:
        import onnx                                          # noqa: F401
        from quant import import_onnx as imp, fidelity
        from argus import compiler, decode
    except ImportError as e:
        print(f"need onnx + onnxruntime: pip install onnx onnxruntime  ({e})")
        return 1
    import onnx

    prepare_model()
    rng = np.random.default_rng(seed)
    calib, held, source = _calib_inputs(n_calib, rng)

    print(f"\n[1/5] importing + calibrating ({len(calib)} {source} inputs) ...")
    t0 = time.time()
    graph, im, cal = imp.import_onnx(MODEL, calib, output_tensors=HEADS, input_shape=SHAPE,
                                     name="yolov4_tiny", num_classes=80,
                                     strides=STRIDES, anchors=ANCHORS)
    ops = sorted({L.op for L in graph.layers})
    print(f"      {len(graph.layers)} layers in {time.time()-t0:.1f}s; ops {ops}")
    print(f"      CSP route-groups (SLICE): {sum(1 for L in graph.layers if L.op=='SLICE')}")

    print(f"\n[2/5] fidelity vs onnxruntime float oracle ({source} held-out input) ...")
    model = onnx.load(MODEL)
    rows, summary = fidelity.compare(model, im, graph, held)
    print(fidelity.format_report(rows, summary))
    gate_ok = summary["worst_output_cosine"] > 0.99

    print("\n[3/5] dumping golden vectors -> dv/golden/yolov4_tiny/ ...")
    graph.run(graph.input_qp.quantize(held), dump_dir=GOLDEN_DIR)

    print("\n[4/5] compiling -> roofline ...")
    cm = compiler.compile_graph(graph)
    s = cm.stats
    os.makedirs(OUT_DIR, exist_ok=True)
    cm.write(OUT_DIR)
    with open(os.path.join(OUT_DIR, "fidelity.json"), "w") as f:
        json.dump({"layers": rows, "summary": summary}, f, indent=2)
    print(f"      MACs/frame      : {s['macs']/1e9:.2f} G")
    print(f"      weight bytes    : {s['weight_bytes']/1e6:.2f} MB (crosses link once/frame, WS)")
    print(f"      frame bytes     : {s['frame_bytes']/1e6:.2f} MB")
    print(f"      fps @40/80 MB/s : {s['fps_bandwidth_bound']}")
    print(f"      fps compute@50M : {s['fps_compute_bound_50MHz']}")
    if s.get("asym_pad_layers_need_v0_1"):
        print(f"      NOTE descriptor v0.1 item: SAME/asymmetric pad on {s['asym_pad_layers_need_v0_1']}")

    print("\n[5/5] end-to-end detection agreement (decode+NMS reference) ...")
    try:
        from quant import images as _images
        cat = os.path.join(ROOT, "build/coco_cache/000000039769.jpg")
        dimg = _images.load_image(cat, SHAPE[2]) if os.path.exists(cat) else held
        fh = fidelity.run_float(model, im, dimg)
        env = graph.run(graph.input_qp.quantize(dimg))
        fheads = [fh[h] for h in graph.output_names]
        qheads = [env[h][1].dequantize(env[h][0]) for h in graph.output_names]
        fdet = decode.detect(fheads, ANCHORS, STRIDES, 80, conf_thresh=0.3)
        qdet = decode.detect(qheads, ANCHORS, STRIDES, 80, conf_thresh=0.3)
        matched = sum(1 for fd in fdet if max((decode.iou(fd, qd) for qd in qdet
                      if int(qd[5]) == int(fd[5])), default=0.0) > 0.5)
        print(f"      float {len(fdet)} det, INT8 {len(qdet)} det; "
              f"{matched}/{len(fdet)} float detections reproduced by INT8 (class + IoU>0.5)")
    except Exception as e:
        print(f"      (skipped: {e})")

    print(f"\ngolden+artifacts: dv/golden/yolov4_tiny/, {os.path.relpath(OUT_DIR, ROOT)}/")
    print("GATE:", "PASS" if gate_ok else "REVIEW",
          f"(worst output {summary['worst_output_sqnr_db']:.1f} dB, "
          f"cos {summary['worst_output_cosine']:.4f}; {source} calibration, "
          f"quantization-tracking not mAP)")
    return 0 if gate_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
