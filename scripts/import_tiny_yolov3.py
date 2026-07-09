#!/usr/bin/env python3
"""Phase-1 real-model chunk: import YOLOv3-tiny (the bring-up target, doc 03) from
ONNX, score the INT8 graph against the onnxruntime float oracle, dump golden vectors,
and print the bytes/frame roofline.

    python3 scripts/import_tiny_yolov3.py            # downloads the model if absent

What it proves: the toolchain maps a *real* detector topology (SAME padding, the
stride-1 maxpool quirk, route/concat, two anchor heads) onto the frozen Graph IR;
the bit-exact golden model reproduces the float ONNX output within rounding (doc 03
§3); and the INT8 pipeline reproduces the float model's *detections* end to end.
Calibration uses real COCO-val images (downloaded; synthetic fallback if offline).
The fidelity number is quantization tracking (float vs INT8 on the same input), not
absolute mAP — that (with COCO labels + QAT) is the next session.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))

MODEL = os.path.join(ROOT, "sw/quant/_models/tiny-yolov3-11.onnx")
URL = ("https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
       "object_detection_segmentation/tiny-yolov3/model/tiny-yolov3-11.onnx")
HEADS = ["convolution_output1", "convolution_output"]      # large(13x13,/32), small(26x26,/16)
SHAPE = (1, 3, 416, 416)
# Standard YOLOv3-tiny COCO anchors, ordered to match HEADS (large head first).
ANCHORS = [[(81, 82), (135, 169), (344, 319)], [(10, 14), (23, 27), (37, 58)]]
STRIDES = [32, 16]
GOLDEN_DIR = os.path.join(ROOT, "dv/golden")
OUT_DIR = os.path.join(ROOT, "build/phase1/tiny_yolov3")


def ensure_model():
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 1_000_000:
        return
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    print(f"downloading {URL}\n  -> {MODEL}")
    urllib.request.urlretrieve(URL, MODEL)
    print(f"  {os.path.getsize(MODEL)/1e6:.1f} MB")


def _calib_inputs(n_calib, rng):
    """(calib_list, held_out_input, source). Real COCO-val images if Pillow + network
    are available, else synthetic [0,1] noise."""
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


def main(n_calib=16, seed=0):
    try:
        import onnx                                          # noqa: F401
        from quant import import_onnx as imp, fidelity
        from argus import compiler, decode
    except ImportError as e:
        print(f"need onnx + onnxruntime: pip install onnx onnxruntime  ({e})")
        return 1
    import onnx

    ensure_model()
    rng = np.random.default_rng(seed)

    # Prefer real COCO-val images (representative activation ranges + the letterbox
    # path the mAP session reuses); fall back to synthetic [0,1] noise if unavailable.
    calib, held, source = _calib_inputs(n_calib, rng)

    print(f"\n[1/5] importing + calibrating ({len(calib)} {source} inputs) ...")
    t0 = time.time()
    graph, im, cal = imp.import_onnx(MODEL, calib, output_tensors=HEADS, input_shape=SHAPE,
                                     name="tiny_yolov3", num_classes=80,
                                     strides=STRIDES, anchors=ANCHORS)
    print(f"      {len(graph.layers)} layers in {time.time()-t0:.1f}s")

    print(f"\n[2/5] fidelity vs onnxruntime float oracle ({source} held-out input) ...")
    model = onnx.load(MODEL)
    x = held
    rows, summary = fidelity.compare(model, im, graph, x)
    print(fidelity.format_report(rows, summary))
    gate_ok = summary["worst_output_cosine"] > 0.99 and summary["worst_output_sqnr_db"] > 20

    print("\n[3/5] dumping golden vectors -> dv/golden/tiny_yolov3/ ...")
    x_int8 = graph.input_qp.quantize(x)
    graph.run(x_int8, dump_dir=GOLDEN_DIR)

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

    # End-to-end: do the INT8 detections match the float model's? (firmware decode+NMS)
    print("\n[5/5] end-to-end detection agreement (decode+NMS reference) ...")
    try:
        from quant import images as _images
        cat = os.path.join(ROOT, "build/coco_cache/000000039769.jpg")   # 2 cats + remotes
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

    print(f"\ngolden+artifacts: dv/golden/tiny_yolov3/, {os.path.relpath(OUT_DIR, ROOT)}/")
    print("GATE:", "PASS" if gate_ok else "REVIEW",
          f"(worst output {summary['worst_output_sqnr_db']:.1f} dB, "
          f"cos {summary['worst_output_cosine']:.4f}; {source} calibration, "
          f"quantization-tracking not mAP)")
    return 0 if gate_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
