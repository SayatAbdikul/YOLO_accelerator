#!/usr/bin/env python3
"""Phase-1 mAP gate (doc 03 §3): absolute COCO mAP for YOLOv3-tiny, float oracle vs
INT8 golden model. The earlier `import_tiny_yolov3.py` proves quantization *tracking*
(float vs INT8 on the same input, ~24 dB); this proves the INT8 graph stays within
~2 mAP points of float on real COCO val data with ground-truth labels — the accuracy
contract the RTL must ultimately honor.

    python3 scripts/eval_map_tiny_yolov3.py [n_eval]      # default 200 images

Float detections come from onnxruntime, INT8 from the bit-exact golden model; both go
through the identical decode/NMS firmware reference and the identical self-implemented
COCO AP (sw/quant/coco_eval.py — no pycocotools). Per-image detections are cached to
build/phase1/tiny_yolov3/map_cache so the (slow) INT8 pass is resumable and the eval
set can be grown without recompute. Calibration uses a COCO-val slice DISJOINT from the
eval set. Needs the annotations (scripts fetch them) + Pillow + onnxruntime.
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
HEADS = ["convolution_output1", "convolution_output"]
SHAPE = (1, 3, 416, 416)
ANCHORS = [[(81, 82), (135, 169), (344, 319)], [(10, 14), (23, 27), (37, 58)]]
STRIDES = [32, 16]
ANN = os.path.join(ROOT, "build/coco_cache/annotations/instances_val2017.json")
IMG_DIR = os.path.join(ROOT, "build/coco_cache")
CACHE_DIR = os.path.join(ROOT, "build/phase1/tiny_yolov3/map_cache")
CONF = 0.01          # low threshold so the PR curve is populated (YOLO val convention)
NMS_IOU = 0.45


def ensure_model():
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 1_000_000:
        return
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    print(f"downloading {URL}\n  -> {MODEL}")
    urllib.request.urlretrieve(URL, MODEL)


def _to_orig(boxes, oh, ow, ce):
    """decode boxes [x1,y1,x2,y2,score,cls] (416 px) -> original-image px, keep score/cls."""
    return [ce.letterbox_inverse(b[:4], oh, ow, SHAPE[2]) + [float(b[4]), int(b[5])]
            for b in boxes]


def main(n_eval=200, n_calib=16, conf=CONF, *, model_path=MODEL, heads=HEADS,
         anchors=ANCHORS, strides=STRIDES, name="tiny_yolov3",
         cache_dir=CACHE_DIR, prepare=ensure_model):
    """Float-vs-INT8 COCO mAP gate. Model-agnostic: pass model/heads/anchors/strides
    (and a `prepare` callable that ensures the ONNX exists) to score any detector —
    YOLOv3-tiny by default, YOLOv4-tiny via scripts/eval_map_yolov4_tiny.py."""
    try:
        import onnx
        from quant import import_onnx as imp, images, coco_eval as ce
        from argus import decode
    except ImportError as e:
        print(f"need onnx + onnxruntime + Pillow  ({e})")
        return 1
    if not os.path.exists(ANN):
        print(f"missing {ANN}\n  fetch: annotations_trainval2017.zip -> instances_val2017.json")
        return 1
    prepare()

    gt, sizes, _ = ce.load_annotations(ANN)
    pool = ce.select_image_ids(gt, n=None)                 # all annotated ids, sorted
    want_eval = pool[:n_eval]
    want_calib = pool[n_eval:n_eval + n_calib]             # disjoint from eval

    print(f"[data] fetching {len(want_eval)} eval + {len(want_calib)} calib COCO-val images ...")
    eval_paths = images.fetch_coco_val(IMG_DIR, n=len(want_eval), ids=want_eval)
    calib_paths = images.fetch_coco_val(IMG_DIR, n=len(want_calib), ids=want_calib)
    pid = lambda p: int(os.path.splitext(os.path.basename(p))[0])
    eval_ids = [pid(p) for p in eval_paths]
    calib = images.load_batch(calib_paths, size=SHAPE[2])
    print(f"       {len(eval_ids)} eval images, {len(calib)} calib images")

    print(f"[1/3] importing + calibrating on {len(calib)} disjoint COCO-val images ...")
    t0 = time.time()
    graph, im, _ = imp.import_onnx(model_path, calib, output_tensors=heads, input_shape=SHAPE,
                                   name=name, num_classes=80,
                                   strides=strides, anchors=anchors)
    model = onnx.load(model_path)
    print(f"      {len(graph.layers)} layers in {time.time()-t0:.1f}s")

    # Build the ORT float session ONCE (run_float would rebuild it per image).
    sess, out_names, extra = imp._ort_session_all_tensors(model, im)
    raw_to_san = dict(im.name_map)
    san_outs = [raw_to_san.get(n, n) for n in out_names]

    def float_heads(x):
        outs = sess.run(out_names, {im.input_raw: x.astype(np.float32), **extra})
        d = {s: v for s, v in zip(san_outs, outs)}
        return [d[h] for h in graph.output_names]

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"dets_conf{conf}.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    print(f"[2/3] detecting on {len(eval_ids)} images (conf={conf}, NMS IoU={NMS_IOU}) ...")
    float_dets, int8_dets = {}, {}
    t_int8, t_float, n_new = 0.0, 0.0, 0
    for k, (iid, p) in enumerate(zip(eval_ids, eval_paths)):
        key = str(iid)
        c = cache.get(key)
        if c and "float" in c and "int8" in c:
            fd, qd = c["float"], c["int8"]
        else:
            x = images.load_image(p, SHAPE[2])
            oh, ow = sizes[iid]
            tf = time.time()
            fheads = float_heads(x)
            t_float += time.time() - tf
            fboxes = decode.detect(fheads, anchors, strides, 80, conf_thresh=conf, iou_thresh=NMS_IOU)
            tq = time.time()
            env = graph.run(graph.input_qp.quantize(x))
            t_int8 += time.time() - tq
            qheads = [env[h][1].dequantize(env[h][0]) for h in graph.output_names]
            qboxes = decode.detect(qheads, anchors, strides, 80, conf_thresh=conf, iou_thresh=NMS_IOU)
            fd, qd = _to_orig(fboxes, oh, ow, ce), _to_orig(qboxes, oh, ow, ce)
            cache[key] = {"float": fd, "int8": qd}
            n_new += 1
            if n_new % 20 == 0:
                json.dump(cache, open(cache_path, "w"))
                print(f"      {k+1}/{len(eval_ids)}  (INT8 {t_int8/n_new:.2f}s/img, "
                      f"float {t_float/n_new:.3f}s/img)")
        float_dets[iid], int8_dets[iid] = fd, qd
    json.dump(cache, open(cache_path, "w"))
    if n_new:
        print(f"      computed {n_new} new (INT8 {t_int8/n_new:.2f}s/img); rest from cache")

    print(f"[3/3] computing COCO mAP over {len(eval_ids)} images ...")
    fr = ce.compute_map(float_dets, gt, eval_ids)
    qr = ce.compute_map(int8_dets, gt, eval_ids)
    d50 = fr["map50"] - qr["map50"]
    d5095 = fr["map5095"] - qr["map5095"]

    print(f"\n  images={fr['n_images']}  GT boxes={fr['n_gt']}  (subset of COCO val2017)")
    print(f"  {'':10}{'float':>10}{'INT8':>10}{'Δ (pts)':>10}")
    print(f"  {'mAP@0.5':10}{fr['map50']*100:>9.2f}%{qr['map50']*100:>9.2f}%{d50*100:>9.2f}")
    print(f"  {'mAP@.5:.95':10}{fr['map5095']*100:>9.2f}%{qr['map5095']*100:>9.2f}%{d5095*100:>9.2f}")

    out = {"n_images": fr["n_images"], "n_gt": fr["n_gt"], "conf": conf,
           "float": {k: fr[k] for k in ("map50", "map5095", "per_iou")},
           "int8": {k: qr[k] for k in ("map50", "map5095", "per_iou")},
           "delta_map50_pts": d50 * 100, "delta_map5095_pts": d5095 * 100}
    json.dump(out, open(os.path.join(cache_dir, "map_result.json"), "w"), indent=2)

    # Gate: INT8 must not drop more than ~2 mAP points vs float (doc 03 §3).
    gate = d50 <= 0.02
    print(f"\nGATE: {'PASS' if gate else 'REVIEW'}  "
          f"(INT8 mAP@0.5 is {d50*100:+.2f} pts vs float; budget ≤2.0 pt drop; "
          f"subset n={fr['n_images']}, PTQ MinMax, conf={conf})")
    print(f"artifacts: {os.path.relpath(cache_dir, ROOT)}/map_result.json")
    return 0 if gate else 2


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    cf = float(sys.argv[2]) if len(sys.argv) > 2 else CONF
    raise SystemExit(main(n_eval=n, conf=cf))
