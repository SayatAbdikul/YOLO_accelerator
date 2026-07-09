# `sw/quant` — ONNX import & float-vs-INT8 fidelity

INT8 PTQ (per-channel symmetric weights, per-tensor asymmetric activations;
TFLite/gemmlowp scheme, decision D4) plus the ONNX front-end. The numeric core lives
in the numpy-only `argus` package; the ONNX pieces here depend on `onnx` +
`onnxruntime` (`pip install onnx onnxruntime`).

- `argus.quant` — `QParams`, per-channel weight quant, conv effective multiplier,
  input-zero-point→bias fold.
- `argus.calibrate` — `choose_qparams`, MinMax / Percentile calibrators.
- `quant.import_onnx` — walks an ONNX graph in the Tier-1 op set (Conv 1×1/3×3,
  BatchNorm-fold, LeakyReLU/ReLU/ReLU6 fusion, MaxPool, nearest Resize/Upsample 2×,
  Concat/route, Add), honors `auto_pad=SAME_*`, and emits the Graph IR. onnxruntime
  supplies the per-tensor PTQ calibration ranges and is the reference the INT8 graph is
  scored against. `output_tensors=[...]` truncates at the raw head convs (decode/NMS is
  firmware, doc 03 §2); the decode tail and its extra inputs are pruned automatically.
- `quant.fidelity` — per-layer and end-to-end SQNR (dB) + cosine between the float ORT
  run and the dequantized INT8 graph. Quantization *tracking* (same input).
- `quant.coco_eval` — self-contained COCO **101-point mAP** (no pycocotools): 80↔91
  category map, GT loader, letterbox-inverse, AP@0.5 and AP@[.5:.95]. This backs the
  *absolute* doc-03 §3 gate — INT8 within ~2 mAP points of float on labelled data.
- `quant.images` — COCO-val fetch + letterbox preprocessing (Pillow), shared by
  calibration and the mAP eval.

**Run it on the bring-up model (YOLOv3-tiny):**

    python3 scripts/import_tiny_yolov3.py     # downloads the ONNX if absent

Imports the real model, prints the fidelity report, dumps golden vectors to
`dv/golden/tiny_yolov3/`, and reports the bytes/frame roofline. On real COCO-val
calibration the INT8 graph tracks the float model to ~24 dB / 0.998 cosine end to end,
and the roofline lands at ~4 fps @40 MB/s — in the documented 2–5 fps band.

**Absolute mAP gate (the accuracy contract):**

    python3 scripts/eval_map_tiny_yolov3.py 300     # float (ORT) vs INT8 (golden)

Scores both graphs through the identical decode/NMS + COCO AP on a COCO-val subset
(calibrated on a disjoint slice). Result: INT8 stays within **~1 mAP point** of float
(mAP@0.5 −1.07 pt, mAP@[.5:.95] −0.74 pt over 300 images) — inside the ≤2-pt budget, so
**PTQ MinMax suffices for YOLOv3-tiny; no QAT needed**. See `docs/06_PHASE1_NOTES.md` §4a.

**YOLOv4-tiny (the primary target):**

    python3 scripts/import_yolov4_tiny.py        # import + fidelity + roofline + golden
    python3 scripts/eval_map_yolov4_tiny.py 300  # float-vs-INT8 mAP gate

Adds the **CSP route-group** (`Slice`, a channel view — `OP.SLICE`) and **asymmetric SAME
pad** on its stride-2 stem convs (both v0.1 items). The export's bilinear upsample is adapted
to Argus's **nearest** upsample (documented). Result: 22.2 dB / 0.997 cosine, mAP@0.5 within
**0.57 pt** of float (42.6 % → 42.0 %), ~3.7 fps compute-bound. See `docs/06` §4b.

**Phase 1 is complete** — both target detectors pass the absolute mAP gate on PTQ alone.
