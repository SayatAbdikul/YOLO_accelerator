# Argus-130 — Phase 1 Notes & Session Handoff

Phase 1 = the numeric spec + toolchain that all RTL (Phase 2+) is verified
against. This documents what is built, what is proven, and what remains.

---

## 1. Delivered
The `argus` software stack in [`sw/`](../sw/README.md): bit-exact golden model,
quantizer, calibrator, **frozen descriptor v0**, compiler, anchor decode/NMS, a
synthetic **nano-YOLO** that runs the entire calibrate → quantize → golden → compile
flow offline, (§4) the **ONNX front-end** that imports a real YOLOv3-tiny and scores it
against the onnxruntime float oracle, and (§4a/§4b) a **COCO mAP gate** that confirms INT8
stays within ~1.5 mAP points of float on labelled COCO-val data for **both YOLOv3-tiny
(bring-up) and YOLOv4-tiny (primary)**. **43/43 bit-exactness + metric tests pass**
(`python3 scripts/run_tests.py`). `python3 scripts/run_phase1.py` produces descriptors, packed
weights, requant/LUT tables, a memory map, and per-layer golden vectors in `dv/golden/`;
`scripts/import_tiny_yolov3.py` / `scripts/import_yolov4_tiny.py` do the same for the two real
models; `scripts/eval_map_tiny_yolov3.py [n]` / `scripts/eval_map_yolov4_tiny.py [n]` run the
float-vs-INT8 mAP gate.

## 2. Facts established (verified, not assumed)
1. **Requantize is bit-exact with gemmlowp/TFLite** — vectorized numpy matches a
   scalar C-translation across all shift exponents and the SRDHM overflow/nudge
   edge cases; `MultiplyByQuantizedMultiplier` is within ≤1 LSB of the ideal real
   multiply. This pins the RTL requantize unit's spec.
2. **The zero-point→bias fold is exact.** A weight-stationary INT8 array must not
   subtract the activation zero-point per element; we fold it into an INT32 bias
   and **pad conv borders with the activation zero-point** so the per-channel
   correction cancels everywhere. Proven equal to an explicit `(q−z)·w` reference
   across 1×1/3×3, stride 1/2, pad 0/1.
3. **INT32 accumulation never overflows for realistic layers.** Overflow needs
   `Cin·K² > 2³¹/127² ≈ 133,000`; the worst real YOLO reduction is ≈ `512·9 = 4,608`
   — ~29× of headroom. The guard exists but only an absurd (`Cin=200k`) layer trips
   it. ⇒ INT32 psum width is safe; no saturation in the accumulator needed.
4. **Descriptor v0 frozen** at **48 bytes/record** (311 of 384 bits used, 73
   reserved). Layout in `sw/argus/descriptor.py` matches doc 02 §5.1, with one
   addition: `in_addr2` (second source) for CONCAT partner / residual ELTADD.
5. **Compiler invariants hold**: weight packing into the 16×16 weight-stationary
   load order round-trips; each conv tile satisfies `16·tile_h·tile_w·4 ≤ 8 KB`
   (ABUF, D13); requant table = `[bias, M0, n]` as 3×int32 = 12 B/channel.

## 3. Refinements to the design docs
- Requant table binary format defined: `int32 bias, int32 mantissa(M0), int32 n`
  (n = right shift = −TFLite_shift), per output channel.
- **LUT reload is runtime-driven in v0**: `act_lut_sel` (2 bits) selects one of 4
  preloaded tables; the per-layer LUT address lives in `memmap.json` for the
  driver to DMA into a slot. A dedicated `lut_addr` descriptor field is deferred
  to v0.1 (fits in the 73 reserved bits) — open item, low risk.
- Open item **O2** (high-res "focus"/stem pre-pass) is unaffected: nano-YOLO
  confirms the op set; the real first-conv range is a quantization (not topology)
  question, settled with the real model in the next chunk.
- **Descriptor v0.1 item found from YOLOv3-tiny**: its one stride-1 `SAME` maxpool needs
  **asymmetric padding** `(0,1,0,1)` to preserve 13×13. `argus.ops` conv/maxpool now
  accept a `(t,b,l,r)` pad tuple (scalar stays symmetric — bit-exactness preserved); the
  golden model handles it. Descriptor v0's 2-bit `pad` field is symmetric-only, so the
  compiler packs the *begin* pad and flags the layer (`stats.asym_pad_layers_need_v0_1`).
  A `SAME`/pad-end encoding fits the 73 reserved bits → v0.1, alongside `lut_addr`.
  **YOLOv4-tiny needs the same** — not on a pool but on its two stride-2 `SAME` *stem convs*
  (416→208→104), pad `(0,1,0,1)`. So asymmetric-SAME is a confirmed v0.1 item across both
  targets; the importer carries tuple pads on convs and pools alike.
- **2nd v0.1/op item from YOLOv4-tiny**: the CSP route-group is a channel `Slice`, added as
  **`OP.SLICE=7`** (fits the existing 4-bit `op` field — no record-layout change, no
  FORMAT_VERSION bump). It is a pure view (output QParams == input); in HW it folds into the
  consuming conv's base address (read `cout` channels from `in_addr + start·H·W`), so it costs
  no compute and no extra data movement. The golden `SliceLayer` + `ops.slice_channels` model it.

## 4. The "real model" chunk — DONE for YOLOv3-tiny (this session)
Light path taken (12 GB free disk ruled out torch/ultralytics/full-COCO): installed
only `onnx` + `onnxruntime`; **onnxruntime is the float oracle** for both PTQ
calibration and the fidelity gate. Delivered in [`sw/quant/`](../sw/quant/README.md):
1. **`import_onnx.py`** — ONNX → Graph IR over the Tier-1 op set. Fuses BatchNorm and
   activation into the preceding conv, honors `auto_pad=SAME_*`, prunes any baked-in
   decode/NMS tail (`output_tensors=[...]` truncates at the raw head convs).
2. **`fidelity.py`** — per-layer + end-to-end SQNR/cosine, float ORT vs dequantized INT8.
3. **Validated against onnxruntime itself** (`test_import_onnx.py`): a hand-built ONNX
   exercising every op reproduces ORT at ~29 dB / 0.999 cosine — pins attribute handling
   (pads/strides/scales, BN ε, Clip/LeakyRelu) to the reference runtime.
4. **Real YOLOv3-tiny** (ONNX Model Zoo, `scripts/import_tiny_yolov3.py`): 21 layers,
   imports clean. Calibrated on real **COCO-val** images (`images.py`: fetch + letterbox,
   the preprocessing the mAP session reuses), the INT8 graph tracks float ORT to
   **~24 dB / 0.998 cosine** end to end on a held-out image (white-noise calibration gave
   an optimistic ~30 dB; mid-backbone per-layer SQNR dips to ~12–14 dB — real
   quantization stress the **mAP gate** must adjudicate). Golden vectors →
   `dv/golden/tiny_yolov3/` (npz gitignored, manifest kept). Roofline: **2.78 GMACs,
   8.85 MB weights/frame → 4.2 fps @40 MB/s, 8.4 fps @80 MB/s; 4.6 fps compute-bound
   @50 MHz** — squarely in the doc-01 §5 2–5 fps band, confirming the bandwidth-first
   thesis on a real model. **End to end**, the INT8 pipeline + the `decode`/NMS firmware
   reference reproduces the float model's detections on a real COCO image (the two-cats
   39769: float 1 det / INT8 1 det, same class, IoU>0.5) — quantization preserves the
   actual detection, not just the tensor.
   - **Calibration finding**: naive percentile clipping (99.9/99.99%) did *worse* than
     MinMax on output SQNR (~18 vs ~24 dB) — detection-head logits have heavy tails that
     clipping saturates. So per-tensor calibration method is a real lever with non-obvious
     tradeoffs; the right metric to tune it against is mAP, not SQNR. (`PercentileCalibrator`'s
     `max_samples` cap also biases its estimate — fix with reservoir sampling in that session.)

## 4a. Absolute COCO mAP gate — DONE for YOLOv3-tiny (this session)
The §4 fidelity number is quantization *tracking* (float vs INT8 on the same input). The
doc-03 §3 accuracy contract is *absolute*: INT8 must stay within ~2 mAP points of float on
labelled data. Now measured.
- **Metric** (`sw/quant/coco_eval.py`): a self-contained COCO **101-point AP** — 80↔91
  category map, GT loader, letterbox-inverse to original pixels. We deliberately avoid the
  `pycocotools` C-extension (tight disk, no build dep) and reimplement AP; it is pinned by 7
  known-answer tests (perfect=1.0, IoU-miss=0, half-recall=51/101, FP/dup, letterbox
  round-trip) — `test_coco_eval.py`.
- **Harness** (`scripts/eval_map_tiny_yolov3.py`): float (ORT) and INT8 (golden) go through
  the *identical* decode/NMS firmware reference and the *identical* AP, so the delta is the
  gate. Calibrated on a COCO-val slice **disjoint** from the eval set; per-image detections
  cached (resumable, extendable).
- **Result (300-image COCO-val subset, 2147 GT boxes, PTQ MinMax, decode conf=0.01):**

  | | float | INT8 | Δ |
  |---|---|---|---|
  | mAP@0.5 | 24.66 % | 23.60 % | **−1.07 pt** |
  | mAP@[.5:.95] | 13.25 % | 12.51 % | **−0.74 pt** |

  **GATE PASS** — INT8 costs ~1 mAP point, well inside the ≤2-pt budget, so **PTQ (MinMax) is
  sufficient for the bring-up model; no QAT needed**. The delta is strikingly stable (1.09 pt
  on 8 images → 1.07 pt on 300), consistent with the ~24 dB tracking SQNR. This is coherent:
  ~1 pt is the real cost of per-tensor INT8 here.
- **On the absolute number** (sanity check, not the gate): @[.5:.95]=13.3 % is in range for
  YOLOv3-tiny, a weak strict-IoU detector (~8–12 % true COCO AP); @0.5=24.7 % is in the
  neighbourhood of the published ~33 % AP50, the gap attributable to a 6 % subset, the
  conf=0.01 decode threshold (truncates the low-score tail COCO eval keeps), and our
  reimplemented decode/AP (not pycocotools). The gate reads the *delta*, which is immune to
  all three. NB the ONNX-zoo card labels 0.331 as "@[.5:.95]" — that is the Darknet AP50,
  a known mislabel; tiny-YOLOv3's true @[.5:.95] is ~10 %.
  - *Cross-check*: dropping the decode threshold to conf=0.001 lifts float mAP@0.5 to 28.2 %
    (INT8 27.5 %, Δ −0.70 pt) on a 150-image subset — the absolute moves toward the published
    AP50 exactly as the truncation explanation predicts, and the delta stays ~1 pt. Confirms
    the gap is methodology, not a defect.
- **Perf note**: `argus.ops.conv2d_int8` now reduces via an exact float64 BLAS matmul instead
  of an integer einsum (every product and partial sum is ≪ 2⁵³ ⇒ **bit-identical**, pinned by
  the suite) — ~5× faster, which is what made the 300-image INT8 sweep practical (0.44 s/frame).

## 4b. YOLOv4-tiny (the PRIMARY target) — DONE (this session)
The primary target now runs the full import → fidelity → mAP flow
(`scripts/import_yolov4_tiny.py`, `scripts/eval_map_yolov4_tiny.py`). Two new capabilities
were needed — both added bit-exactly and suite-pinned (43/43):
- **CSP route-group = a channel `Slice`** (second-half split). New op end to end:
  `ops.slice_channels` (pure INT8 view, output QParams == input), `graph.SliceLayer`, importer
  `IRSlice`, descriptor **`OP.SLICE=7`** (fits the frozen 4-bit op field — no layout change; in
  HW it folds into the consumer's base address, so it is *zero-cost*), and compiler shape/emit.
  v4-tiny has 3 route-groups.
- **Stride-2 SAME stem convs need asymmetric pad** `(0,1,0,1)` (the 416→208→104 downsample —
  v4-tiny downsamples the first two stages with strided conv, not maxpool). The importer now
  carries tuple pads on *convs* too (previously only maxpool); `ConvLayer`/`ops` already handle
  them bit-exactly. This is a **2nd descriptor-v0.1 item** (alongside v3-tiny's stride-1 pool):
  the compiler flags both stem convs in `asym_pad_layers_need_v0_1`. (My earlier note that
  v4-tiny "needs no descriptor change" was wrong — these two items are why.)
- **Upsample**: the clean light-path export (Kalray/HF, keras2onnx) uses *bilinear* Resize, but
  Argus commits to **nearest** (index replication, no interpolation datapath — as canonical
  Darknet v4-tiny does). The import script adapts the single Resize node bilinear→nearest
  (asymmetric/floor == `np.repeat` 2×) in an explicit, documented step; the ORT oracle runs the
  *same* adapted model, so the deltas are clean. We therefore validate **v4-tiny as it runs on
  Argus**. (Adding a bilinear upsample op is an architecture change, deliberately not taken.)

Results (24 COCO-val calib images, eval on a disjoint subset):
- 35 layers import clean. Fidelity **22.2 dB / 0.997 cosine** worst output — heads recover to
  ~22 dB even though mid-backbone CSP layers dip to ~11 dB (real quant stress from CSP concats
  mixing scales + deep LeakyReLU tails). Detection agreement **3/3** on the two-cats image.
- **mAP gate (300-image COCO-val subset, 2147 GT boxes, PTQ MinMax, conf=0.01):**

  | | float | INT8 | Δ |
  |---|---|---|---|
  | mAP@0.5 | 42.61 % | 42.04 % | **−0.57 pt** |
  | mAP@[.5:.95] | 24.44 % | 22.99 % | **−1.45 pt** |

  **GATE PASS** — INT8 costs even less @0.5 than v3-tiny (0.57 vs 1.07 pt); **PTQ MinMax
  suffices, no QAT**. Absolute float mAP@0.5 = 42.6 % is in line with v4-tiny's reputation
  (~40 % full-val) and far stronger than v3-tiny (24.7 %) — the nearest-upsample adaptation
  preserves accuracy well.
- **Roofline: 3.45 GMAC, 6.05 MB weights/frame → 5.89 fps @40 MB/s, 11.8 @80; 3.71 fps
  compute-bound @50 MHz.** v4-tiny **flips to compute-bound** (more MACs, fewer weight bytes
  than v3-tiny) — realistic ~3.7 fps, still in the doc-01 §5 2–5 fps band.

### Still open
- **Calibration polish** (optional): `PercentileCalibrator.max_samples` biases its estimate
  (fix with reservoir sampling); tune calibration against mAP, not SQNR (the §4 finding). Not
  required — PTQ MinMax already passes the gate on both target models.

**Phase 1 is complete**: both target detectors (v3-tiny bring-up, v4-tiny primary) import,
quantize, and pass the absolute mAP gate within ~1.5 points on PTQ alone. The numeric core and
contract did **not** change for real weights — `import_onnx` plugs them into the same Graph IR;
the only HW-contract growth is two well-scoped v0.1 items (asymmetric SAME pad, `OP.SLICE`).

## 5. Phase 2 entry criteria (RTL compute core)
- Golden vectors in `dv/golden/{nano_yolo,tiny_yolov3,yolov4_tiny}/` are the cocotb oracle.
- First RTL targets, in order: PE → 16×16 array → requantize unit (mirrors
  `fixed.multiply_by_quantized_multiplier`) → LUT → secondary ops
  (maxpool / upsample / concat / add / slice — the last is just a strided read).
- Each is checked bit-exactly against `argus.ops`. Start Phase 2 in a fresh session.
- Carry the two **descriptor v0.1** items into the RTL contract before freeze: asymmetric
  `SAME` pad (begin+end encoding) and `OP.SLICE` (channel route-group, foldable to addressing).
