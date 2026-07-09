# Argus‑130 — Target Models, Operator Set & Quantization

What we run, why those models, the exact operator set the hardware must implement, and the
quantization recipe. Sourced from Ultralytics/Darknet and the INT8 literature (see `01_CONSTRAINTS.md`).

---

## 1. Model comparison & selection

| Variant | Params (M) | GFLOPs | Input | COCO mAP | Activation | Head | DW? | HW‑friendliness |
|---|---|---|---|---|---|---|---|---|
| **YOLOv4‑tiny** | ~6.0 | 6.9 | 416 | 40.2 AP50 | **LeakyReLU** | anchor, coupled, 2‑scale | No | ★★★★★ **primary** |
| **YOLOv3‑tiny** | 8.86 | 5.6 | 416 | 33.1 AP50 | **LeakyReLU** | anchor, coupled, 2‑scale | No | ★★★★★ **bring‑up** |
| YOLOv7‑tiny (LeakyReLU) | 6.2 | 13.8 | 640 | ~37 mAP | LeakyReLU | anchor, coupled, 3‑scale | No | ★★★★ (heavier ELAN/SPP) |
| YOLOv5n (anchor) | 1.9 | 4.5 | 640 | 28.0 mAP | **SiLU** | anchor, coupled | No | ★★★ **stretch** (needs LUT/SiLU or ReLU retrain) |
| YOLOv8n | 3.2 | 8.7 | 640 | 37.3 mAP | SiLU | anchor‑free, **decoupled, DFL** | No | ★★ (SiLU + DFL head) |
| YOLOv11n | 2.6 | 6.5 | 640 | 39.5 mAP | SiLU | anchor‑free, decoupled, **C2PSA attn** | No | ★★ (attention block) |
| YOLOv10n | 2.3 | 6.7 | 640 | 39.5 mAP | SiLU | NMS‑free dual head | No | ★ (most irregular control) |

**FLOPs scale ≈ quadratically with input side**: factor ≈ `(res/640)²` ⇒ 256²≈0.16×, 320²≈0.25×,
416²≈0.42×. Params are resolution‑independent.

**Selection rationale:**
- **Primary = YOLOv4‑tiny.** Best accuracy‑per‑FLOP among the LeakyReLU/anchor‑based group; only needs
  dense conv (1×1, 3×3), LeakyReLU, stride‑2 maxpool, nearest upsample, concat/route, residual add, and
  a simple anchor decode. **No depthwise, no SiLU, no DFL, no attention** — the cleanest path to silicon.
- **Bring‑up = YOLOv3‑tiny.** Even simpler topology (no residual/CSP); ideal first end‑to‑end target.
- **Stretch = YOLOv5n** via the **LUT activation** (load a SiLU table) — or a ReLU6 retrain. Proves the
  programmable‑activation path opens the modern SiLU family on the *same silicon*.
- v8/v10/v11 are explicitly **post‑silicon** territory (decoupled/DFL/attention heads); the descriptor +
  LUT design leaves them reachable, but they are **not** in the tape‑out scope (scope‑creep guard R7).

> **Key enabling fact:** *none of the stock YOLO families use depthwise‑separable convolution.* This
> removes the single worst problem for a systolic array (depthwise underutilizes the array ~1/N and can
> cost 30–50 % of MobileNet latency). Our array stays simple and well‑utilized.

---

## 2. Operator set the hardware must implement

Ordered by necessity. **Tier‑1** = required for v3/v4‑tiny (tape‑out). **Tier‑2** = v5n stretch.
**Tier‑3** = post‑silicon.

### Tier‑1 (tape‑out, must‑have)
1. **INT8 conv 1×1** (pointwise GEMM) — peak‑efficiency case.
2. **INT8 conv 3×3**, stride 1 & 2, padding, dilation‑1 — backbone workhorse.
3. **Requantize** — per‑channel bias + `M0·2⁻ⁿ` rounding shift + zero‑point + saturate.
4. **LeakyReLU(0.1)** — via the LUT (and ReLU/ReLU6 as LUT entries).
5. **Maxpool stride‑2** (2×2) — v3/v4‑tiny downsampling.
6. **Nearest‑neighbor upsample 2×** — neck.
7. **Concat / route** — channel concatenation with per‑input rescale.
8. **Element‑wise add** — v4‑tiny CSP residual (scale‑aligned).
9. **Detection head decode + NMS** — in **firmware**.

### Tier‑2 (v5n stretch)
10. **SiLU / sigmoid** — load the appropriate **LUT** table (no new datapath).
11. **Maxpool 5×5 (SPPF)** — three chained 5×5 max + concat.
12. **Split + concat (C3/CSP)** — addressing patterns.

### Tier‑3 (post‑silicon, descriptor‑extensible, not taped out)
13. Decoupled head, **DFL** (1×1 conv + softmax over 16 bins + integral) — best kept higher precision.
14. **Attention (C2PSA)**, NMS‑free dual head — least systolic‑friendly.

The hardware therefore is: **a dense INT8 conv/GEMM engine + requant + a programmable LUT activation +
maxpool/upsample/concat/add**, with everything head‑specific pushed to firmware. That op set covers
v3‑tiny and v4‑tiny **completely** and v5n with a LUT swap.

---

## 3. Quantization recipe (Phase 1 deliverable)

- **Flow:** Ultralytics/Darknet → **ONNX** → INT8. PTQ first (per‑channel weights, per‑tensor
  activations, calibrate on ~100–500 COCO images with MSE/percentile range estimation). Fall back to
  **QAT** if PTQ exceeds the mAP budget (especially for SiLU models).
- **Scheme:** matches `02_ARCHITECTURE.md` §2.1 (TFLite/gemmlowp). Emit per‑channel `{scale, M0, n,
  bias}` and per‑tensor activation `{scale, zero_point}`.
- **Accuracy budget:** **≤ ~2 pts** for LeakyReLU models (v3/v4‑tiny), **≤ ~3 pts** for v5n; if exceeded,
  QAT or ReLU6 retrain.
- **Hard‑to‑quantize spots** (documented, handled): SiLU (unbounded → LUT/retrain), detection head
  (wide range → keep decode in firmware/higher precision), first conv (wide input range → per‑channel +
  good calibration), concat of mismatched scales (rescale to common scale before concat).
- **Validation:** the **bit‑exact golden model** (`sw/sim`) must reproduce the quantized ONNX‑runtime
  output within rounding, and the RTL must reproduce the golden model **exactly**. mAP is measured on
  COCO val for float, ONNX‑INT8, golden, and (sampled) RTL.

---

## 4. End‑to‑end inference flow (who does what)

```
 Host/data‑pump            PicoRV32 firmware            argus_core hardware
 ─────────────             ─────────────────            ───────────────────
 1. load packed weights ─▶ (into data‑pump PSRAM)
 2. send input image    ─▶ (into data‑pump PSRAM)
                           3. upload descriptor list ─▶ descriptor RAM
                           4. write CTRL.start       ─▶ sequencer runs the
                                                        tiled conv/pool/… nest,
                                                        DMA streams W/A over the link
                           ◀── user_irq (frame done) ── 5. emits raw head tensors
                           6. sigmoid+decode+NMS (fw)
 7. read back boxes     ◀─ (boxes)
```

Weights cross the slow link **once per frame** (weight‑stationary); activations stay on‑chip where they
fit and spill only when forced; the host never touches intermediate layers. This is what keeps the
~2–5 fps projection (see `01_CONSTRAINTS.md` §5) achievable on a bandwidth‑starved vehicle.
