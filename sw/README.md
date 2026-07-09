# `sw/` — Argus-130 software stack (`argus` package)

The numeric specification of the chip: the bit-exact golden model, the
quantizer, the frozen descriptor contract, and the compiler. Every RTL block
(Phase 2+) is verified bit-for-bit against the operators here (decision D17).

## Quick start (numpy only — no torch/onnx needed)
```bash
python3 scripts/run_tests.py      # 30 bit-exactness tests  (pytest sw/tests also works)
python3 scripts/run_phase1.py     # build -> golden -> compile the synthetic nano-YOLO
pip install -e sw                 # optional: import argus from anywhere
```

## Package layout (`sw/argus/`)
| Module | Role | Doc dir |
|---|---|---|
| `fixed.py` | gemmlowp/TFLite-exact SRDHM, RoundingDivideByPOT, `quantize_multiplier`, MBQM | sim |
| `quant.py` | QParams, per-channel weight quant, input-zero-point→bias fold | quant |
| `activations.py` | 256-entry INT8→INT8 activation LUTs (LeakyReLU/ReLU/SiLU/…) | sim |
| `ops.py` | bit-exact integer conv/requant/pool/upsample/concat/add | sim |
| `graph.py` | Graph IR + golden-model runner (**the oracle**); dumps golden vectors | sim |
| `descriptor.py` | **Descriptor format v0** — the frozen HW/SW contract (doc 02 §5.1) | compiler |
| `compiler.py` | Graph IR → descriptors + packed weights + requant/LUT tables | compiler |
| `calibrate.py` | PTQ activation-range calibration | quant |
| `refnet.py` | synthetic **nano-YOLO** exercising every Tier-1 op end-to-end | sim |
| `decode.py` | anchor decode + NMS reference (PicoRV32 firmware side) | runtime |

## What is guaranteed bit-exact
- Requantize matches gemmlowp/TFLite exactly (scalar oracle ↔ vectorized, all
  exponents, edge values).
- The weight-stationary INT8 conv computes a **raw** INT8 MAC; the activation
  zero-point is folded into the INT32 bias and **cancels exactly at padded
  borders** (proven against an explicit `(q−z)·w` reference across conv configs).
- Descriptor records round-trip through the 48-byte binary blob.
- Packed weights round-trip through `unpack_conv_weights`.

## Real YOLO models (Phase-1 follow-up)
`refnet.build_quant_graph` accepts external `(weights, biases)`. The only new
module needed is an ONNX importer (`sw/quant/import_onnx.py`) that maps
YOLOv4-tiny/v3-tiny conv/bn/act/route layers onto the same Graph IR. That path
needs the optional deps: `pip install -e 'sw[quant,torch]'`. See
`docs/06_PHASE1_NOTES.md`.
