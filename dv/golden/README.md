# `dv/golden` — golden vectors (RTL co-simulation oracle)

Per-layer input/output tensors dumped by the bit-exact golden model. Phase-2
cocotb/Verilator tests load these and assert the RTL reproduces them **exactly**.

Layout (per graph, e.g. `nano_yolo/`):
- `<layer>.npz` — `in_0`, `in_1`, … and `out` (INT8/INT32 arrays)
- `manifest.json` — op, inputs, output shape, and QParams (scale/zero_point) per layer

Graphs:
- `nano_yolo/` — synthetic net, every Tier-1 op. Small; **committed**.
  Regenerate: `python3 scripts/run_phase1.py`.
- `tiny_yolov3/` — real YOLOv3-tiny at 416×416. Large; only `manifest.json` is
  committed, the `.npz` tensors are gitignored.
  Regenerate: `python3 scripts/import_tiny_yolov3.py`.
- `yolov4_tiny/` — real YOLOv4-tiny at 416×416 (primary target; CSP route-group
  `SLICE`, nearest-upsample variant). Same policy: manifest committed, `.npz` gitignored.
  Regenerate: `python3 scripts/import_yolov4_tiny.py`.
