# Argus‑130 — An Open‑Source End‑to‑End YOLO Accelerator on SkyWater SKY130

**Argus‑130** is a fully open‑source (RTL → toolchain → GDS) hardware accelerator that runs
**INT8 YOLO object detection** end‑to‑end on the open **SkyWater SKY130** (130 nm) process,
targeting the Caravel / chipIgnite harness.

> **The honest "SOTA" claim.** Argus‑130 will *not* out‑run a Coral Edge TPU or a Jetson — those
> are 5–16 nm parts with gigabytes of fast DRAM. Argus‑130 aims to be the **first fully open,
> reproducible, end‑to‑end CNN object‑detection accelerator taped out on an open PDK.** As of this
> writing, **no INT8 CNN/GEMM accelerator has ever been publicly taped out on SKY130** — the only
> NN silicon on this node is OpenSpike, a binarized spiking network. That gap is the opportunity.
> "State of the art" here means *state of the art for open silicon edge AI*: open RTL, open
> compiler, open quantization flow, open physical design, on an open process — and it actually
> detects objects.

---

## Headline specification (tape‑out configuration)

| Item | Value |
|---|---|
| Process | SkyWater **SKY130** (130 nm), 1.8 V core, `sky130_fd_sc_hd` |
| Vehicle | Caravel / chipIgnite (ChipFoundry), ~**10 mm²** user area |
| Compute core | **16 × 16 = 256 INT8 MAC** weight‑stationary systolic array |
| Precision | **INT8** activations & weights, **INT32** accumulate, per‑channel requantize (TFLite/gemmlowp scheme) |
| Clock target | **50 MHz** signoff (40 MHz conservative on SRAM‑adjacent paths) |
| Peak compute | **12.8 GMAC/s** (25.6 GOP/s) @ 50 MHz |
| On‑chip SRAM | ~**24 KB** (OpenRAM, ~5 KB/mm²) split across weight / activation / accumulator buffers |
| Off‑chip memory | **External data‑pump** (FPGA/MCU + PSRAM) over a custom source‑synchronous GPIO link, ~40–80 MB/s |
| Control | Wishbone slave @ `0x3000_0000` + IRQ + 128‑bit LA; **hardware descriptor sequencer**; NMS on the PicoRV32 |
| Target models | **YOLOv4‑tiny** (primary), **YOLOv3‑tiny** (bring‑up), **YOLOv5n** (stretch, via LUT activation) |
| Throughput (est.) | **~2–5 fps** tiny‑YOLO @ 256–416 INT8 (Caravel, bandwidth‑bound); higher standalone |
| Area (est.) | ~8 mm² of ~10 mm² user area |
| Power (est.) | ~50–150 mW core (to be refined post‑synthesis) |

Configuration is **parameterized**: `8×8` (fits Caravel‑Mini ~2 mm²) … `16×16` (tape‑out) … `32×32`
(standalone / larger die / other open PDK such as IHP SG13G2 or GF180).

---

## Why these choices (one‑paragraph rationale)

The design is **bandwidth‑first, not FLOP‑first**, because Caravel has no fast off‑chip memory and
SKY130 SRAM is too sparse to hold a model on‑chip. A **weight‑stationary** dataflow reuses each
weight across an entire feature‑map tile, so weights cross the slow boundary **once per frame** —
minimizing traffic on the scarcest resource. The array is kept **small (256 MAC)** because at
~50 MHz a bigger array would only sit idle waiting for data and would burn the SRAM/area budget.
We target **YOLOv4‑tiny / v3‑tiny** because they are the most hardware‑friendly YOLOs (LeakyReLU,
anchor‑based, **no depthwise**, no SiLU, no DFL) — while a **programmable LUT activation** unit keeps
the door open to SiLU‑based v5n/v8n. Data‑dependent post‑processing (**NMS**, box decode) runs in
firmware on Caravel's PicoRV32, keeping the hardware a clean, verifiable tensor engine.

See [`docs/02_ARCHITECTURE.md`](docs/02_ARCHITECTURE.md) for the full analysis and
[`docs/05_DECISION_LOG.md`](docs/05_DECISION_LOG.md) for every decision with its rejected alternatives.

---

## Repository map

```
docs/      Design docs (start here → 00_PROJECT_PLAN.md)
model/     Reference YOLO models, quantization configs, calibration data
sw/        Software stack
  quant/     PyTorch/ONNX → INT8 quantization (per‑channel)
  compiler/  ONNX → layer‑descriptor + packed‑weight compiler (the HW/SW contract)
  sim/       Bit‑exact fixed‑point golden model (the verification oracle)
  runtime/   Host driver: load weights, stream frames, run NMS, return boxes
dv/        Design verification
  golden/    Golden vectors generated from sw/sim
  cocotb/    Python unit + integration + end‑to‑end testbenches
  formal/    SymbiYosys properties for control/handshake
rtl/       SystemVerilog RTL
  core/      PE, MAC array, accumulators, requantize, LUT activation
  mem/       IBUF/WBUF/ABUF, line buffers, OpenRAM wrappers, address generators
  ctrl/      Descriptor sequencer, tiling loops, CSRs
  io/        Wishbone slave, GPIO data‑pump link, DMA, IRQ
  top/       argus_core top + caravel user_project_wrapper integration
pd/        Physical design
  openlane/  OpenLane2 configs, macro hardening, floorplan
  caravel/   user_project_wrapper integration
fpga/      FPGA prototype (data‑pump + accelerator) for pre‑silicon validation
scripts/   Build / lint / sim helpers
```

## Status

**Phase 0 — Planning (this session): complete.** Next: Phase 1 (modeling + toolchain). See
[`docs/00_PROJECT_PLAN.md`](docs/00_PROJECT_PLAN.md). This is a **multi‑session** project; each phase
is sized to start in a fresh session (see the session plan in the project plan doc).
