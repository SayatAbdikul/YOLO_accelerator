# Argus‑130 — Master Project Plan

This is the top‑level plan: goals, the phased roadmap, milestones, the **session boundaries**
(this is a multi‑session effort and context must be managed deliberately), deliverables, and risks.

Read alongside:
- [`01_CONSTRAINTS.md`](01_CONSTRAINTS.md) — the hard physical limits the whole design obeys
- [`02_ARCHITECTURE.md`](02_ARCHITECTURE.md) — the microarchitecture and its justification
- [`03_MODELS_AND_OPS.md`](03_MODELS_AND_OPS.md) — target models, operator set, quantization
- [`04_TOOLCHAIN_AND_VERIFICATION.md`](04_TOOLCHAIN_AND_VERIFICATION.md) — software, verification, PD
- [`05_DECISION_LOG.md`](05_DECISION_LOG.md) — every decision + rejected alternatives

---

## 1. Goal & definition of done

**Goal.** A fully open‑source hardware accelerator that runs a real YOLO object detector
(YOLOv4‑tiny / YOLOv3‑tiny, INT8) end‑to‑end on SKY130, taped out via the Caravel/chipIgnite flow,
with an open quantization + compiler + runtime toolchain and a bit‑exact verification methodology.

**Definition of done (success criteria):**

1. **Functional (pre‑silicon):** a quantized YOLOv4‑tiny runs in RTL simulation (Verilator) on real
   COCO images and produces detections that match the bit‑exact golden model **exactly**, and match
   the float PyTorch model within the accuracy budget (**≤ ~2–3 pts mAP drop** from INT8).
2. **Physical:** the design hardens through OpenLane2 on `sky130_fd_sc_hd`, **DRC/LVS clean**, closes
   timing at **≥ 40 MHz** (target 50 MHz) across PVT corners, fits the Caravel user area
   (~10 mm²) with acceptable IR‑drop, and produces a tape‑out‑ready GDS in `user_project_wrapper`.
3. **Reproducible:** anyone can clone the repo and reproduce simulation, golden vectors, and the
   hardened GDS with open tools (Yosys, OpenROAD/OpenLane2, OpenRAM, Verilator, cocotb, SymbiYosys).
4. **Demonstrable:** an FPGA prototype (data‑pump + accelerator) runs the same bitstream‑equivalent
   RTL and detects objects in a webcam/video stream at the projected few‑fps rate.

**Explicit non‑goals.** Real‑time (30 fps) at 640²; beating commercial NPUs on fps/W; training on
chip; FP16; supporting every YOLO variant on day one; an on‑chip DRAM controller (Caravel has no
DRAM). These are out of scope and saying so protects the schedule.

---

## 2. Phased roadmap

Each phase is a coherent, independently‑reviewable chunk. **RTL‑heavy phases (2–6) should each begin
in a fresh session** (see §4). Effort estimates are in "focused work‑sessions," not calendar time.

### Phase 0 — Planning & spec  ✅ (this session)
- Establish constraints, architecture, model/op set, toolchain & verification plan, decision log.
- **Deliverable:** the `docs/` set + repo skeleton. **Done.**

### Phase 1 — Modeling & toolchain bring‑up  (Python; no RTL)
*Goal: pin down the exact numeric spec the RTL must implement, before writing a line of RTL.*
- Export YOLOv3‑tiny & YOLOv4‑tiny (Ultralytics/Darknet → ONNX); build INT8 PTQ (per‑channel weights)
  with a calibration set; measure mAP drop; decide PTQ vs QAT.
- Build the **bit‑exact fixed‑point golden model** (`sw/sim`, numpy): conv, requantize (M0·2⁻ⁿ rounding
  shift + zero‑point + clamp), LeakyReLU/LUT, maxpool, upsample, concat, eltwise‑add, anchor decode.
  This is the *oracle* every RTL block is checked against.
- Define the **layer‑descriptor format** v0 (the HW/SW contract) and the **weight‑packing** layout.
- Stub the **compiler** (`sw/compiler`): ONNX → fused descriptor list + packed weight blob + LUTs.
- **Exit criteria:** golden model reproduces the quantized ONNX runtime output within rounding; mAP
  drop measured & acceptable; descriptor format frozen v0.
- **Milestone M1.** *Suggest a fresh session before Phase 2.*

### Phase 2 — RTL: compute core
- `rtl/core`: PE (8×8 signed mult → INT32 acc), **16×16 weight‑stationary array**, accumulator banks,
  **requantize unit** (per‑channel `M0`, rounding shift, zero‑point, saturate), **LUT activation** unit.
- cocotb unit tests vs golden for each block; randomized + directed; bit‑exact.
- **Exit criteria:** array computes a tiled GEMM / 1×1 conv bit‑exactly vs golden at unit level.
- **Milestone M2.** *Fresh session before Phase 3.*

### Phase 3 — RTL: memory & convolution dataflow
- `rtl/mem`: IBUF/WBUF/ABUF with **OpenRAM** macros + DFFRAM register files; **line buffers** for
  3×3 windowing; **address generators**; double‑buffering/prefetch.
- `rtl/ctrl`: the **convolution dataflow controller** — the tiled loop nest (channel × spatial ×
  kernel) that streams activations past stationary weights and accumulates.
- Integrate the array; verify **full single conv layers** (1×1, 3×3, stride 1/2, pad) vs golden.
- **Exit criteria:** any single conv layer of v4‑tiny runs bit‑exactly through the integrated datapath.
- **Milestone M3.** *Fresh session before Phase 4.*

### Phase 4 — RTL: secondary ops, sequencer & I/O
- `rtl/core`/`rtl/mem`: **maxpool** (stride‑2 and 5×5 for SPPF), **nearest upsample**, **concat/route**
  (addressing + per‑input rescale), **element‑wise add** (scale‑aligned).
- `rtl/ctrl`: the **descriptor sequencer** — fetch descriptor → configure datapath → run → IRQ → next.
- `rtl/io`: **Wishbone slave** (CSRs @ `0x3000_0000`), **GPIO data‑pump link** (source‑synchronous,
  configurable width), **DMA** between external memory and on‑chip buffers, **`user_irq`**.
- **Exit criteria:** a 3–5 layer subgraph (conv→act→pool→concat) runs end‑to‑end under sequencer control.
- **Milestone M4.** *Fresh session before Phase 5.*

### Phase 5 — Integration & end‑to‑end simulation
- `rtl/top`: assemble `argus_core`; wrap for `user_project_wrapper`.
- PicoRV32 **firmware**: descriptor‑list upload, layer orchestration, **detection decode + NMS**.
- **Full YOLOv3‑tiny then YOLOv4‑tiny** inference in **Verilator** on COCO images; compare detections
  to the float model; measure cycle count → confirm the fps/roofline projection.
- **Exit criteria:** end‑to‑end RTL inference matches golden bit‑exactly; detections sane; perf measured.
- **Milestone M5 — functional freeze.** *Fresh session before Phase 6.*

### Phase 6 — Physical design & tape‑out package
- `pd/openlane`: harden SRAM/array macros, then top; **OpenLane2** on `sky130hd`.
- Floorplan (SRAM at periphery, array center, strong **met4/met5 PDN**, tie vccd1/2); STA across
  corners; **DRC/LVS clean**; IR‑drop & antenna; timing closure ≥ 40 MHz.
- `pd/caravel`: integrate into `user_project_wrapper`; pass Caravel precheck/tapeout checks.
- **Exit criteria:** GDS clean & timing‑closed; gate‑level sim of a small inference matches RTL.
- **Milestone M6 — tape‑out ready.**

### Phase 7 — FPGA prototype & bring‑up plan (can overlap 5–6)
- `fpga`: data‑pump + `argus_core` on an FPGA (e.g., a board with PSRAM); run the real toolchain
  output; validate the host↔chip protocol and firmware against hardware behavior **before silicon**.
- Bring‑up firmware, board notes, test plan for returned silicon.
- **Milestone M7.**

---

## 3. Milestones at a glance

| ID | Milestone | Phase | Gate |
|----|-----------|-------|------|
| M1 | Numeric spec frozen; golden model + quantized model agree; mAP drop OK | 1 | descriptor v0 frozen |
| M2 | Compute core bit‑exact at unit level | 2 | array GEMM vs golden |
| M3 | Single conv layer bit‑exact through integrated datapath | 3 | layer vs golden |
| M4 | Multi‑op subgraph under sequencer control | 4 | subgraph vs golden |
| M5 | **Functional freeze** — full network end‑to‑end vs golden; perf measured | 5 | network vs golden |
| M6 | **Tape‑out ready** — GDS clean, timing closed, fits Caravel | 6 | DRC/LVS/STA |
| M7 | FPGA prototype detects objects with the real toolchain | 7 | live demo |

---

## 4. Session plan (context management)

This project exceeds a single context window. Treat each phase as **one or more fresh sessions** and
hand off through the repo (docs, code, golden vectors) rather than through chat history. A
**project memory** has been written capturing the key constraints and decisions so a new session
reconstructs the design intent immediately.

**Rule of thumb — start a new session when:**
- moving to a new phase (always), or
- switching between very different layers of the stack (Python toolchain ↔ SystemVerilog RTL ↔
  OpenLane physical design) — each pulls in a different, large body of context, or
- the current session has accumulated long simulation logs / large file dumps.

**Handoff protocol at each session boundary:**
1. Update the relevant `docs/` file and the **decision log** with anything decided.
2. Commit (the user commits; the assistant prepares the change set) so state is durable.
3. Update the project memory if a *durable, non‑obvious* decision changed.
4. Begin the next session with: "Read `docs/00_PROJECT_PLAN.md` + the phase's doc, then continue
   Phase N from milestone M(N‑1)."

> **Recommendation:** after this planning session, **start Phase 1 in a fresh session.** Phase 1 is
> Python‑only (quantization + golden model) and benefits from a clean context focused on the numeric
> spec. RTL phases (2–6) should likewise each get their own session.

---

## 5. Top risks & mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|-----------|
| R1 | **Off‑chip bandwidth** (~40–80 MB/s) throttles fps below "useful" | High | High | Weight‑stationary (weights cross once/frame); INT4‑weight option (½ traffic); layer fusion to keep activations on‑chip; lower input res (256²); set honest fps expectations |
| R2 | **SRAM area** blows the budget (SKY130 ~5 KB/mm²) | Med | High | Keep on‑chip ≤ ~24 KB; tile aggressively; DFFRAM for small RFs; verify with early floorplan in Phase 1/2 |
| R3 | **Timing** doesn't close at 50 MHz (SRAM‑adjacent paths ~40 MHz) | Med | Med | Pipeline MAC & requant; register SRAM I/O; design for 40 MHz, treat 50 as stretch; early synthesis sanity in Phase 2 |
| R4 | **INT8 mAP drop** too large (esp. SiLU models) | Med | Med | Target LeakyReLU models first; per‑channel weights; QAT fallback; ReLU6 retrain for v5/v8 |
| R5 | **Tape‑out vehicle** churn (Efabless shut down; ChipFoundry cadence reduced) | Med | Med | Design PDK/harness‑portable; keep a standalone config; alternatives: IHP SG13G2 / GF180 / Caravel‑Mini |
| R6 | **Open‑tool maturity** (OpenRAM macro integration, OpenLane on a large MAC array) | Med | Med | Use pre‑hardened OpenRAM macros; hierarchical hardening; lean on Gemmini/OpenSpike precedents |
| R7 | **Scope creep** (chasing v8/v10/v11 heads, attention, DFL) | Med | Med | Freeze op set to v3/v4‑tiny for tape‑out; LUT + descriptor design leaves an upgrade path post‑silicon |
| R8 | **End‑to‑end sim too slow** (full network in iverilog) | High | Low | Verilator for network‑level sim; cocotb+iverilog only for unit blocks |

---

## 6. Tooling (all open)

`yosys` (synth/formal), `OpenLane2` + `OpenROAD` (PnR/signoff), `OpenRAM` (SRAM macros) / `DFFRAM`,
`magic` + `netgen` (DRC/LVS), `klayout` (GDS), `verilator` (fast sim), `iverilog` + `cocotb` (unit DV),
`SymbiYosys` (formal), `verible`/`verilator --lint` (lint), `PyTorch`/`ONNX`/`onnxruntime` (model +
quant), `numpy` (golden model), Caravel/`caravel_user_project` (harness). *Already present in env:
`yosys`, `iverilog`, `verilator`, Python 3.13.*
