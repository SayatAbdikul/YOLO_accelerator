# Argus‑130 — Software Toolchain, Verification & Physical Design

The non‑RTL half of the project: the compiler that turns a model into something the chip runs, the
bit‑exact oracle, the verification methodology, and the path to GDS. All open tools.

---

## 1. Software stack (`sw/`)

### 1.1 Quantization (`sw/quant`)
- Input: Ultralytics YOLOv4‑tiny/v3‑tiny (or Darknet) → **ONNX**.
- INT8 PTQ (per‑channel weights, per‑tensor activations) via ONNX Runtime / a custom calibrator on a
  COCO calibration subset; QAT fallback. Output: a **quantized graph** + per‑channel `{scale, M0, n,
  bias}` and per‑tensor activation `{scale, zero_point}`.
- Reports mAP for float vs INT8 → gates Phase 1.

### 1.2 Compiler / mapper (`sw/compiler`) — the HW/SW contract
A Python backend (a tiny, hand‑rolled NPU compiler) that takes the quantized ONNX graph and emits the
three artifacts the chip consumes:
1. **Descriptor list** — one record per fused layer (format in `02_ARCHITECTURE.md` §5.1), with op,
   dims, geometry, tiling, addresses, and pointers to bias/requant/LUT tables.
2. **Packed weight blob** — weights reordered into the **weight‑stationary load order** for the 16×16
   array (and optionally INT4‑packed), plus bias and `{M0,n}` tables, laid out for DMA.
3. **Activation LUTs** — 256‑entry tables for the network's activation(s) (LeakyReLU now; SiLU later).

Passes: graph import → **operator fusion** (conv+bias+requant+activation into one descriptor; conv+pool;
concat handling) → **tiling/cost model** (choose `Th×Tw`, channel tiles to balance weight reuse vs ABUF
fit) → **address assignment** (external‑memory layout for weights/activations/scratch) → **emit**.

### 1.3 Golden model (`sw/sim`) — the verification oracle
A **bit‑exact fixed‑point** model in numpy that implements *exactly* what the RTL does: INT8 conv with
INT32 accumulate, the `M0·2⁻ⁿ` rounding shift, zero‑point, saturation, LUT activation, maxpool,
upsample, concat‑with‑rescale, eltwise‑add, and the anchor decode. **Every RTL block is checked against
this**, and it must itself match the quantized ONNX‑runtime output within rounding. This is the single
most important piece of verification infrastructure — build it in Phase 1, before any RTL.

### 1.4 Runtime / host driver (`sw/runtime`)
- Loads the packed weights + descriptor list into the data‑pump PSRAM; streams the input image; writes
  `CTRL.start`; waits on `user_irq`; reads raw head tensors; runs **sigmoid + box decode + NMS**;
  returns detections. Two targets: the **PicoRV32 firmware** (on‑chip orchestration + NMS) and a
  **host‑side Python** reference (for the FPGA prototype and bring‑up).

---

## 2. Verification (`dv/`)

**Principle: bit‑exact co‑simulation against the golden model at every level.**

| Level | Tool | What | Pass criterion |
|---|---|---|---|
| Lint | `verilator --lint`, `verible` | style/structural | clean |
| Unit | **cocotb + iverilog/verilator** | PE, array, requant, LUT, pool, upsample, line buffer, addr‑gen, DMA, sequencer | bit‑exact vs golden; randomized + directed; coverage |
| Layer | cocotb | one full conv/pool/concat layer through the integrated datapath | bit‑exact vs golden on real layer tensors |
| Subgraph | cocotb | conv→act→pool→concat under the sequencer | bit‑exact vs golden |
| **Network** | **Verilator** | full YOLOv3‑tiny → v4‑tiny inference on COCO images | bit‑exact vs golden; detections vs float within mAP budget; cycle count → roofline check |
| Formal | **SymbiYosys** | sequencer FSM, address generators, FIFO/handshake (no deadlock/overflow) | properties proven |
| Gate‑level | post‑PnR netlist + SDF | small inference | matches RTL |

**Why Verilator for the network level:** a full YOLO is millions of MACs; iverilog is too slow.
Verilator compiles the RTL to fast C++ so an end‑to‑end image runs in seconds–minutes. cocotb+iverilog
is reserved for unit/layer blocks where Python‑driven stimulus is convenient.

**Golden‑vector generation:** `sw/sim` dumps per‑block input/expected‑output vectors into `dv/golden`;
cocotb tests load them. Same model, same quantization → deterministic, reproducible.

**Coverage & CI:** functional coverage on the sequencer/op space; a scripted regression
(`scripts/regress`) runs lint + unit + a small end‑to‑end every change.

---

## 3. Physical design (`pd/`) — path to GDS

- **Flow:** **OpenLane2** (Yosys + OpenROAD), `sky130_fd_sc_hd`. **Hierarchical hardening**: harden the
  OpenRAM SRAM macros and (optionally) the MAC array as a macro, then the `argus_core` top, then drop
  into `user_project_wrapper`.
- **SRAM:** pre‑hardened **OpenRAM** macros (1rw1r, byte‑write) for WBUF/IBUF/ABUF; **DFFRAM** for small
  register files (descriptor RAM, pointers). Budget ~24 KB ⇒ ~4.8 mm².
- **Floorplan:** SRAM macros at the **periphery** near power straps; **MAC array centered**, fed from all
  sides; control/requant/LUT interstitial. Reserve met4/met5 for a **dense PDN**; **tie vccd1+vccd2 /
  vssd1+vssd2** to fight IR‑drop (the gating physical risk for a dense switching array).
- **Clock:** single ≤50 MHz domain from the Caravel PLL/DCO; GPIO‑link strobe domain crosses via async
  FIFO. CTS within the core domain; clock gating per buffer/array.
- **Signoff:** STA across PVT corners (target 50 MHz, accept 40 MHz on SRAM‑adjacent paths), **DRC**
  (magic/klayout), **LVS** (netgen), antenna, IR‑drop, density fill. **Caravel precheck + tapeout
  checks** must pass.
- **Caravel integration (`pd/caravel`):** fixed wrapper pins/area; connect Wishbone, `user_irq`, LA, and
  the GPIO‑link pads; respect the golden wrapper DEF/LEF exactly.

---

## 4. FPGA prototype (`fpga`) — pre‑silicon validation

Run **the same RTL** plus a synthesizable **data‑pump** (an external memory model + the GPIO‑link
protocol) on an FPGA with PSRAM/DRAM. Goals: validate the host↔chip protocol, the DMA, the descriptor
sequencer, and the firmware **against real hardware behavior and real timing before committing to
silicon** — and produce a **live object‑detection demo** (webcam → boxes) at the projected fps. The
FPGA build also de‑risks OpenLane by exercising the full design at speed.

---

## 5. Reproducibility

Everything is open and scripted: `scripts/` wraps quantization, golden‑vector generation, lint, unit/
network sim, formal, and the OpenLane hardening so a clean clone reproduces every artifact (sim
results, golden vectors, hardened GDS) with the open toolchain listed in `00_PROJECT_PLAN.md` §6.
Large binaries (`.pt/.onnx/.gds`) are git‑ignored and tracked by pointer/build recipe, not committed.
