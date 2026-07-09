# Argus‑130 — Microarchitecture

The complete hardware design and the reasoning behind each choice. This is the "thoroughly analyze
and decide the best option" document. Decisions are summarized in [`05_DECISION_LOG.md`](05_DECISION_LOG.md);
here we develop them. Everything obeys [`01_CONSTRAINTS.md`](01_CONSTRAINTS.md).

---

## 0. Design philosophy: bandwidth‑first

The binding constraint is **off‑chip bandwidth (~40–80 MB/s), not compute.** SKY130 SRAM is also
scarce (~5 KB/mm²). Therefore the architecture optimizes, in priority order:

1. **Minimize bytes crossing the chip boundary per frame.** ⇒ weight‑stationary dataflow (each weight
   crosses once/frame and is reused across a whole feature‑map tile); keep activations on‑chip when
   they fit; spill only when forced.
2. **Minimize on‑chip SRAM.** ⇒ small array (256 MAC), tile aggressively, accumulate locally.
3. **Minimize control complexity** (open‑tool PnR risk, verification cost). ⇒ a clean systolic array +
   a descriptor‑driven sequencer; push data‑dependent work (NMS) to firmware.
4. *Then* maximize compute utilization within those limits.

This is the opposite of a cloud/TPU mindset (FLOP‑first). It is the correct mindset for this vehicle,
and it is exactly what the Eyeriss data‑movement model implies (DRAM access ≈ **200×** the energy of a
MAC; on‑chip SRAM ≈ 6×; local reuse ≈ 1×).

---

## 1. Top‑level block diagram

```
                            ┌──────────────────────── Caravel harness ───────────────────────┐
   External data‑pump       │  PicoRV32 mgmt core  ── Wishbone(32b) ──▶ CSRs                   │
   (FPGA/MCU + PSRAM,        │       │  ▲  user_irq                                            │
    holds model+activations) │       │  │                                                      │
        ▲   │  GPIO link     │  ┌────┴──┴──────────────────  argus_core  ───────────────────┐ │
        │   │ (16b src‑sync, │  │                                                            │ │
        │   ▼  ~40–80 MB/s)  │  │  ┌──────────┐   descriptors   ┌───────────────────────┐    │ │
   ┌────┴─────────────┐      │  │  │ GPIO I/F │◀──────────────▶│  DESCRIPTOR SEQUENCER  │    │ │
   │  DMA engine      │◀────────▶│ + DMA arb │                 │  (tiled loop nest,     │    │ │
   │ (ext↔on‑chip)    │      │  │  └────┬─────┘                 │   address generators)  │    │ │
   └───┬────┬─────┬───┘      │  │       │ fills/drains          └───────┬───────────────┘    │ │
       │    │     │          │  │       ▼                                │ ctrl               │ │
       ▼    ▼     ▼          │  │  ┌─────────┐ ┌─────────┐         ┌─────▼──────┐             │ │
   ┌──────┐┌──────┐┌──────┐  │  │  │  WBUF   │ │  IBUF   │         │ secondary  │             │ │
   │ WBUF ││ IBUF ││ ABUF │  │  │  │ weights │ │ activ.+ │         │ ops:       │             │ │
   │(8KB) ││(8KB) ││(8KB) │  │  │  │ (2×buf) │ │ linebuf │         │ maxpool/   │             │ │
   └──┬───┘└──┬───┘└──▲───┘  │  │  └────┬────┘ └────┬────┘         │ SPPF,      │             │ │
      │       │       │      │  │       │  weights  │ activations  │ upsample,  │             │ │
      │  ┌────▼───────▼──────────────────────────┐ │              │ concat,    │             │ │
      │  │    16×16 WEIGHT‑STATIONARY PE ARRAY    │ │              │ eltwise‑add│             │ │
      │  │  (256 INT8 MAC, INT32 psum per col)    │ │              └─────┬──────┘             │ │
      │  └───────────────────┬───────────────────┘ │                    │                    │ │
      │                      │ INT32 partial sums   │                    │                    │ │
      │              ┌───────▼────────┐  ┌──────────▼─────────┐          │                    │ │
      └──────────────│  ACCUMULATOR   │  │  REQUANTIZE UNIT   │          │                    │ │
                     │  BANKS (ABUF)  │─▶│ +bias, M0·2⁻ⁿ rnd, │──┐       │                    │ │
                     │  INT32         │  │ +zp, saturate→INT8 │  │       │                    │ │
                     └────────────────┘  └────────┬───────────┘  │       │                    │ │
                                                   ▼              ▼       ▼                    │ │
                                          ┌──────────────────────────────────┐                │ │
                                          │   LUT ACTIVATION (LeakyReLU/ReLU/ │  → IBUF/ABUF    │ │
                                          │   ReLU6/SiLU/sigmoid, 256‑entry)  │     or DMA out  │ │
                                          └──────────────────────────────────┘                │ │
                                          └──────────────────────────────────────────────────┘ │
                            └─────────────────────────────────────────────────────────────────┘
```

Data path summary: **DMA** moves weights/activations between the external data‑pump and on‑chip
**WBUF/IBUF/ABUF**; the **sequencer** runs the tiled conv loop, streaming activations from IBUF past
**weight‑stationary** PEs; INT32 psums accumulate in **ABUF**; on tile completion they pass through
**requantize → LUT activation** and back to IBUF (for the next layer, if it fits) or out via DMA;
**secondary ops** (pool/upsample/concat/add) operate on the same buffers; the **PicoRV32** sets up
descriptors and does **NMS/decode** at the end.

---

## 2. Numeric format & the PE  *(see PE rationale in §2.3)*

### 2.1 Quantization scheme — TFLite/gemmlowp INT8 (industry standard)
- **Activations:** INT8, **asymmetric** (per‑tensor `scale`, `zero_point`), range [−128,127].
- **Weights:** INT8, **symmetric, per‑output‑channel** (`scale[oc]`, `zero_point = 0`), range [−127,127].
  *Per‑channel is mandatory* for YOLO accuracy.
- **Accumulate:** INT32.
- **Requantize** INT32→INT8 with the gemmlowp recipe, computed offline **per output channel**:
  - effective multiplier `M = (s_in · s_w[oc]) / s_out`, with `0 < M < 1`.
  - decompose `M = M0 · 2⁻ⁿ`, `M0 ∈ [0.5,1)` as Q0.31 int32, `n` = right‑shift.
  - hardware: `acc += bias[oc]` → `SaturatingRoundingDoublingHighMul(acc, M0)` →
    `RoundingDivideByPOT(·, n)` → `+ zero_point_out` → **saturate to INT8**.
- This scheme is exactly reproducible in the numpy golden model, so RTL↔golden is **bit‑exact**.

### 2.2 Why INT8 (and an INT4‑weight upgrade path)
INT8 is the sweet spot: ~1–2 pt mAP drop on LeakyReLU YOLOs, cheap multiplier, full toolchain support.
Because **weight traffic dominates** the bandwidth budget, the PE and weight buffer are designed so a
later **INT4‑weight mode** (INT4 weight × INT8 activation, decoded to INT8 at WBUF load) can **halve**
the dominant traffic — the highest‑leverage future optimization. INT8 is the committed baseline.

### 2.3 PE microarchitecture
Each PE: one **8×8 signed multiplier → INT32 adder → accumulator register**, plus systolic
pass‑through registers for the streamed activation and (during load) the weight.

```
       a_in (act, 8b) ──┬─────────────▶ a_out (to PE on the right)
                        │
            w_reg (8b, stationary) ──┐
                        │            ▼
                        └──▶ [ 8×8 signed mult ] ──▶ [ +  ]──▶ psum_reg(32b) ──▶ psum_out (down)
                                                       ▲
                                psum_in (from PE above)┘
```

- **Weight‑stationary:** `w_reg` is loaded once per weight tile and held; activations stream left→right;
  partial sums accumulate **down each column** (output‑channel) into the column's INT32 accumulator.
  This is the TPU/Gemmini‑WS structure with column accumulation (the output‑stationary trick that kills
  psum movement to SRAM).
- **Pipeline:** the 8×8 multiply is comfortably < 1 clock at 50 MHz in `sky130hd` `[est]`, but the
  multiply→add path is registered (1 stage) so the array makes timing with margin; deepen if STA needs.
- **1 MAC/PE/cycle.** Array = 256 MAC/cycle = 12.8 GMAC/s @ 50 MHz.

---

## 3. Dataflow — weight‑stationary convolution as tiled GEMM

### 3.1 The mapping
Convolution is computed as an **implicit GEMM** without a separate im2col buffer: the line buffers
present the 3×3 (or 1×1) window, and the loop nest iterates so that a **tile of weights stays
resident** while **all output spatial positions that use it stream through**.

Array dimensions:
- **Columns = output‑channel tile `Tn = 16`** (each column accumulates one output channel's psum).
- **Rows = input‑channel/reduction tile `Tk = 16`** (each row feeds one reduction term; the array sums
  16 partial products per cycle down... — see note).

Loop nest (conceptual), for one conv layer with `Cin` input ch, `Cout` output ch, kernel `K×K`,
output `Hout×Wout`:

```
for oc_tile in range(0, Cout, Tn):           # 16 output channels at a time
  for k in range(K*K):                        # kernel taps (3×3 ⇒ 9; 1×1 ⇒ 1)
    for ic_tile in range(0, Cin, Tk):         # 16 input channels at a time
        load W[oc_tile, ic_tile, k]  into the 16×16 array   # WEIGHT‑STATIONARY load
        for (y,x) in output_tile:             # stream all spatial positions of the tile
            feed activation column A[ic_tile, y, x, k] ;  accumulate into ABUF[oc_tile, y, x]
  # oc_tile complete across all ic & k  →  requantize+activation  →  store
```

- **Weight reuse:** each loaded 16×16 weight tile is reused across the **entire output spatial tile**
  (hundreds–thousands of positions) before reloading — so weights stream from off‑chip **once per
  frame**, the whole point of the design.
- **psum locality:** partial sums for the output tile live in **ABUF on‑chip** and are accumulated in
  place across the `k` and `ic_tile` loops — **no psum ever leaves the chip**, and psum SRAM is bounded
  by the output‑tile size (output‑stationary‑style).
- **1×1 conv** (pointwise, heavy in CSP/ELAN blocks) is the degenerate `K=1` case → pure GEMM, peak
  efficiency.
- **3×3 conv** uses the line buffers to form windows; `K*K=9` reduction passes over the tile.
- **stride 2** handled by the address generator (output positions step by 2 in the input).

### 3.2 Tiling & buffer sizing (the SRAM budget, worked)
Output spatial tile chosen so ABUF fits. With `Tn=16` output channels and an output tile of, e.g.,
**`Th×Tw` spatial positions**, ABUF must hold `16 × Th×Tw × 4 B` (INT32). For `8 KB` ABUF →
`16 × Th×Tw × 4 ≤ 8192` ⇒ `Th×Tw ≤ 128` (e.g., a 16×8 or 32×4 spatial tile). Larger tiles ⇒ more
weight reuse but more ABUF. We pick tiles per layer in the **compiler** to balance reuse vs. fit.

| Buffer | Size (tape‑out) | Holds | Notes |
|---|---|---|---|
| **WBUF** | ~8 KB | current + next weight tile (double‑buffered) | prefetch hides DMA latency |
| **IBUF** | ~8 KB | input activation tile + 3 line buffers for 3×3 windows | full‑width band of rows preferred to reuse line buffers |
| **ABUF** | ~8 KB | INT32 psums for the output tile (Tn × Th×Tw) | output‑stationary accumulation |
| **Total** | **~24 KB** | | ~4.8 mm² OpenRAM (within budget) |

Each buffer is a small OpenRAM bank (or two) plus DFFRAM for tiny pointers/registers. Banking gives
the DMA and the array independent access (1rw1r macros help here).

### 3.3 Why weight‑stationary (and not the alternatives)
| Dataflow | Off‑chip weight traffic | psum SRAM need | Control | Verdict for us |
|---|---|---|---|---|
| **Weight‑stationary (+OS accum)** | **once/frame (min)** | small (output tile) | low | **chosen** |
| Output‑stationary (pure) | weights re‑streamed per output tile | smallest psum | low | more weight traffic — bad on our BW |
| Row‑stationary (Eyeriss) | low | moderate, needs per‑PE RF + multicast NoC | **high** | best energy, but NoC/area/control we can't afford at 130 nm |
| No‑local‑reuse (DianNao) | high | very high BW buffer | low | maximizes the thing we lack |

Weight‑stationary uniquely minimizes our **binding** resource (off‑chip bytes) while keeping psum SRAM
small and control simple. (Reasoning corroborated by the Eyeriss taxonomy and Gemmini's WS+OS template.)

---

## 4. Secondary operators (on‑chip, around the array)

All target‑model ops are supported so the network runs **end‑to‑end** without host round‑trips between
layers:

| Op | Implementation | For |
|---|---|---|
| **Requantize** | per‑channel `M0·2⁻ⁿ` rounding + bias + zp + saturate (gemmlowp) | every conv |
| **Activation** | **256‑entry LUT** over INT8 → INT8, programmable | LeakyReLU (v3/v4‑tiny), ReLU/ReLU6, **SiLU/sigmoid** (v5/v8 stretch) |
| **Maxpool** | windowed max with line buffers; stride‑2 **and 5×5** (for SPPF) | v3/v4‑tiny pool; v5/v8 SPPF |
| **Upsample** | nearest‑neighbor 2× (index replication) via address gen | FPN/PAN neck |
| **Concat / route** | DMA/address‑level channel concatenation with **per‑input rescale** to a common scale | route layers, C2f/CSP |
| **Element‑wise add** | scale‑aligned INT8 add + requant | residual (v4‑tiny CSP, v5/v8) |
| **Detection decode + NMS** | **firmware on PicoRV32** (data‑dependent, control‑heavy) | head post‑processing |

**The LUT activation is a key decision:** one cheap 256‑entry table makes the activation function
*programmable*, so the same silicon runs LeakyReLU‑based v3/v4‑tiny **and** SiLU‑based v5n/v8n (load a
SiLU table) — future‑proofing without a SiLU‑specific datapath. The compiler folds the activation into
the post‑requant stage.

**Why NMS in firmware, not hardware:** NMS is iterative, data‑dependent, and low‑throughput — a poor
fit for fixed‑function logic and a verification hazard. The PicoRV32 handles it on the few hundred
candidate boxes per frame in negligible time relative to the conv backbone. The hardware emits the raw
head tensors (and optionally pre‑decoded boxes); firmware does sigmoid/decode/NMS. Clean split.

---

## 5. Control: descriptor‑driven sequencer

A **layer‑descriptor list** is the HW/SW contract. The compiler emits a list; the **sequencer** executes
it; the PicoRV32 only kicks it and handles end‑of‑frame post‑processing. This is lower‑overhead than
CPU‑drives‑every‑step and far simpler than a full ISA.

### 5.1 Descriptor (v0 draft — frozen in Phase 1)
Each descriptor is a fixed‑size record in a small on‑chip descriptor RAM (filled via Wishbone/DMA):

| Field | Bits `[draft]` | Meaning |
|---|---|---|
| `op` | 4 | CONV / DWCONV(reserved) / MAXPOOL / UPSAMPLE / CONCAT / ELTADD / ACT |
| `Cin, Cout` | 12+12 | channel counts |
| `Hin, Win, Hout, Wout` | 4×12 | spatial dims |
| `K, stride, pad, dilation` | 3+2+2+2 | conv geometry |
| `act_lut_sel` | 2 | which activation table |
| `in_addr, w_addr, out_addr` | 3× ext‑addr | external‑memory base addresses |
| `bias_addr, req_addr` | 2× ext‑addr | per‑channel bias and {M0,n} tables |
| `tile_h, tile_w, tile_c` | 3× | tiling chosen by compiler |
| `flags` | 8 | residual‑add source, concat partner, last‑layer, irq‑on‑done, … |

The sequencer expands a descriptor into the tiled loop nest of §3.1, driving the address generators and
the DMA. On `irq‑on‑done`, it raises `user_irq` so firmware can run NMS / fetch results.

### 5.2 CSRs (Wishbone @ `0x3000_0000`)
`CTRL` (start/abort), `STATUS` (busy/done/error), `DESC_BASE`/`DESC_COUNT`, `CLK/PERF` counters,
`IRQ_EN`, `GPIO_LINK_CFG` (width, DDR, strobe polarity), `SCRATCH`. Kept minimal; the descriptor list
carries per‑layer config, not CSRs.

---

## 6. I/O & the external data‑pump

Because Caravel has **no fast memory**, the model + activations live in the **data‑pump's** PSRAM/DRAM
(an FPGA or MCU). Argus exposes an **internal generic memory port** (valid/ready, address+burst) so the
core is vehicle‑independent; two backends bridge it:

- **Caravel backend (tape‑out):** a **source‑synchronous parallel GPIO link** — 16 data + strobe +
  ready/valid + cmd, the **external device drives the data clock** (so we're limited by reliable
  signaling, not by the chip's pad‑driven clock). SDR ~20–40 MHz or DDR ⇒ **~40–80 MB/s**. The on‑chip
  **DMA** turns memory‑port requests into link transactions and fills/drains WBUF/IBUF/ABUF.
- **Standalone backend (portability):** the same memory port maps to an AXI4/Wishbone master to a real
  off‑chip PSRAM/HyperRAM controller — unlocking the compute‑bound regime (~6–12 fps).

The **128‑bit LA** bus is used for bring‑up/observability and as an alternate slow control path; the
PicoRV32 + Wishbone configure and start the engine and field `user_irq`.

---

## 7. Parameterization & scaling

The RTL is parameterized so one codebase covers multiple vehicles:

| Param | Tape‑out | Caravel‑Mini | Standalone |
|---|---|---|---|
| `ARRAY_N × ARRAY_K` | 16×16 (256 MAC) | 8×8 (64 MAC) | 32×32 (1024 MAC) |
| On‑chip SRAM | ~24 KB | ~8 KB | 128 KB+ |
| Memory backend | GPIO data‑pump | GPIO data‑pump | AXI to PSRAM/HBM‑lite |
| Area | ~7–8 mm² | ~2 mm² | die‑dependent |
| Peak @ clk | 12.8 GMAC/s @50 MHz | 3.2 GMAC/s | 51 GMAC/s @50 MHz |

`WEIGHT_BITS` (8→4) and `ACT_LUT_DEPTH` are also parameters. The **16×16 / 24 KB / GPIO** point is the
committed tape‑out configuration.

---

## 8. Clocking & power (physical intent — detailed in `04`)
- Single core clock domain (≤50 MHz) from the Caravel PLL/DCO divided output; the GPIO link uses the
  **externally‑supplied strobe** (async FIFO crossing into the core domain).
- **Clock gating** per buffer/array to cut power during DMA‑bound stalls (we *will* stall — bandwidth
  bound — so gating matters).
- **PDN:** tie `vccd1+vccd2` / `vssd1+vssd2`; dense met4/met5 grid; array in the center fed from all
  sides; SRAM macros at the periphery near power straps. **IR‑drop is the gating physical risk.**

---

## 9. Open architectural questions (resolved during Phases 1–3)
1. Exact tile shapes per layer — chosen by the compiler's cost model (reuse vs. ABUF fit). *Phase 1–3.*
2. Whether early high‑resolution layers need a **strided/“focus” pre‑pass** to shrink the first feature
   map before it hits the array (v5/v8 do this with a stem). *Phase 1.*
3. IBUF banking for line buffers vs. DMA concurrency. *Phase 3.*
4. INT4‑weight mode timing/area — prototype after the INT8 baseline closes. *Post‑M5.*
5. Whether to keep a tiny **fused‑layer** path (conv→act→pool fused without ABUF round‑trip) for the
   most common motif to cut activation spill. *Phase 4 stretch.*
