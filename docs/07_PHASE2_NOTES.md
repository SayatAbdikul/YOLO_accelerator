# Argus-130 — Phase 2 Notes & Session Handoff

Phase 2 = the RTL **compute core** (PE → 16×16 array → requantize → LUT →
secondary ops), each block bit-exact against the Phase-1 numpy oracle
(`sw/argus`). This documents the verification flow, what is built and proven,
and what remains.

---

## 1. Verification flow (decided this phase)

The doc-04 plan named **cocotb + iverilog** for unit DV. On this machine cocotb
installs (2.0.1) but Verilator's `--timing` (needed for `#` delays) requires a
C++20 `<coroutine>` header that **g++ 9.4 lacks**, and a fresh cocotb major
version is an avoidable moving part on a tape-out project. So the DV backbone is:

- **Golden-vector co-simulation.** `dv/export_vectors.py` replays the oracle's
  own stimulus (`argus.fixed` / `argus.ops`) and writes inputs + expected
  outputs as `$readmemh` hex into `dv/unit/vectors/` (gitignored, regenerable).
  Self-checking **SystemVerilog** testbenches in `dv/unit/` load them and assert
  the RTL reproduces them exactly.
- **Primary simulator: iverilog** (event-driven, native `#` delays). It compiles
  the package + automatic functions fine.
- **Lint gate: `verilator --lint-only -Wall`** per module (stricter than
  iverilog; validates the synth path for yosys/OpenLane and the future network
  sim).
- **Verilator** is reserved for the **network-level** sim later, driven by a
  clocked C++ harness (no `--timing` needed there).
- This satisfies doc-04's principle ("bit-exact co-sim vs the golden model at
  every level") via archived vectors; cocotb stays installed if a later
  control-heavy block (sequencer FSM) wants Python-driven randomized stimulus.

**RTL coding convention (toolchain-driven):** iverilog 10.3 lacks the
`always_comb` / `always_ff` keywords, so RTL uses classic **`always @*`**
(combinational) and **`always @(posedge clk or negedge rst_n)`** (sequential) —
all accepted by iverilog, Verilator, and yosys. Package params are copied to a
module-local `localparam` before use in generate-loop indexed part-selects
(iverilog won't treat a package localparam as constant there).

Run it all: **`bash scripts/run_rtl_units.sh`** (lint → export vectors → run TBs).

---

## 2. Delivered & proven (bit-exact, all PASS)

`rtl/core/`:

| Block | File | Mirrors (oracle) | Test | Coverage |
|---|---|---|---|---|
| Fixed-point primitives | `argus_pkg.sv` (`srdhm`/`rdbpot`/`mbqm`) | `argus.fixed` | `tb_fixed` | 12 144 SRDHM edge-pairs, all 32 RDBPOT exponents, 40 000 MBQM |
| Requantize unit | `requantize.sv` | `argus.ops.requantize_per_channel` | `tb_requantize` | 20 000 per-channel (acc,bias,M0,n,z) |
| PE (WS INT8 MAC) | `pe.sv` | doc 02 §2.3 | `tb_pe` (A) | 60-cyc MAC + activation passthrough |
| K-deep column | `pe_col.sv` | `argus.ops` dot product | `tb_pe` (B) | 256 trials × 16-deep, vs numpy |
| **16×16 systolic array** | `mac_array.sv` | `argus.ops.conv2d_int8` (GEMM) | `tb_mac_array` | 64 positions × 16×16, skew/deskew, `out_valid` |
| Activation LUT | `act_lut.sv` | `argus.ops.apply_lut` | `tb_act_lut` | all 256 codes, LeakyReLU table |
| Maxpool (window max) | `maxpool_win.sv` | `ops.maxpool_int8` | `tb_secondary` | 2 000 windows, INT8_MIN pad |
| Eltwise add | `eltwise_add.sv` | `ops.eltwise_add_int8` | `tb_secondary` | 8 000 (TFLite scale-align) |
| Concat rescale (lane) | `concat_rescale.sv` | `ops.concat_rescale` | `tb_secondary` | 8 000 (M ≷ 1) |
| **Conv compute tile** | `conv_tile.sv` | `apply_lut∘requant∘conv2d` | `tb_conv_tile` | 16→16 conv, 32 positions |

Key facts established:
- **The gemmlowp requantize is bit-exact in RTL.** `srdhm` uses the
  truncate-toward-zero divide (not a plain arithmetic shift) and the sign-aware
  nudge; `rdbpot` uses the negative-number threshold bump. This was Phase-1
  fact #1 (the single most bit-critical block) — now reproduced in hardware.
- **The requant unit consumes the compiler's `[bias, M0, n]` table directly**
  (`n` = right shift = −shift; conv `M ∈ (0,1)` ⇒ `shift ≤ 0`, no left shift).
  It carries a 33-bit `acc+bias` and exposes an `ovf` flag (Phase-1 fact #3 says
  it never trips for real layers).
- **The PE is a 1-stage registered MAC** (`psum_out <= psum_in + a_in*w_reg`,
  `a_out <= a_in`); the **descending-psum dot product** down a 16-deep column
  matches numpy exactly for static inputs.
- **The 16×16 systolic array streams a tiled GEMM bit-exact.** Activation row *k*
  is skewed in by *k* cycles, partial sums accumulate down each column, and
  column outputs are deskewed (column *j* delayed *N−1−j*); a full output-channel
  vector emerges per streamed position at latency **L = K+N−1 = 31**. `in_valid`
  is delayed by the same L → `out_valid`, so the consumer needs no latency
  knowledge (and the TB's `out_valid`-gated capture would fail on a wrong L).
  Weights parallel-load (`w_load`) from WBUF and hold stationary.
- **Secondary-op compute blocks are bit-exact.** `maxpool_win` (window max with
  the INT8_MIN −∞ sentinel for padding), `eltwise_add` (TFLite scale-aligned,
  `(code−z)<<20` then three `mbqm`), `concat_rescale` (per-lane `mbqm(x−z_in)+z_out`,
  M = s_in/s_out possibly ≥ 1 → the left-shift path, now proven). `mbqm` verified
  for **both** shift directions (48 000 vectors incl. M ≥ 1). `upsample`/`slice`
  are pure addressing (index replication / strided channel read) → realized in the
  address generators (Phase 3), no arithmetic datapath.
- **The compute tile composes the blocks end-to-end** (`conv_tile`): array →
  per-channel `requantize` → `act_lut` reproduces
  `apply_lut(requantize_per_channel(conv2d_int8(...)))` bit-exact for a 16→16
  conv (single array pass; multi-pass ABUF accumulation is Phase-3 dataflow).
- Lint clean under `-Wall` (sign-extensions made explicit; leaf-stage
  `UNUSEDPARAM`/`UNUSEDSIGNAL`/`GENUNNAMED` suppressed — shared params,
  single-column `a_out`, unnamed generate-if).

Opcodes in `argus_pkg` mirror the frozen `descriptor.py` OP enum (incl.
`OP_SLICE=7`). Datapath params: `ARRAY_N=ARRAY_K=16`, `ACT_W=W_W=8`, `ACC_W=32`.

---

## 3. Phase-2 compute core: COMPLETE

Every compute-core RTL block is built and **bit-exact vs `argus.ops`**, lint
clean, all under one `bash scripts/run_rtl_units.sh` regression (7 TBs PASS).
The MAC + requant + activation datapath — the arithmetic heart of the
accelerator — is proven in hardware against the same oracle that passed the
Phase-1 mAP gate.

**Next (Phase 3 — RTL memory + conv dataflow):** what the compute core needs to
run real layers end-to-end:
1. **ABUF accumulator banks** — accumulate `mac_array` column sums across the
   multi-pass reduction (k-taps × ic-tiles) before requant. `conv_tile` proves
   the single-pass case; this generalizes it to Cin > 16 and K > 1.
2. **Line buffers + window former** for 3×3 / pool windows; **address generators**
   for stride, asymmetric SAME pad, nearest upsample (index replication), channel
   slice (route-group base offset), concat placement.
3. **WBUF/IBUF buffering + DMA** over the generic memory port (GPIO data-pump).
4. Then bit-check a **full golden layer** (`dv/golden/nano_yolo` →
   `tiny_yolov3`/`yolov4_tiny`) through the integrated dataflow.

---

## 4. Carry-forward (from Phase 1, into the RTL contract before freeze)
- **Descriptor v0.1 items** still owed: asymmetric `SAME` pad (begin+end
  encoding) and `lut_addr` (both fit the 73 reserved bits). `OP_SLICE` is in the
  enum. These bite at the **sequencer** (Phase 4), not the compute core.
- The array + secondary ops + tile integration close the compute-core scope
  (task list #21, #23, #24). Then Phase 3 = RTL memory + conv dataflow
  (line buffers, address generators, DMA, buffer banking).
