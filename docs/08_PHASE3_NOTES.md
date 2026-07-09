# Argus-130 — Phase 3 Notes & Session Handoff

Phase 3 = the RTL **memory + conv dataflow**: everything the proven Phase-2
compute core needs to run *real* layers end-to-end. The compute core
(`docs/07_PHASE2_NOTES.md`) proved the arithmetic for a single 16-deep array
pass; Phase 3 generalizes it to arbitrary `Cin`/`K`, forms convolution windows
from a feature map, and moves data over the off-chip link. Same oracle
(`sw/argus` numpy golden model), same flow (`bash scripts/run_rtl_units.sh`).

Phase-3 steps (planned):
1. **ABUF accumulator banks** — accumulate the array's per-pass column-sums over
   the `K²·⌈Cin/16⌉` reduction passes. ✅ **COMPLETE** (this doc, §1–§3).
2. **Window former + address generators** (im2col-in-hardware: strided taps,
   asymmetric SAME pad, nearest-upsample, channel-slice base offset). ✅
   **COMPLETE** (this doc, §5) — proven bit-exact vs `_im2col` and wired
   end-to-end into `conv_engine`. The *physical* IBUF (synchronous-read SRAM /
   line-buffer organisation) and **concat placement** (an output-side address)
   fold into step 3.
3. **IBUF/WBUF buffering + DMA** over the generic memory port (GPIO data-pump):
   (a) synchronous-read IBUF (`sram_sp`) + winform read-latency alignment ✅,
   (b) DMA **fill** engine + generic memory port + data-pump model ✅
   (this doc, §6); (c) output-side **result path** (OBUF write + **concat
   placement**) + DMA **drain-out** ✅ (this doc, §7); (d) **WBUF** +
   **weight double-buffering** ✅ (this doc, §8) — narrow WBUF DMA-filled, a
   shadow-buffered loader hides the weight-read behind compute. **Step 3
   COMPLETE.**
4. Bit-check a **full golden layer** through the integrated dataflow:
   (a) the **oc_tile loop** — a `Cout>16` conv layer, all blocks composed,
   ext→ext bit-exact ✅ (this doc, §9); (b) inter-layer **chaining** (layer N's
   output tensor re-fed as layer N+1's input) ✅ (this doc, §10); (c) **secondary
   ops** (pool/upsample/concat/eltadd) through the buffer path ✅ (this doc, §11);
   (d) a fitting `dv/golden` subgraph ✅ (this doc, §12). **Phase 3 COMPLETE.**

---

## 1. The multi-pass decomposition (why ABUF exists)

A conv's reduction is `Cin·K²` terms; the array reduces only **16** per pass
(`Tk=16` rows). So one conv output needs

    NPASS = K² · ⌈Cin/16⌉   passes

each a weight-stationary 16×16 GEMM producing a *partial* column-sum vector per
spatial position. ABUF holds the running **INT32** conv accumulator for every
position in the output tile and sums the partials in place (output-stationary):
partial sums never leave the chip (doc 02 §3.1). The loop nest (doc 02 §3.1):

```
for oc_tile:                       # 16 output channels  (array columns)
  for k in range(K²):              # kernel taps         (outer)
    for ic_tile in range(⌈Cin/16⌉):# 16 input channels   (inner)  → ONE PASS
      load W[oc_tile, ic_tile, k] into the array   (stationary)
      for pos in output_tile:      # stream every spatial position
        ABUF[pos] += array_colsum(pos)             # accumulate
  ABUF → requantize → activation → out             # once per oc_tile
```

The reduction index in `argus.ops._im2col` is ordered `ic·K² + (kh·KW+kw)`, so a
pass `(tap, ic_tile)` gathers the 16 reduction terms `{ic·K² + tap : ic ∈ tile}`
(strided, not contiguous). `dv/export_vectors.py` builds the passes exactly this
way and **asserts** the per-pass partial GEMMs re-sum to `conv2d_int8`'s output
before exporting — the vectors are self-validating.

---

## 2. The pass protocol (HW/SW contract for the Phase-4 sequencer)

`conv_engine` exposes a pass-level interface; the sequencer (Phase 4) drives it,
the TB stands in for it now. **Per pass:**

1. `en=0`; drive `w_bus` with the pass's 16×16 tile; pulse **`w_load`** (1 cyc) —
   parallel load, holds stationary.
2. Pulse **`pass_start`** with **`first_pass`** = (this is pass 0). Resets the
   output-position counter; latches `first_pass` → ABUF clears on pass 0, adds
   after.
3. `en=1`; stream **P** activation columns (`in_valid`, `a_vec`), then `in_valid=0`
   and hold `en` for **L=K+N−1=31** more cycles so the array pipeline drains.
   Every `out_valid` column-sum is accumulated into `ABUF[out_cnt++]`.

**Passes do not overlap.** A pass fully drains (the L-cycle bubble) before the
next `w_load`, so swapping the stationary weights never corrupts in-flight
outputs (their `out_valid` has already passed). After the **last** pass, pulse
**`drain_go`** with `n_pos=P`: the engine walks ABUF positions `0..P−1`, one per
cycle, each emitting that position's N requantized + LUT-activated INT8 codes
with `drain_valid`/`drain_pos`.

> **Throughput note.** Two distinct inter-pass costs. (1) The **L-cycle pipeline
> drain** is *inherent* to a single weight-stationary array — the next pass can't
> stream until the current pass's activations clear the array, so a second weight
> set cannot hide it (only a second array or cross-pass pipelining could). It
> costs `NPASS·L`: ~48% overhead at `P=64`, ~12% at `P≈256` (real tiles). (2)
> Sourcing weights from a *narrow* WBUF adds a `NWORDS`-cycle tile read per pass.
> **Weight double-buffering (step 3d, §8) hides cost (2)** — the read overlaps the
> prior pass's compute, collapsing the per-pass weight cost to a one-cycle swap —
> but not cost (1). Overlapping the drain with the next oc_tile's first pass
> remains a future option.

The requant params (`bias/M0/n` per channel), `z_out`, and the activation LUT are
held stable for the whole layer (loaded once); only `w_bus`/`a_vec` change per
pass. This matches what the descriptor carries (doc 02 §5.1).

---

## 3. Delivered & proven (bit-exact, all PASS, lint clean)

`rtl/core/`:

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| INT32 accumulator bank | `abuf.sv` | in-place Σ over passes (clear-on-first) | `tb_abuf` | 18 passes × 40 pos × 16 lanes |
| **Multi-pass conv datapath** | `conv_engine.sv` | `apply_lut∘requantize_per_channel∘conv2d_int8` for **Cin>16, K>1** | `tb_conv_engine` | Cin=32, 3×3, pad=1, zp≠0 → 18 passes × 64 pos |

Key facts established:
- **ABUF is a 1W/1R INT32 bank.** Write port = the array's deskewed column-sum
  stream (one position/cycle); `acc_first` clears (pass 0), else read-modify-add.
  Within a pass `acc_addr` is unique per cycle (positions stream `0..P−1`) → no
  RMW hazard; a position only recurs in the next pass, `P+` cycles later. No
  reset on the array (SRAM has none); `acc_first` initialises it. Modelled as a
  flop array for sim/lint; **physical design maps it to a 1R1W OpenRAM/DFFRAM
  bank** (doc 02 §3.2: ~8 KB = `Tn·Th·Tw` INT32, `Th·Tw ≤ 128`).
- **The first real convolution runs end-to-end in RTL.** `conv_engine` =
  `mac_array → ABUF → per-channel requantize → act_lut`, sequenced over the
  K²·⌈Cin/16⌉ passes, reproduces the chained oracle **bit-exact** for a padded
  Cin=32 3×3 conv with a non-zero activation zero-point at the borders. The
  accumulated ABUF value equals `conv2d_int8`'s INT32 output exactly because the
  per-pass partial GEMMs partition the same `Cin·K²` reduction.
- **`conv_engine` supersedes `conv_tile` for the general case;** `conv_tile`
  stays as the proven single-pass (NPASS=1) capstone. `conv_engine`'s drain path
  reuses the identical per-lane `requantize`+`act_lut` lanes.
- **Padding/zero-point is the window-former's job, not the engine's.** The pass
  activation columns already carry the border zero-point (here supplied by the
  exporter's `_im2col`); Phase-3 step 2 builds the HW that forms them from a
  feature map. The engine is pad-agnostic — it just accumulates columns.

Run all: `bash scripts/run_rtl_units.sh` → lint clean + **18 TBs PASS**.

---

## 4. Window former — im2col-in-hardware (step 2 delivered)

`rtl/core/winform.sv` turns a feature-map tile held in IBUF into the per-pass
activation-column stream `conv_engine` consumes — one 16-lane INT8 column per
cycle, in `_im2col`'s output-position order (`oy` outer, `ox` inner,
`pos = oy*Wout + ox`). For a pass `(tap=(kh,kw), ic_tile)` it emits, per output
position, the windowed source location

    iy = oy·stride + kh·dil − pt        ix = ox·stride + kw·dil − pl

reading IBUF word `ic_plane_base + iy·Win + ix` (channel-plane-major; lane k =
channel `ic_tile·16 + k`), and replacing **out-of-bounds** locations
(`iy<0 || iy>=Hin || ix<0 || ix>=Win`) with a runtime `pad_value`.

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **Window former** | `winform.sv` | `argus.ops._im2col` (any pad sentinel) | `tb_winform` | sym s1·3×3, **asym SAME s2·3×3**, pool sentinel, NN-2× upsample |
| **Integration** | (winform→conv_engine) | `apply_lut∘requantize_per_channel∘conv2d_int8` | `tb_conv_winform` | Cin=32 3×3 conv **from IBUF, no SW columns** |

Key facts established:
- **One pad input covers conv *and* maxpool.** The address generation is
  identical; only the border fill differs — `za` (activation zero-point) for
  conv, `INT8_MIN` for maxpool. `tb_winform` proves both against `_im2col` run
  with each sentinel.
- **Asymmetric SAME pad is handled by begin-pad + bounds.** Only the begin pads
  `pt,pl` enter the formula; the end pad is caught by `iy>=Hin` / `ix>=Win`
  (no explicit `pb`/`pr` term). The stride-2 K3 SAME_UPPER stem (`pad=(0,1)`) is
  in the suite — the descriptor-v0.1 carry-forward, now discharged.
- **SLICE is free addressing.** `ic_plane_base` is an arbitrary word offset, so a
  CSP route-group slice is just a shifted base (the `ict=1` sweeps exercise a
  non-zero base). **UPSAMPLE** is mode `WF_UP2` (`iy=oy>>1, ix=ox>>1`, never OOB).
- **The first conv runs end-to-end from a feature map in RTL.** `tb_conv_winform`
  wires `winform.col_vec → conv_engine.a_vec` / `col_valid → in_valid`: winform
  forms each of the 18 passes' windows straight from IBUF and the engine GEMMs +
  accumulates + requantizes them, reproducing `ce_y` bit-exact. winform's
  per-`(tap,ic_tile)` output is bit-identical to that pass's `ce_a` column, so
  the GEMM result is unchanged — proving the HW im2col matches the oracle's.
- **IBUF read is modelled combinational here** to isolate address correctness; a
  real synchronous SRAM just delays `col_valid`/`col_vec` by its read latency
  (a step-3 alignment, not a correctness change).

## 6. Memory subsystem — synchronous IBUF + DMA fill (step 3a/3b delivered)

The input side now runs on real on-chip SRAM, filled over the generic memory
port — no `$readmemh` shortcut into the buffer, no combinational-read model.

    data-pump ─mem-port(valid/ready,burst)─▶ dma_fill ─we/waddr/wdata─▶ IBUF
    IBUF(sram_sp, RD_LAT-registered) ─winform(RD_LAT-aligned)─▶ conv_engine

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **Sync-read SRAM** | `sram_sp.sv` | OpenRAM/DFFRAM 1W1R, registered read (RD_LAT) | (in capstones) | RD_LAT=1 IBUF |
| **DMA fill engine** | `dma_fill.sv` | mem-port burst read → buffer write port | `tb_dma_conv` | 128-word fill, source stalls |
| **Data-pump model** | `dv/.../mem_pump_model.sv` | external PSRAM behind the mem port (DV) | `tb_dma_conv` | periodic-bubble source |
| **Full input path** | (ext→DMA→IBUF→winform→conv) | `apply_lut∘requantize∘conv2d_int8` | `tb_dma_conv` | Cin=32 3×3 **from external memory** |

Key facts established:
- **IBUF is a synchronous-read SRAM (`sram_sp`), not a combinational model.** Read
  data for an address presented on cycle T returns `RD_LAT` cycles later (RD_LAT=1
  = the OpenRAM/DFFRAM registered-output case, the committed config). The
  synthesis flow swaps `sram_sp` for the hardened macro with identical timing, so
  the RTL stays bit-exact. `sram_sp` is 1W1R ("1rw1r"-class, doc 02 §3.2): the DMA
  fills it through the write port while the array reads through the read port.
- **winform is read-latency aware.** It presents `ib_addr` each issuing cycle and
  pipelines the `{valid,oob,pad,pos,last}` decision `RD_LAT` deep so every emitted
  column pairs with its own `ib_rdata`; `busy` now spans the issue sweep *plus*
  the in-flight read pipe. The interface is unchanged (no new ports); the SRAM's
  `re` is tied high by the instantiator. All four `_im2col` cases still pass
  through the registered read (`tb_winform` now drives a real `sram_sp`).
- **The DMA fill is backend-agnostic and stall-tolerant.** `dma_fill` issues one
  burst read on the generic memory port (valid/ready request + a valid/ready data
  stream) and writes each accepted beat into the buffer write port, one word/cycle.
  It holds `rd_req_valid` until the backend accepts, and advances *only* on an
  accepted data beat — so it tolerates an intermittent source (the GPIO link is
  slower than the core clock and WILL stall). The data-pump model injects a bubble
  every 4th cycle to prove this. Same engine fills WBUF (step 3d).
- **The first convolution runs from EXTERNAL memory.** `tb_dma_conv` loads the
  feature map into the data-pump model (not IBUF), DMA-fills IBUF over the memory
  port, then winform→conv_engine reproduces `ce_y` bit-exact — every hop in RTL,
  off-chip bytes in → INT8 codes out. The fill self-checks it wrote exactly
  `nct·Hin·Win` words.

## 7. Result path — OBUF placement + DMA drain (step 3c delivered)

The output side now closes the loop: a conv result computed on-chip is written to
a real output buffer and DMA-drained back to external memory — a full off-chip
round trip, no `$readmemh` shortcut into *or* out of any on-chip buffer.

    conv_engine ─drain─▶ out_stage(out_base + pos) ─▶ OBUF(sram_sp)
    OBUF ─▶ dma_drain ─memport(wr, valid/ready)─▶ external memory

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **Result placement** | `out_stage.sv` | OBUF write @ `out_base+pos` (concat placement) | `tb_dma_drain` | non-zero `out_base` |
| **DMA drain engine** | `dma_drain.sv` | buffer read → mem-port burst write (latency+backpressure) | `tb_dma_drain` | RD_LAT=1 src, stalling sink |
| **Full round trip** | (ext→…→conv→OBUF→drain→ext) | `apply_lut∘requantize∘conv2d_int8` = `ce_y` | `tb_dma_drain` | Cin=32 3×3, ext→ext bit-exact |

The data-pump model (`mem_pump_model`) is now **full-duplex** over one backing
`xmem` (read = fill source, write = drain sink), so the test fills from one region
and drains into another — the round trip is real, not two isolated halves.

Key facts established:
- **Concat placement is an output-side address, computed for free.** `out_stage`
  writes the drained N-lane codes to `OBUF[out_base + drain_pos]`. A route/concat
  layer joins several conv outputs along the channel axis by giving each producing
  oc_tile a different `out_base`, so its 16 channels land in the right slot of the
  joined tensor — no data copy. `tb_dma_drain` drains at a **non-zero** `out_base`
  (= `P`) to exercise the offset. (SLICE is the read-side mirror: winform's
  `ic_plane_base`.) `out_stage` is also the hook where a concat/eltwise output
  rescale (`concat_rescale.sv`) would later sit in the path.
- **The drain is NOT a mirror of the fill — it fights two problems at once.** Its
  source is a *registered-read* SRAM (data RD_LAT cycles after the address) **and**
  its sink (the link) *stalls*. `dma_drain` prefetches into a small skid FIFO and
  gates issue with a **credit** check: it starts a new read only when the word that
  read will produce (RD_LAT cycles later) is guaranteed a free FIFO slot —
  `(fifo occupancy + reads-in-flight) < depth`. That invariant makes overflow
  impossible (no dropped/duplicated words) while still issuing one read/cycle
  (1 word/cycle out) whenever the sink keeps up. FIFO depth ≥ RD_LAT+2 (steady
  occupancy RD_LAT+1); `FIFO_AW=2` (depth 4) covers the committed RD_LAT=1.
- **The write memory-port leg is symmetric to the read leg.** `dma_drain` issues a
  single burst write request (valid/ready), then streams data beats; the external
  model deasserts `wr_data_ready` 1-in-4 to prove the skid/credit logic tolerates
  a stalling sink. Backend-agnostic (GPIO data-pump or AXI/Wishbone master).
- **A conv result makes the full off-chip round trip, bit-exact.** `tb_dma_drain`
  loads the feature map into external memory, DMA-fills IBUF, runs the 18-pass conv,
  places the drain into OBUF, DMA-drains OBUF back to a fresh external region, then
  reads external memory back and compares each position's packed N codes to `ce_y`.
  Every hop in RTL; off-chip bytes in → INT8 codes out → off-chip bytes out.

## 8. Weight path — WBUF + double-buffering (step 3d delivered)

Weights now get the same treatment as activations: they live in an on-chip WBUF
(a second `sram_sp`) DMA-filled from off-chip, and a shadow-buffered loader feeds
the array — **with the proven `pe`/`mac_array`/`conv_engine` UNTOUCHED.**

    ext-mem ─memport(rd)─▶ dma_fill ─▶ WBUF ─▶ wbuf_loader(shadow) ─w_load─▶ array

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **WBUF** | `sram_sp.sv` (2nd inst) | OpenRAM/DFFRAM 1W1R, registered read | `tb_wbuf_conv` | 288-word weight store |
| **Double-buffered loader** | `wbuf_loader.sv` | narrow WBUF → shadow → 1-cyc parallel `w_load` | `tb_wbuf_conv` | 18 tiles, 0 swap stalls |
| **Full weight path** | (ext→DMA→WBUF→loader→array) | `apply_lut∘requantize∘conv2d_int8` = `ce_y` | `tb_wbuf_conv` | Cin=32 3×3, weights from ext mem |

Key facts established:
- **The invasive `pe`/`mac_array` rework was AVOIDED.** The array still latches its
  full 2048-bit tile in one parallel `w_load`. Because `N·W_W = 128 = DW`, each
  WBUF word is exactly one array reduction row, so a tile = `NWORDS=16` WBUF words.
  `wbuf_loader` streams those 16 words into a 2048-bit **shadow** register and
  commits it via the *existing* `w_load` — the shadow + the array's per-PE `w_reg`
  ARE the two buffers, so no second weight reg per PE and no serial shift load.
- **Double-buffering hides the weight-read, proven with 0 swap stalls.** While the
  array computes pass *i* out of its `w_reg`, `prep` streams pass *i+1*'s tile out
  of WBUF into the shadow (a read-valid pipeline, no skid FIFO — the shadow sink
  never stalls, unlike `dma_drain`'s). At the boundary `swap` commits in one cycle.
  The read (`NWORDS+RD_LAT`=17 cyc) overlaps `P+L`=95 cyc of compute, so
  `tb_wbuf_conv` asserts the shadow was ALREADY full at every swap (`stalls==0`) —
  the per-pass weight cost is the one-cycle swap, not the tile read. (This hides
  the *weight-read* bubble, not the L-cycle pipeline drain — see §2.)
- **One DMA engine fills both buffers.** `tb_wbuf_conv` reuses the single
  `dma_fill` with a write demux (`fill_wb`): feature map → IBUF, then 18 weight
  tiles (288 words) → WBUF, from disjoint external regions. Models the shared
  area-efficient DMA the Phase-4 sequencer will drive with fill descriptors.
- **The conv runs with weights from external memory, bit-exact.** `tb_wbuf_conv`
  is `tb_dma_conv` with the TB-driven `w_bus` replaced by the WBUF path; it still
  reproduces `ce_y` exactly — so the weight layout, the DMA, the loader, and the
  double-buffer swap sequencing are all correct. **Step 3 is now COMPLETE.**

## 9. Full layer — the oc_tile loop (step 4a delivered)

Step 4 (the Phase-3 → Phase-4 hinge) is the integration capstone: real layers run
through the whole dataflow, not one synthetic conv. **Step 4a** does the first and
foundational piece — the **oc_tile loop** — composing every block from §1–§8 to
run a *full* conv layer with `Cout>16` (multiple output-channel groups), ext→ext,
with **no new RTL**.

    ext ─DMA─┬▶ IBUF ─winform─▶ conv_engine ─drain─▶ out_stage ─▶ OBUF ─DMA─▶ ext
             └▶ WBUF ─wbuf_loader ─w_load────────────┘   (× Cout/16 oc_tiles)

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **Full conv layer** | (all of §1–§8 composed) | `apply_lut∘requantize∘conv2d_int8`, full `Cout` | `tb_layer_conv` | Cout=64 (4 oc_tiles), Cin=32 3×3, ext→ext |

Key facts established:
- **The oc_tile loop — doc-02 §3.1's OUTERMOST loop — now runs.** Every prior test
  produced one 16-channel group; a real layer has `Cout/16` groups. One physical
  16×16 array is time-multiplexed over them (what the Phase-4 sequencer will do):
  per oc_tile, NPASS weight-stationary passes accumulate in ABUF (re-cleared each
  group), then that group's 16 channels drain out. `tb_layer_conv` runs Cout=64 =
  4 oc_tiles × 18 passes = **72 weight tiles**, bit-exact for the whole layer.
- **Concat placement assembles the output tensor.** Each oc_tile drains through
  `out_stage` at base `oct·P`, so the 4 groups land disjoint in OBUF; one DMA
  burst then streams the whole `Cout/16·P` region to external memory. The result
  is the `[Cout/16, P, 16]` channel-plane-major tensor — **identical in layout to
  an IBUF image**, so a layer's output is directly a valid next-layer input (the
  basis for chaining, §10/4b).
- **Double-buffering holds across the whole 72-tile sequence, 0 stalls.** WBUF
  stores all 72 tiles (DMA-filled); `wbuf_loader` prefetches tile g+1 during tile
  g's compute — *including across oc_tile boundaries* (the next group's pass-0
  weights load during the current group's last-pass compute, before its drain).
  `tb_layer_conv` asserts `stalls==0` over all 72 swaps.
- **One DMA engine, both buffers, no new datapath.** The test reuses the single
  `dma_fill` (write-demuxed to IBUF then WBUF) and asserts exact fill counts
  (IBUF=128, WBUF=1152) and drain count (`Cout/16·P`=256). Step 4a adds **zero RTL
  modules** — it is purely an integration proof that 3a–3d compose into a layer.

## 10. Inter-layer chaining — the layer→layer round trip (step 4b delivered)

**Step 4b** proves the property §9 set up: a layer's drained output is directly a
valid next-layer input, with no repacking. Two conv layers run back-to-back through
the *entire* integrated dataflow, where layer 2's feature map is layer 1's
**hardware** output, re-fed through a second DMA round trip.

    L1: ext(in) ─DMA─▶ IBUF ─winform─▶ conv(oc_tile loop) ─drain─▶ OBUF ─DMA─▶ ext(out1)
    L2: ext(out1)─DMA─▶ IBUF ─winform─▶ conv(oc_tile loop) ─drain─▶ OBUF ─DMA─▶ ext(out2)
                  ▲ L1's drained tensor, read back verbatim as L2's feature map

| Block | File | Mirrors / checks | Test | Coverage |
|---|---|---|---|---|
| **2-conv chain** | (§1–§9 composed, ×2) | `layer2 ∘ layer1` bit-exact | `tb_chain_conv` | L1 Cin32→Cout64, L2 Cin64→Cout32, ext→ext→ext |

Key facts established:
- **Output-format == input-format, proven by re-feeding HW bytes.** L1 drains its
  `[Cout/16, P, 16]` tensor to external region `out1`; L2's IBUF DMA-fill sources
  *that exact region* (`isrc = out1`), no repack in between. A green run is the
  proof: the layout `out_stage` writes is byte-identical to what winform's
  channel-plane-major addressing expects to read. This is the layer→layer dataflow
  the Phase-4 sequencer will drive descriptor-by-descriptor.
- **The per-layer flow is now a reusable routine.** `run_layer(wsrc, isrc, outx)`
  factors the whole §9 sequence (DMA-fill IBUF + WBUF, prologue, oc_tile loop with
  double-buffered weights, drain, DMA-out) parameterized only by external base
  addresses; the TB invokes it twice (`il_*` counts, then `cl2_*`). That the *same*
  routine runs both a Cout=64 and a Cout=32 layer back-to-back, each bit-exact and
  each with 0 swap stalls, shows the datapath is genuinely layer-agnostic — exactly
  what the sequencer needs.
- **An intermediate checkpoint isolates producer from consumer.** The TB checks
  L1's drained region == `il_y` *before* running L2, so a chain failure localizes to
  one layer. Both pass: L1 reproduces `il_y`, and L2 reproduces
  `cl2_y = apply_lut(requant(conv2d(il_y_as_image)))` — the full composition
  `layer2 ∘ layer1`, every hop in RTL, ext→ext→ext.
- **Chain zero-point convention.** L2's input/pad zero-point is L1's output
  zero-point (`za2 = l_zout`) — the standard inter-layer contract (a layer's output
  quantization params are the next layer's input params). The exporter wires this
  through; L2's winform border pads use it.
- **Zero new RTL — again.** `tb_chain_conv` adds no module; it composes §1–§9 twice
  over disjoint external regions (in1 / wb1 / out1=in2 / wb2 / out2, all < xmem
  depth 4096). 4a proved one layer runs; 4b proves layers *compose*.

## 11. Step 4c — secondary ops through the buffer path (delivered)

The four non-GEMM ops, proven STANDALONE in step 2 / `tb_secondary`, now run
through the SAME integrated dataflow conv uses — minus the MAC array:

    ext(in) -DMA-> IBUF -winform-> sec_engine -drain-> out_stage -> OBUF -DMA-> ext(out)

New RTL (the only new modules this step):
- **`rtl/core/sec_engine.sv`** — the result-path analogue of `conv_engine` for the
  non-array ops. Consumes the same winform column stream and emits the same drain
  interface into `out_stage`, so it drops straight into the IBUF/OBUF/DMA harness.
  It wraps the three verified primitives (`maxpool_win`/`concat_rescale`/
  `eltwise_add`) N-lanes-wide behind a 2-bit mode select (`SEC_*`, kept distinct
  from the package's 4-bit descriptor `OP_*` opcodes — clashing names trip a
  verilator VARHIDDEN).
- **`rtl/core/sbuf.sv`** — the "small pool/eltwise drain path": an INT8 analogue
  of `abuf` (P×N INT8, 1W + combinational 1R, plain store).

Four ops, two drain styles:
- **POOL** (mode 0): winform runs WF_CONV with `pad_value=INT8_MIN` over the KH·KW
  pool taps; each tap-pass streams P columns and `sbuf` accumulates a per-lane
  RUNNING MAX (first pass loads, later passes `max()` via `maxpool_win` W=2 — the
  max analogue of `abuf`'s running INT32 sum). After the last pass, `drain_go`
  walks `sbuf` to OBUF. NO requant (maxpool preserves scale, `z_out = z_in`).
- **UP2** (1): winform runs WF_UP2 (1 pass); each formed column already IS the
  output, drained AS it streams. No buffer, no requant.
- **CONCAT** (2): one identity winform sweep per input; each column is rescaled to
  the common output scale (`concat_rescale`, per-tensor `M=s_in/s_out`) and drained
  AS it streams. CONCAT placement = the `out_stage` `out_base` the caller gives
  each input (adjacent channel-group slots) — no data copy.
- **ELT** (3): two identity sweeps. Sweep 1 stores operand A into `sbuf`; sweep 2
  reads A at the streaming column's position and adds operand B (`eltwise_add`,
  TFLite scale-aligned) — drained AS B streams.

Every op's drained tensor is the `[Cout/16, P, 16]` channel-plane-major layout a
conv layer emits, so the secondary ops chain too (§10's property). CONCAT/ELT
carry per-tensor MBQM params driven into `sec_engine`; `export_vectors.py`
cross-checks the integration vectors against `ops.{maxpool_int8, upsample_nn2x,
concat_rescale, eltwise_add_int8}`.

CAPSTONE **`tb_sec_path`**: all four ops ext→IBUF→winform→sec_engine→OBUF→ext,
bit-exact, ZERO array involvement — proving the buffer/DMA plumbing is op-generic
(what the Phase-4 sequencer needs). New `sp_/up_/cci_/eli_` vectors.

## 12. Step 4d — golden subgraph (delivered) — PHASE 3 COMPLETE

The Phase-3 capstone: a small heterogeneous CNN subgraph run end-to-end through
the integrated dataflow, with `conv_engine` AND `sec_engine` instantiated together
and chained layer-by-layer over mixed op types — the shape the Phase-4 descriptor
sequencer will drive.

nano_yolo proper does NOT fit the current (no-spatial-tiling) RTL — 7 of its 13
layers have P = Hout·Wout up to 1024 ≫ PMAX=128, and conv1 is Cin=3. So 4d uses a
fitting subgraph (every P≤64, channels mult of 16) exercising the same integrated
op set (conv / maxpool / upsample / concat / eltwise):

    x0(16,8,8)
     L1 conv 16->32 3x3 +LReLU  -> c1(32,8,8)   [conv_engine, 2 oc_tiles]
     L2 maxpool 2x2 s2          -> p2(32,4,4)   [sec_engine POOL]
     L3 conv 32->16 3x3 +LReLU  -> c3(16,4,4)   [conv_engine]
     L4 upsample2x              -> u4(16,8,8)   [sec_engine UP2]
     L5 eltwise(u4, c1[0:16])   -> e5(16,8,8)   [sec_engine ELT: residual skip + slice]
     L6 concat(e5, u4)          -> out(32,8,8)  [sec_engine CONCAT]

One winform/IBUF/OBUF/DMA harness feeds both engines; a drain MUX (`use_sec`)
selects which engine's result reaches `out_stage` per layer. The DAG edges are
just disjoint external regions re-read: the skip (L5 reads c1 back from its
region), the slice (L5's operand B = c1's first 16 channels = the first 64 words
of c1's region, a DMA source offset — no repack), and the fan-out (u4 feeds both
L5 and L6). Each layer's drain is checked bit-exact vs the oracle, so a failure
localizes to one layer; the final region == the whole subgraph.

CAPSTONE `tb_subgraph`: all six layers ext->ext, conv and secondary ops chained,
bit-exact. ZERO new RTL — composes 4a/4b (conv) + 4c (sec) behind the mux. This
closes Phase 3: the integrated memory + conv + secondary-op dataflow runs a real
multi-op subgraph end-to-end. (nano_yolo proper — with spatial tiling for P>128
and Cin<16 padding — is a Phase-4 concern.)

## 13. Next (Phase 4) + carry-forward
- **Carry-forward:** asymmetric SAME pad is **done** (§4). Remaining descriptor
  v0.1 items (`lut_addr` routing) bite at the **sequencer (Phase 4)**. `OP_SLICE=7`
  is in the enum; slice = winform with a shifted `ic_plane_base`.
- **Deferred optimization:** overlap the ABUF drain with the next oc_tile's first
  pass (cost (1) in §2's note); not needed for correctness.
