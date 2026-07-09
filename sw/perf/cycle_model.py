"""Argus-130 RTL-grounded cycle / performance model.

The Phase-1 roofline (`compiler._stats`) is an *idealized* bound: bytes/frame
divided by link bandwidth, plus a 256-MAC/cycle compute bound. It ignores three
things the actual RTL dataflow pays for, all of which this model accounts for:

  1. LINK SERIALIZATION — every external 128-bit word crosses the GPIO link as
     NF = DW/FLIT_W flits, and every DMA burst prepends control flits
     (CMD + ADDR + LEN = 1 + NA + NL, where ADDR/LEN are themselves multi-flit
     once EXT_AW/LEN_W exceed FLIT_W — see io_link §20).
  2. PARAM / LUT / DESCRIPTOR traffic — the chip fetches per-layer requant/sec
     param blocks, one 256-B activation LUT per conv, and the descriptor stream
     itself over the same link (the param-store, doc-09 §15).
  3. SPATIAL-TILING HALO RE-READS — when P = Hout*Wout > PMAX the sequencer
     tiles the output (conv_seq / sec_seq, §18-19) and re-fetches the haloed
     input band for every tile, so a conv layer reads MORE input than the bare
     activation tensor. This model replays the exact per-tile band geometry the
     RTL uses (load_lo/hi, rows_loaded/cols_loaded, op-specialized halo).

It is VALIDATED against cycle-accurate RTL ground truth: `tb_argus_nano` is
instrumented (perf counters) to report the real read/write word traffic for
five nano_yolo scenarios; `validate_against_rtl()` reproduces those totals.

The real-hardware projection then separates the link-bound time (traffic /
f_link) from the compute-bound time (MAC cycles / f_core) — the bandwidth-first
thesis made quantitative.
"""
from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from argus.graph import (ConvLayer, MaxPoolLayer, UpsampleLayer,  # noqa: E402
                         ConcatLayer, AddLayer, SliceLayer)

ARRAY_N = 16
ARRAY_K = 16
DW = 128                       # memory-port / buffer word width
PMAX = 128                     # max output-tile positions per pass-set
L_DRAIN = ARRAY_K + ARRAY_N - 1   # 31, systolic array fill+drain latency


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# --------------------------------------------------------------------------- #
#  link flit accounting                                                        #
# --------------------------------------------------------------------------- #
class Link:
    """GPIO data-pump link parameters (matches rtl/io/io_link.sv)."""

    def __init__(self, flit_w: int = 16, ext_aw: int = 16, len_w: int = 16,
                 f_link_hz: float = 15e6):
        self.flit_w = flit_w
        self.ext_aw = ext_aw
        self.len_w = len_w
        self.f_link = f_link_hz
        self.nf = DW // flit_w                              # data flits / word
        self.na = ceil_div(ext_aw, flit_w)                  # ADDR flits / burst
        self.nl = ceil_div(len_w, flit_w)                   # LEN  flits / burst
        self.ctrl = 1 + self.na + self.nl                   # CMD + ADDR + LEN

    def flits(self, words: int, bursts: int) -> int:
        """Total flits (down+up) to move `words` over `bursts` DMA bursts."""
        return words * self.nf + bursts * self.ctrl


# --------------------------------------------------------------------------- #
#  per-layer geometry + tiling (replicates conv_seq / sec_seq)                 #
# --------------------------------------------------------------------------- #
def _tile_steps(out_dim: int, tile: int) -> int:
    """RTL: untiled (one full pass) when tile==0 or tile>=out_dim."""
    return out_dim if (tile == 0 or tile >= out_dim) else tile


def _band(op: str, r0: int, n: int, k: int, s: int, pad: int, dil: int,
          in_dim: int):
    """One axis of the haloed input band for an output sub-range [r0, r0+n).
    Returns (loaded, full_width_flag-irrelevant) -> the count of input rows/cols
    actually fetched, after clamping to the real image edge."""
    if op == "UP2":
        g_lo = r0 >> 1
        g_hi = (r0 + n - 1) >> 1
    elif op in ("CONCAT", "ELT"):                  # identity: stride1 k1 pad0
        g_lo = r0
        g_hi = r0 + n - 1
    else:                                          # CONV / MAXPOOL: stride+halo
        g_lo = r0 * s - pad
        g_hi = (r0 + n - 1) * s + (k - 1) * dil - pad
    lo = max(0, min(g_lo, in_dim - 1))
    hi = max(0, min(g_hi, in_dim - 1))
    return hi - lo + 1


def input_fill_words(op: str, Cin: int, Hin: int, Win: int, Hout: int,
                     Wout: int, K: int, s: int, pad: int, dil: int,
                     tile_h: int, tile_w: int):
    """Total input words fetched across all spatial tiles for ONE input tensor,
    replaying the conv_seq/sec_seq per-tile haloed band fill. Returns
    (words, bursts)."""
    nct = ceil_div(Cin, ARRAY_N)
    th_step = _tile_steps(Hout, tile_h)
    tw_step = _tile_steps(Wout, tile_w)
    wtiled = (tw_step != Wout)
    words = 0
    bursts = 0
    r0 = 0
    while r0 < Hout:
        th = min(th_step, Hout - r0)
        rows = _band(op, r0, th, K, s, pad, dil, Hin)
        c0 = 0
        while c0 < Wout:
            tw = min(tw_step, Wout - c0)
            cols = _band(op, c0, tw, K, s, pad, dil, Win)
            if wtiled:
                # 2-D band: one burst per loaded row, per channel-tile
                words += nct * rows * cols
                bursts += nct * rows
            else:
                # full-width fast path: one contiguous burst per channel-tile
                words += nct * rows * Win
                bursts += nct
            c0 += tw_step
        r0 += th_step
    return words, bursts


def _drain(noct: int, Hout: int, Wout: int, tile_h: int, tile_w: int):
    """Output drain words + bursts. Total words == noct*Hout*Wout regardless of
    tiling; bursts depend on tiling (per-oc, per-tile, per-row when W-tiled)."""
    th_step = _tile_steps(Hout, tile_h)
    tw_step = _tile_steps(Wout, tile_w)
    wtiled = (tw_step != Wout)
    words = noct * Hout * Wout
    bursts = 0
    r0 = 0
    while r0 < Hout:
        th = min(th_step, Hout - r0)
        c0 = 0
        while c0 < Wout:
            tw = min(tw_step, Wout - c0)
            bursts += noct * (th if wtiled else 1)   # per-row bursts when W-tiled
            c0 += tw_step
        r0 += th_step
    return words, bursts


# --------------------------------------------------------------------------- #
#  per-layer + whole-net analysis                                              #
# --------------------------------------------------------------------------- #
def _op_name(L) -> str:
    return {ConvLayer: "CONV", MaxPoolLayer: "MAXPOOL", UpsampleLayer: "UP2",
            ConcatLayer: "CONCAT", AddLayer: "ELT", SliceLayer: "SLICE"}[type(L)]


def analyze_layer(L, d, shapes, mm) -> dict:
    op = _op_name(L)
    _, Cout, Hout, Wout = shapes[L.name]
    _, Cin, Hin, Win = shapes[L.inputs[0]]
    noct = ceil_div(Cout, ARRAY_N)

    if op == "SLICE":
        # CSP route-group: a pure channel-subset VIEW of the producer at an
        # offset (descriptor folds into the consumer's base-addr). Zero link
        # traffic, zero compute — the consumer reads the sliced region directly.
        return dict(name=L.name, op=op, Cin=Cin, Cout=Cout, Hin=Hin, Win=Win,
                    Hout=Hout, Wout=Wout, K=1, stride=1, pad=0,
                    th=int(d.tile_h), tw=int(d.tile_w),
                    rd_words=0, rd_bursts=0, wr_words=0, wr_bursts=0,
                    macs=0, compute_cyc=0)
    K = int(getattr(d, "k", 1) or 1)
    s = int(getattr(d, "stride", 1) or 1)
    pad = int(getattr(d, "pad", 0) or 0)
    dil = int(getattr(d, "dilation", 1) or 1)
    th, tw = int(d.tile_h), int(d.tile_w)

    rd_words = 0
    rd_bursts = 0
    macs = 0
    compute_cyc = 0

    if op == "CONV":
        wb = mm["weights"][L.name]["bytes"]; rd_words += wb // (DW // 8)
        rd_bursts += 1
        pb = mm["params"][L.name]["bytes"]; rd_words += pb // (DW // 8)
        rd_bursts += 1
        rd_words += 256 // (DW // 8)              # one activation LUT
        rd_bursts += 1
        fw, fb = input_fill_words(op, Cin, Hin, Win, Hout, Wout, K, s, pad, dil, th, tw)
        rd_words += fw; rd_bursts += fb
        nct = ceil_div(Cin, ARRAY_N)
        npass = K * K * nct
        macs = Cout * Hout * Wout * Cin * K * K
        # ideal MAC cycles == macs/256; add the per-pass L drain bubble per tile
        n_htiles = ceil_div(Hout, _tile_steps(Hout, th))
        n_wtiles = ceil_div(Wout, _tile_steps(Wout, tw))
        compute_cyc = macs // (ARRAY_N * ARRAY_K) \
            + noct * npass * n_htiles * n_wtiles * L_DRAIN
    else:
        if op in ("CONCAT", "ELT"):
            pb = mm["params"][L.name]["bytes"]; rd_words += pb // (DW // 8)
            rd_bursts += 1
        # input fills: one band per input tensor (two for concat/elt)
        for nm in L.inputs:
            _, Ci, Hi, Wi = shapes[nm]
            fw, fb = input_fill_words(op, Ci, Hi, Wi, Hout, Wout, K, s, pad, dil, th, tw)
            rd_words += fw; rd_bursts += fb
        # secondary ops stream through the buffer path ~1 pos/cyc, no MAC array
        compute_cyc = noct * Hout * Wout + L_DRAIN

    wr_words, wr_bursts = _drain(noct, Hout, Wout, th, tw)
    return dict(name=L.name, op=op, Cin=Cin, Cout=Cout, Hin=Hin, Win=Win,
                Hout=Hout, Wout=Wout, K=K, stride=s, pad=pad, th=th, tw=tw,
                rd_words=rd_words, rd_bursts=rd_bursts,
                wr_words=wr_words, wr_bursts=wr_bursts,
                macs=macs, compute_cyc=compute_cyc)


# --------------------------------------------------------------------------- #
#  TB-clock-domain latency model (validates the model's CYCLE counts)          #
# --------------------------------------------------------------------------- #
# §21 pinned the model's TRAFFIC (words/flits/bursts) to RTL. This pins its
# LATENCY. In `tb_argus_nano` the io_link and io_link_dev share one clock, so
# the link runs at f_link == f_core (1 flit / core-cycle max) and the measured
# `cyc` is a single unified count. Regressing the five instrumented nano `cyc`
# totals against the model's (rd_words, wr_words, bursts) gives a STABLE linear
# law that reproduces every FULL net to <=1.5% (nano -1.4%, nano32 -0.0%,
# nano48 +0.2%, nano32w +0.0%); only the conv1-only `nanobig` subset is an
# outlier (its 8 H-tile conv restart overhead is off-trend, -13%).
#
# Each external word costs MORE than its NF data flits for two reasons, both
# read straight out of the RTL:
#   * io_link_dev injects a deliberate 1-in-4 backpressure stall (rd_bubble at
#     ph==3 / wr_bubble at ph==1) -> the NF=8 data flits of a word take ~NF*4/3
#     ~= 10.7 cyc, not 8;
#   * each word pays a fixed pipeline turnaround -- D_RDLD (load xmem) + io_link
#     L_RDOUT (word handoff) on reads, L_WPULL on writes.
# So read_word ~= 1(RDLD)+1(RDOUT)+NF*4/3+boundary ~= 13.1, write_word ~= 14.8,
# burst ~= (1+NA+NL)+idle ~= 6.9. CRUCIAL: the 4/3 stall and the per-word
# RDLD/RDOUT turnaround are DV-MODEL artifacts, NOT silicon -- the real source-
# synchronous link streams at f_link with a burst-capable far-end pump. These
# constants exist ONLY to reproduce the TB `cyc` (cycle-model validation); the
# silicon projection uses t_link = flits / f_link, floored by the on-chip FSM
# feed ceiling below (which the DV stall is irrelevant to).
TB_RD_WORD = 13.14      # core-cycles per read word  (RDLD+RDOUT+stall+boundary)
TB_WR_WORD = 14.80      # core-cycles per write word (WPULL+stall+boundary)
TB_BURST   = 6.87       # core-cycles per DMA burst  (CMD+ADDR+LEN+idle)


def tb_cycles(r: dict) -> float:
    """Predicted tb_argus_nano `cyc` (f_link==f_core, serial fill->compute->drain)
    from an analyze() result. Validated against the instrumented RTL to <=1.5%
    on full nets (see test_cycle_model)."""
    return (TB_RD_WORD * r["rd_words"] + TB_WR_WORD * r["wr_words"]
            + TB_BURST * (r["rd_bursts"] + r["wr_bursts"]) + r["compute_cyc"])


def fsm_flit_ceiling_hz(f_core_hz: float, nf: int) -> float:
    """Max sustainable link-flit rate the ON-CHIP io_link FSM can feed, with NO
    DV stall: a read word is D_RDLD(1) + NF data flits + L_RDOUT(1) = NF+2 core-
    cycles, so the FSM tops out at NF/(NF+2) flit / core-cycle. The link is the
    bottleneck (t_link = flits/f_link holds) only while f_link < this ceiling;
    above it the on-chip FSM, not the GPIO, sets the floor. At NF=8 the crossover
    is 0.8*f_core (e.g. 40 MHz for a 50 MHz core) -- far above the 15 MHz GPIO,
    so the bandwidth-first projection is safe by ~3x."""
    return f_core_hz * nf / (nf + 2)


def analyze(graph, cm, shapes, link: Link | None = None,
            f_core_hz: float = 50e6) -> dict:
    link = link or Link()
    mm = cm.memmap
    nrec = len(cm.descriptors)
    layers = []
    for L, d in zip(graph.layers, cm.descriptors):
        layers.append(analyze_layer(L, d, shapes, mm))

    rd_words = sum(l["rd_words"] for l in layers)
    wr_words = sum(l["wr_words"] for l in layers)
    rd_bursts = sum(l["rd_bursts"] for l in layers)
    wr_bursts = sum(l["wr_bursts"] for l in layers)
    desc_words = nrec * (384 // DW)               # 3 words / 48-B record
    rd_words += desc_words
    rd_bursts += 1                                # one descriptor-stream burst

    total_flits = link.flits(rd_words + wr_words, rd_bursts + wr_bursts)
    compute_cyc = sum(l["compute_cyc"] for l in layers)
    macs = sum(l["macs"] for l in layers)

    # link time is the GPIO bandwidth bound, but it can never beat the rate the
    # on-chip io_link FSM can actually feed flits at (NF/(NF+2) * f_core). For a
    # 15 MHz GPIO vs 50 MHz core this ceiling (40 MHz) never binds, but it makes
    # the projection honest if f_link is pushed up.
    fsm_ceiling = fsm_flit_ceiling_hz(f_core_hz, link.nf)
    eff_link_hz = min(link.f_link, fsm_ceiling)
    t_link = total_flits / eff_link_hz
    t_compute = compute_cyc / f_core_hz
    # current FSM runs fill -> compute -> drain serially per layer
    t_serial = t_link + t_compute
    # with full link/compute overlap (double-buffering across layers) the floor
    t_overlap = max(t_link, t_compute)
    r = dict(layers=layers, nrec=nrec, desc_words=desc_words,
             rd_words=rd_words, wr_words=wr_words,
             rd_bursts=rd_bursts, wr_bursts=wr_bursts,
             total_flits=total_flits, compute_cyc=compute_cyc, macs=macs,
             fsm_ceiling_hz=fsm_ceiling, eff_link_hz=eff_link_hz,
             link_bound=(link.f_link <= fsm_ceiling),
             t_link=t_link, t_compute=t_compute,
             t_serial=t_serial, t_overlap=t_overlap,
             fps_serial=1.0 / t_serial, fps_overlap=1.0 / t_overlap,
             link=link, f_core=f_core_hz)
    # TB cyc prediction (f_link==f_core path) for cycle-model validation
    r["tb_cyc"] = tb_cycles(r)
    return r
