#!/usr/bin/env python3
"""Export the REAL nano_yolo network as a complete, TB-loadable device-memory
image for tb_argus_nano.sv — the Phase-4 M5 functional-freeze test.

This is the last DV step of the param store: it drives the COMPILER-EMITTED
stream (per-layer PARAM BLOCKS + packed weights + activation LUTs + descriptor
shape/tile/flag semantics) through `argus_core_pp` end to end, for the whole
13-layer nano_yolo (every Tier-1 op: 3x3/1x1 conv, LeakyReLU, stride-2 maxpool,
nearest upsample, route/concat, residual add, two detection heads) with ZERO
harness-driven sideband. PASS == every layer bit-exact vs the numpy oracle, with
the parameters the compiler actually emits.

Two self-contained scenarios, each a 128-bit-word device image (+ golden + a
small check/meta table):

  nano_*    full nano_yolo at 16x16 input. Chosen so every SECONDARY op's output
            footprint P=Hout*Wout <= PMAX=128 (worst sec P=64) — sec_seq has no
            spatial tiling yet (that is a real RTL feature beyond M5, see NOTE) —
            while conv1 still has P=256, so conv_seq H-tiling (tile_h=8, 2 tiles)
            is genuinely exercised through the param-store core. All 13 layers.

  nanobig_  conv1 ALONE at 32x32 input -> P=1024 -> 8 H-tiles. Large-P conv
            tiling stress through argus_core_pp on the real compiler weights/params.

NOTE (honest scope): the native 32x32 nano_yolo cannot run end to end yet because
pool1/up1/cc1 then have P=256 > PMAX and sec_seq tiles nothing (4.2 requires
P<=PMAX; only conv got 4.3 H-tiling). Closing the full-resolution net needs sec-op
spatial tiling — a real RTL item, not DV. The 16x16 net proves the entire
topology + the compiler<->RTL param contract; nanobig proves large-P conv tiling.

Addresses are TB-LOCAL DW(128b)-word addresses assigned here by a bump allocator
(the io_link is 16-bit word-addressed; the compiler's far byte addresses, 0x10000
model / 0x10000000 activation, are the known >16b-ADDR carry-forward). Everything
ELSE — param-block bytes, packed-weight bytes, LUT tables, and every descriptor
shape/tile/k/stride/pad/flag field — is the compiler's own output, unmodified.

Run:  python3 dv/export_nano.py     # -> dv/unit/vectors/nano_*.hex nanobig_*.hex
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from argus import refnet, compiler                      # noqa: E402
from argus.compiler import ARRAY_N, ARRAY_K             # 16, 16
from argus.graph import (ConvLayer, MaxPoolLayer, UpsampleLayer,  # noqa: E402
                         ConcatLayer, AddLayer, SliceLayer)

VEC = ROOT / "dv" / "unit" / "vectors"
MODEL_BASE = 0x0001_0000            # compiler Region-1 byte base (weights/params/luts)


# --------------------------------------------------------------------------- #
# small helpers                                                               #
# --------------------------------------------------------------------------- #
def _hx32(v: int) -> str:
    return format(int(v) & 0xFFFFFFFF, "x")


def _hx128(v: int) -> str:
    return format(int(v) & ((1 << 128) - 1), "032x")


def _pack16(codes) -> int:
    """16 int8 codes -> one 128-bit word, lane k in byte k (little-end)."""
    v = 0
    for k in range(16):
        v |= (int(codes[k]) & 0xFF) << (8 * k)
    return v


def _bytes_to_words(blob: bytes) -> list:
    """A byte blob (whole number of 16B DW words) -> list of 128-bit ints,
    lane k = byte k — the exact order the RTL loaders consume."""
    assert len(blob) % 16 == 0, (len(blob),)
    return [int.from_bytes(blob[i:i + 16], "little") for i in range(0, len(blob), 16)]


def _ibuf_words(x: np.ndarray, pad_to: int, za: int) -> list:
    """Channel-plane-major IBUF image of (Cin,Hin,Win) int8, Cin zero-padded up
    to `pad_to` channels (pad lanes = za; they meet zero weights in HW). Word
    index ic_tile*Hin*Win + iy*Win + ix, 16 channels per word."""
    x = np.asarray(x)
    if x.ndim == 4:                       # (1,C,H,W) -> (C,H,W)
        x = x[0]
    Cin, Hin, Win = x.shape
    xp = np.full((pad_to, Hin, Win), za, dtype=np.int64)
    xp[:Cin] = x
    nct = pad_to // 16
    return [_pack16(xp[t * 16:(t + 1) * 16, iy, ix])
            for t in range(nct) for iy in range(Hin) for ix in range(Win)]


class _WBump:
    """DW-word bump allocator (word 0 left unused as a null sentinel)."""
    def __init__(self, base: int = 1):
        self.p = base

    def alloc(self, nwords: int) -> int:
        a = self.p
        self.p += int(nwords)
        return a


# --------------------------------------------------------------------------- #
# build one scenario -> (image words, golden i32 list, meta list)             #
# --------------------------------------------------------------------------- #
def _build(graph, layer_names, prefix: str, sec_tile=None, base_off=0) -> None:
    """layer_names: ordered subset of graph layers to compile/run/check
    (the whole graph for nano_*; just conv1 for nanobig_).

    base_off: if > 0, start the word-address allocator at base_off so EVERY
    external address (input/weights/params/luts/descriptors/outputs) lands above
    it. With base_off > 0xFFFF this makes the high ADDR flit non-zero, exercising
    multi-flit ADDR (§20) through the whole core at EXT_AW=32. The device hex is
    then emitted with a `@base_off` load directive (compact, not a 64K-zero
    prefix).

    sec_tile=(th,tw): if given, OVERRIDE every secondary-op descriptor's
    tile_h/tile_w with these (clamped per op). Spatial tiling is a HW-schedule
    detail only — the oracle output is identical — so forcing a small tile_w on
    the secondary ops drives sec_seq's 2-D W-tiling end to end through the core
    while the bit-exact check stays the same. (th,tw) must keep th*tw<=PMAX and
    be EVEN for UPSAMPLE (8,8 satisfies both)."""
    cm = compiler.compile_graph(graph)
    shapes = compiler.infer_shapes(graph)
    mm = cm.memmap

    # golden run (full graph; we only check the requested layers)
    x = graph.input_qp.quantize(refnet.sample_input())
    env = graph.run(np.asarray(x, dtype=np.int8))

    # index helpers
    desc_by_name = {L.name: d for L, d in zip(graph.layers, cm.descriptors)}
    layer_by_name = {L.name: L for L in graph.layers}
    chosen = [layer_by_name[n] for n in layer_names]

    alloc = _WBump(base=base_off + 1 if base_off else 1)
    img = {}                              # word_addr -> 128-bit value
    out_addr = {}                         # tensor name -> drained-output word base

    def place(words):
        a = alloc.alloc(len(words))
        for i, w in enumerate(words):
            img[a + i] = w
        return a

    def place_blank(nwords):
        a = alloc.alloc(nwords)
        for i in range(nwords):
            img[a + i] = 0
        return a

    # ---- input image (Cin padded to 16, channel-plane-major) ----
    in_name = graph.input_name
    za_in = int(graph.input_qp.zero_point)
    n, Cin, Hin, Win = shapes[in_name]
    addr_in = place(_ibuf_words(np.asarray(env[in_name][0]), 16, za_in))
    out_addr[in_name] = addr_in           # treat input like a producer for in_addr wiring

    # ---- per-layer drained-output regions (channel-plane-major [noct,P,16]) ----
    for L in chosen:
        _, cout, ho, wo = shapes[L.name]
        noct = (cout + ARRAY_N - 1) // ARRAY_N
        out_addr[L.name] = place_blank(noct * ho * wo)

    # ---- weight-blob offsets: the compiler concatenates packed weights in graph
    #      order (one ConvLayer at a time) into weight_blob, but the memmap "addr"
    #      is a GLOBAL bump address shared with the requant/lut tables — NOT the
    #      offset into weight_blob. Reconstruct the true blob offsets here. ----
    w_blob_off, _woff = {}, 0
    for L in graph.layers:
        if isinstance(L, ConvLayer):
            w_blob_off[L.name] = _woff
            _woff += mm["weights"][L.name]["bytes"]

    # ---- weights / params / luts (compiler bytes, verbatim) ----
    w_addr, p_addr, l_addr = {}, {}, {}
    for L in chosen:
        if isinstance(L, ConvLayer):
            wb = mm["weights"][L.name]
            o = w_blob_off[L.name]
            w_addr[L.name] = place(_bytes_to_words(cm.weight_blob[o: o + wb["bytes"]]))
            pb = mm["params"][L.name]
            p_addr[L.name] = place(_bytes_to_words(
                cm.param_blob[pb["blob_off"]: pb["blob_off"] + pb["bytes"]]))
            lb = mm["param_luts"][L.name]
            l_addr[L.name] = place(_bytes_to_words(
                cm.param_lut_blob[lb["blob_off"]: lb["blob_off"] + 256]))
        elif isinstance(L, (ConcatLayer, AddLayer)):
            pb = mm["params"][L.name]
            p_addr[L.name] = place(_bytes_to_words(
                cm.param_blob[pb["blob_off"]: pb["blob_off"] + pb["bytes"]]))

    # ---- descriptor stream: compiler semantics + TB addresses ----
    import copy
    from argus import descriptor as D
    DBASE = alloc.p                       # descriptors go last, contiguously
    recs = []
    for idx, L in enumerate(chosen):
        d = copy.copy(desc_by_name[L.name])
        d.in_addr = out_addr[L.inputs[0]]
        d.out_addr = out_addr[L.name]
        d.bias_addr = 0
        if sec_tile is not None and isinstance(
                L, (MaxPoolLayer, UpsampleLayer, ConcatLayer, AddLayer)):
            _, _, _ho, _wo = shapes[L.name]
            d.tile_h = min(sec_tile[0], _ho)   # >=Hout/Wout collapses to untiled
            d.tile_w = min(sec_tile[1], _wo)
        if isinstance(L, ConvLayer):
            d.w_addr = w_addr[L.name]
            d.req_addr = p_addr[L.name]
            d.lut_addr = l_addr[L.name]
        elif isinstance(L, ConcatLayer):
            d.in_addr2 = out_addr[L.inps[1]]
            d.req_addr = p_addr[L.name]
        elif isinstance(L, AddLayer):
            d.in_addr2 = out_addr[L.inps[1]]
            d.req_addr = p_addr[L.name]
        # last-layer / IRQ flags: rebuild for THIS subset (chosen may be a slice)
        d.flags = int(d.flags)
        if idx == len(chosen) - 1:
            d.flags |= D.FLAG.LAST_LAYER | D.FLAG.IRQ_ON_DONE
        recs.append(d.validate())
    # 48-byte record -> 3 DW words, LSB word first
    for r in recs:
        place(_bytes_to_words(r.pack()))
    NREC = len(recs)

    # ---- dense image -> hex (relocated images use a @base load directive) ----
    depth = alloc.p
    lo = base_off if base_off else 0
    lines = [_hx128(img.get(i, 0)) for i in range(lo, depth)]
    if base_off:
        lines = [f"@{base_off:x}"] + lines
    (VEC / f"{prefix}dev.hex").write_text("\n".join(lines) + "\n")

    # ---- golden + check/meta table ----
    golden, meta = [], [DBASE, NREC]
    for L in chosen:
        arr = np.asarray(env[L.name][0]).reshape(-1)   # (cout, ho, wo) -> flat
        _, cout, ho, wo = shapes[L.name]
        P = ho * wo
        g_off = len(golden)
        # store as c*P+p for c in [0,cout) — TB checks valid channels only
        flat = np.asarray(env[L.name][0]).reshape(cout, P)
        golden.extend(int(v) for v in flat.reshape(-1))
        meta += [out_addr[L.name], cout, P, g_off]
    (VEC / f"{prefix}golden.hex").write_text(
        "\n".join(_hx32(v) for v in golden) + "\n")
    (VEC / f"{prefix}meta.hex").write_text(
        "\n".join(_hx32(v) for v in meta) + "\n")

    print(f"  {prefix:9s} depth={depth:5d} words  DBASE={DBASE}  NREC={NREC}  "
          f"golden={len(golden)} vals")


def main() -> None:
    VEC.mkdir(parents=True, exist_ok=True)
    orig = refnet.INPUT_SHAPE
    try:
        # --- scenario 1: full nano_yolo at 16x16 (whole topology fits sec PMAX) ---
        refnet.INPUT_SHAPE = (1, 3, 16, 16)
        g = refnet.build_quant_graph()
        _build(g, [L.name for L in g.layers], "nano_")

        # --- scenario 1b: the SAME 16x16 net RELOCATED above 64 KB (base 0x10000)
        #     so every external word address exceeds 16 bits -> drives multi-flit
        #     ADDR (§20) through the WHOLE core at EXT_AW=32 (desc/param/lut loaders
        #     + dma_fill/dma_drain all serialize 2-flit addresses). Same golden. ---
        _build(g, [L.name for L in g.layers], "nanohi_", base_off=0x1_0000)

        # --- scenario 2: conv1 alone at 32x32 (P=1024 -> 8 H-tiles) ---
        refnet.INPUT_SHAPE = (1, 3, 32, 32)
        g2 = refnet.build_quant_graph()
        _build(g2, ["conv1"], "nanobig_")

        # --- scenario 3: the FULL 13-layer nano_yolo at 32x32 — pool1/up1/cc1
        #     now have P=256 > PMAX, so this exercises sec_seq's H-tiling end to
        #     end through the param-store core (conv layers are conv_seq-tiled,
        #     already proven by nanobig_). g2 is the 32x32 full graph. ---
        _build(g2, [L.name for L in g2.layers], "nano32_")

        # --- scenario 5: FULL net at 32x32 with the secondary ops FORCED to 2-D
        #     W-tiling (tile_h=tile_w=8 on pool1/up1/cc1, whose P=256 -> a 2x2 grid
        #     of 8x8 tiles each: 2-D haloed band fill + per-row strided drain). Same
        #     golden as nano32_ (tiling is schedule-only) — proves sec_seq W-tiling
        #     bit-exact through argus_core_pp on the real compiler stream. Built here
        #     while INPUT_SHAPE is still 32x32 (sample_input must match g2). ---
        _build(g2, [L.name for L in g2.layers], "nano32w_", sec_tile=(8, 8))

        # --- scenario 4: FULL net at 48x48 — the sec-tiling STRESS case. Closes
        #     the coverage corners 32x32 misses: add1 -> 12x12 P=144>PMAX is a
        #     TILED ELTADD with a PARTIAL last tile (tiles 10,2); pool1/up1/cc1 ->
        #     24x24 P=576 run as 5-6 tiles (>2, partial); up1's natural tile_h=5
        #     is odd so the compiler's even-forcing (UPSAMPLE) is exercised too. ---
        refnet.INPUT_SHAPE = (1, 3, 48, 48)
        g3 = refnet.build_quant_graph()
        _build(g3, [L.name for L in g3.layers], "nano48_")
    finally:
        refnet.INPUT_SHAPE = orig
    print(f"exported nano_yolo device images -> {VEC}")


if __name__ == "__main__":
    main()
