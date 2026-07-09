"""Compiler / mapper — Graph IR -> the three artifacts the chip consumes
(doc 04 §1.2): a descriptor list, a packed weight blob (weight-stationary load
order for the 16x16 array), and per-channel requant + activation-LUT tables,
all placed in an external-memory map.

This is a faithful but deliberately simple v0 (decision D10 / open item O1): the
tiling cost model just guarantees the ABUF fit; address assignment is a bump
allocator with no activation-buffer reuse yet. It produces correct, loadable
artifacts and the bytes/frame number that drives the roofline (doc 01 §5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import numpy as np

from . import descriptor as D
from . import activations, fixed
from .graph import (Graph, ConvLayer, MaxPoolLayer, UpsampleLayer,
                    ConcatLayer, AddLayer, SliceLayer)
from .ops import conv_output_dims

# Tape-out configuration (doc 02 §7).
ARRAY_N = 16          # output-channel tile (columns)
ARRAY_K = 16          # input-channel reduction tile (rows)
ABUF_BYTES = 8192     # INT32 psum buffer
ALIGN = 16


# --------------------------------------------------------------------------- #
# Shape inference (no model execution needed).                                #
# --------------------------------------------------------------------------- #
def _begin_pad(pad) -> int:
    """The 'begin' (top/left) pad as a scalar for the descriptor's 2-bit pad field.
    A 4-tuple (t,b,l,r) from ONNX SAME collapses to its begin; the asymmetric remainder
    is flagged for descriptor v0.1 (the bring-up model's one stride-1 SAME maxpool)."""
    return int(pad) if isinstance(pad, int) else int(pad[0])


def infer_shapes(graph: Graph) -> dict:
    assert graph.input_shape is not None, "graph.input_shape required to compile"
    shapes = {graph.input_name: tuple(graph.input_shape)}
    for L in graph.layers:
        if isinstance(L, ConvLayer):
            n, _, h, w = shapes[L.inp]
            cout, _, kh, kw = L.w_int8.shape
            ho, wo = conv_output_dims(h, w, kh, kw, L.stride, L.pad, L.dilation)
            shapes[L.name] = (n, cout, ho, wo)
        elif isinstance(L, MaxPoolLayer):
            n, c, h, w = shapes[L.inp]
            ho, wo = conv_output_dims(h, w, L.k, L.k, L.stride, L.pad, 1)
            shapes[L.name] = (n, c, ho, wo)
        elif isinstance(L, UpsampleLayer):
            n, c, h, w = shapes[L.inp]
            shapes[L.name] = (n, c, 2 * h, 2 * w)
        elif isinstance(L, ConcatLayer):
            n, _, h, w = shapes[L.inps[0]]
            c = sum(shapes[i][1] for i in L.inps)
            shapes[L.name] = (n, c, h, w)
        elif isinstance(L, AddLayer):
            shapes[L.name] = shapes[L.inps[0]]
        elif isinstance(L, SliceLayer):
            n, c, h, w = shapes[L.inp]
            shapes[L.name] = (n, min(L.end, c) - L.start, h, w)
        else:
            raise TypeError(f"unknown layer {type(L).__name__}")
    return shapes


# --------------------------------------------------------------------------- #
# Weight / table packing.                                                     #
# --------------------------------------------------------------------------- #
def pack_conv_weights(w_int8: np.ndarray) -> bytes:
    """Reorder (Cout,Cin,KH,KW) into the array's load order: for each
    output-channel tile (16), each kernel tap, each input-channel tile (16),
    a 16x16 block indexed [row=ic-in-tile][col=oc-in-tile], zero-padded."""
    cout, cin, kh, kw = w_int8.shape
    n_oct = (cout + ARRAY_N - 1) // ARRAY_N
    n_ict = (cin + ARRAY_K - 1) // ARRAY_K
    wp = np.zeros((n_oct * ARRAY_N, n_ict * ARRAY_K, kh, kw), dtype=np.int8)
    wp[:cout, :cin] = w_int8
    w2 = wp.reshape(n_oct, ARRAY_N, n_ict, ARRAY_K, kh, kw)
    # -> (oct, kh, kw, ict, row=ic16, col=oc16)
    packed = w2.transpose(0, 4, 5, 2, 3, 1).reshape(-1)
    return packed.astype(np.int8).tobytes()


def unpack_conv_weights(blob: bytes, cout: int, cin: int, kh: int, kw: int) -> np.ndarray:
    """Inverse of `pack_conv_weights` (for DV / debug): recover (Cout,Cin,KH,KW)."""
    n_oct = (cout + ARRAY_N - 1) // ARRAY_N
    n_ict = (cin + ARRAY_K - 1) // ARRAY_K
    a = np.frombuffer(blob, dtype=np.int8).reshape(n_oct, kh, kw, n_ict, ARRAY_K, ARRAY_N)
    wp = a.transpose(0, 5, 3, 4, 1, 2).reshape(n_oct * ARRAY_N, n_ict * ARRAY_K, kh, kw)
    return wp[:cout, :cin].copy()


def pack_requant(b_eff, mant, shift) -> bytes:
    """Per-output-channel record [bias:i32][mantissa:i32][n_right_shift:i32]."""
    b = np.asarray(b_eff, dtype=np.int32)
    m = np.asarray(mant, dtype=np.int32)
    n = np.asarray([fixed.shift_to_n(int(s)) for s in np.ravel(shift)], dtype=np.int32)
    return np.stack([b, m, n], axis=1).astype("<i4").tobytes()


# --------------------------------------------------------------------------- #
# Phase-4 step 4.6: per-layer PARAM BLOCKS for the hardware param store.       #
#                                                                              #
# The chip fetches one of these per layer over the io_link (addressed by the   #
# descriptor's req_addr) and feeds the engines directly — no harness sideband. #
# Byte layout is the FROZEN doc-09 §15 contract the RTL param_ram consumes:    #
#   conv    : [z_out, za, n_oct, rsvd] then [bias, M0, n] x (n_oct*16)         #
#             (n = -shift, the datasheet right shift; oc-tile cur_oct selects   #
#             the 16-lane slice — the per-oc table is padded to n_oct*16)      #
#   eltwise : [za, zb, zo, a_mant, b_mant, o_mant, a_sh, b_sh, o_sh]  (raw sh) #
#   concat  : [zin0, mant0, sh0, zin1, mant1, sh1, zout]              (raw sh) #
# Every i32 is little-endian; sec blocks store the RAW TFLite shift (fed to    #
# MBQM), while conv stores n=-shift (the requant unit takes n).                #
# --------------------------------------------------------------------------- #
PARAM_HDR_WORDS = 4                     # conv block header i32 words


def _i32(words) -> bytes:
    return np.asarray(words, dtype="<i4").tobytes()


def _pad_dw(blob: bytes, dw_bytes: int = 16) -> bytes:
    """Zero-pad a param block up to a whole DW (128-bit) word — the io_link param
    loader fetches DW-granular, and `seq` computes the block length in DW words
    (conv 1+12*n_oct, eltwise 3, concat 2), so each block must occupy that many
    whole words in device memory. Conv blocks are already DW-aligned; sec blocks
    (9 i32 / 7 i32) get 3 / 1 trailing zero words."""
    pad = (-len(blob)) % dw_bytes
    return blob + b"\x00" * pad


def conv_param_words(z_out: int, za: int, n_oct: int,
                     b_eff, mant, shift) -> list:
    """Conv param block as a flat i32 list (header + padded per-oc requant)."""
    cout = len(np.ravel(b_eff))
    # za/z_out stored as natural signed i32; the HW takes z_out=$signed(mem[0])
    # and za=mem[1][7:0] (low byte), so a signed store is correct for both.
    words = [int(z_out), int(za), int(n_oct), 0]
    b = np.asarray(b_eff, dtype=np.int64)
    m = np.asarray(mant, dtype=np.int64)
    n = np.asarray([fixed.shift_to_n(int(s)) for s in np.ravel(shift)], dtype=np.int64)
    for oc in range(n_oct * ARRAY_N):                # pad to a whole oc-tile multiple
        if oc < cout:
            words += [int(b[oc]), int(m[oc]), int(n[oc])]
        else:
            words += [0, 0, 0]                       # padding lanes (dropped on drain)
    return words


def eltwise_param_words(qa, qb, qo, left_shift: int = 20) -> list:
    """Eltwise (TFLite scale-aligned add) per-tensor params, raw shifts."""
    sa, sb, so = float(qa.scale), float(qb.scale), float(qo.scale)
    twice_max = 2.0 * max(sa, sb)
    am, ash = fixed.quantize_multiplier(sa / twice_max)
    bm, bsh = fixed.quantize_multiplier(sb / twice_max)
    om, osh = fixed.quantize_multiplier(twice_max / (so * (1 << left_shift)))
    return [int(qa.zero_point), int(qb.zero_point), int(qo.zero_point),
            int(am), int(bm), int(om), int(ash), int(bsh), int(osh)]


def concat_param_words(in_qps, out_qp) -> list:
    """Concat per-input rescale params (2 inputs), raw shifts + shared z_out."""
    w = []
    for qp in in_qps:                                # input 0 then input 1
        mant, sh = fixed.quantize_multiplier(float(qp.scale) / float(out_qp.scale))
        w += [int(qp.zero_point), int(mant), int(sh)]
    w.append(int(out_qp.zero_point))                 # cc_zout (shared)
    return w


def identity_lut() -> np.ndarray:
    """The act=None (detection-head) LUT: y = x, so the HW lut_loader path is
    uniform across all conv layers. Entry i (= code i-128) maps to that code."""
    return np.arange(-128, 128, dtype=np.int64).astype(np.int8)


# --------------------------------------------------------------------------- #
# Address allocator + compiled model.                                         #
# --------------------------------------------------------------------------- #
class _Bump:
    def __init__(self, base=0):
        self.p = base

    def alloc(self, nbytes):
        a = self.p
        self.p = (self.p + nbytes + ALIGN - 1) & ~(ALIGN - 1)
        return a


@dataclass
class CompiledModel:
    descriptors: list
    weight_blob: bytes
    requant_blob: bytes
    lut_blob: bytes
    memmap: dict
    stats: dict = field(default_factory=dict)
    param_blob: bytes = b""           # 4.6: per-layer HW param blocks (at req_addr)
    param_lut_blob: bytes = b""       # 4.6: one 256-B act table per conv (at lut_addr)

    def write(self, outdir: str) -> dict:
        os.makedirs(outdir, exist_ok=True)
        open(os.path.join(outdir, "weights.bin"), "wb").write(self.weight_blob)
        open(os.path.join(outdir, "requant.bin"), "wb").write(self.requant_blob)
        open(os.path.join(outdir, "luts.bin"), "wb").write(self.lut_blob)
        open(os.path.join(outdir, "params.bin"), "wb").write(self.param_blob)
        open(os.path.join(outdir, "param_luts.bin"), "wb").write(self.param_lut_blob)
        open(os.path.join(outdir, "descriptors.bin"), "wb").write(D.pack_list(self.descriptors))
        D.dump_json(self.descriptors, os.path.join(outdir, "descriptors.json"))
        with open(os.path.join(outdir, "memmap.json"), "w") as f:
            json.dump({"memmap": self.memmap, "stats": self.stats}, f, indent=2)
        return {"outdir": outdir, **self.stats}


def _tile(hout, wout):
    """Pick (tile_h, tile_w, tile_c) so 16*th*tw*4 <= ABUF_BYTES (decision D13)."""
    max_hw = ABUF_BYTES // (ARRAY_N * 4)          # <= 128 positions
    tw = min(wout, max_hw) if wout else 1
    th = max(1, min(hout, max_hw // max(tw, 1)))
    assert ARRAY_N * th * tw * 4 <= ABUF_BYTES
    return th, tw, ARRAY_N


def _tile_sbuf(hout, wout, even=False):
    """Pick (tile_h, tile_w, tile_c) for a SECONDARY op so th*tw <= PMAX (sbuf
    depth, in INT8 positions). Same 128-position cap as _tile, since the sbuf
    depth equals PMAX = ABUF_BYTES/(ARRAY_N*4) = 128. Secondary-op spatial H-tiling
    (doc 09 §18) consumes this; sec_seq treats tile_h==0 or >=Hout as untiled, so a
    layer whose footprint P<=PMAX gets th=Hout here and runs in a single tile (bit-
    identical to the pre-tiling schedule). For UPSAMPLE this is the OUTPUT tile_h;
    the input rows it reads are implicit (winform WF_UP2 iy=oy>>1).

    `even=True` (UPSAMPLE) forces an EVEN tile_h so every tile's first output row
    r0=ti*tile_h is even: WF_UP2 reads input row iy=oy>>1 with oy local in [0,th),
    so the tile sees the same 2x-replicated row pairs as the global (r0+oy)>>1 only
    when r0 is even (an odd split would tear a replicated pair across the tile
    boundary). It happens that nano_yolo's up1 lands on th=8 anyway, but other
    upsample geometries (e.g. a binding-odd 128//tw) would not — so enforce it."""
    max_pos = ABUF_BYTES // (ARRAY_N * 4)         # 128 == sbuf PMAX
    tw = min(wout, max_pos) if wout else 1
    th = max(1, min(hout, max_pos // max(tw, 1)))
    if even and th < hout and (th & 1):           # only matters when actually tiled
        th = max(2, th - 1)                        # round down to even (>=2)
    assert th * tw <= max_pos
    return th, tw, ARRAY_N


def compile_graph(graph: Graph) -> CompiledModel:
    shapes = infer_shapes(graph)

    # --- Region 1: read-only model (weights, requant tables, LUTs). ---
    model_alloc = _Bump(0x0001_0000)
    weight_parts, requant_parts, lut_parts = [], [], []
    w_off = rq_off = lut_off = 0
    memmap = {"tensors": {}, "weights": {}, "requant": {}, "luts": {}}

    for L in graph.layers:
        if isinstance(L, ConvLayer):
            wb = pack_conv_weights(L.w_int8)
            wa = model_alloc.alloc(len(wb))
            weight_parts.append(wb)
            memmap["weights"][L.name] = {"addr": wa, "bytes": len(wb),
                                         "shape": list(L.w_int8.shape)}
            rb = pack_requant(L.b_eff, L.req_mant, L.req_shift)
            ra = model_alloc.alloc(len(rb))
            requant_parts.append(rb)
            memmap["requant"][L.name] = {"addr": ra, "bytes": len(rb)}
            if L.act is not None:
                lut = activations.build_lut(L.act, L.conv_qp, L.act_qp, **L.act_kwargs)
                la = model_alloc.alloc(256)
                lut_parts.append(lut.astype(np.int8).tobytes())
                memmap["luts"][L.name] = {"addr": la, "act": L.act,
                                          "sel": activations.LUT_SEL.get(L.act, 0)}

    # --- Region 2: activation scratch (input + every layer output). ---
    act_alloc = _Bump(0x1000_0000)
    for name, shp in shapes.items():
        nbytes = int(np.prod(shp))
        memmap["tensors"][name] = {"addr": act_alloc.alloc(nbytes),
                                   "bytes": nbytes, "shape": list(shp)}

    # --- Per-tensor QParams map (input + every layer output) — the param store
    #     needs each tensor's (scale, zero_point) to fold the sec rescale math. ---
    qp_map = {graph.input_name: graph.input_qp}
    for L in graph.layers:
        if isinstance(L, ConvLayer):
            qp_map[L.name] = L.act_qp if L.act is not None else L.conv_qp
        elif isinstance(L, (MaxPoolLayer, UpsampleLayer, SliceLayer)):
            qp_map[L.name] = qp_map[L.inputs[0]]          # scale-preserving
        elif isinstance(L, (ConcatLayer, AddLayer)):
            qp_map[L.name] = L.out_qp
        else:
            raise TypeError(f"unknown layer {type(L).__name__}")

    # --- Region 1b: per-layer PARAM BLOCKS + activation LUTs (4.6 param store).
    #     One block per layer that needs sideband (conv / concat / eltwise) at a
    #     bumped address carried in req_addr; one 256-B LUT per conv at lut_addr.
    param_parts, param_lut_parts = [], []
    param_addr, lut_addr = {}, {}
    p_off = lut_blob_off = 0          # running byte offsets INTO the concatenated blobs
    memmap["params"], memmap["param_luts"] = {}, {}

    def _emit_param(name, words, extra=None):
        nonlocal p_off
        pb = _pad_dw(_i32(words))             # whole-DW (16 B) so the HW loader's
        pa = model_alloc.alloc(len(pb))       # DW-granular fetch covers the block
        param_parts.append(pb)
        param_addr[name] = pa
        rec = {"addr": pa, "bytes": len(pb), "blob_off": p_off}
        if extra:
            rec.update(extra)
        memmap["params"][name] = rec
        p_off += len(pb)

    for L in graph.layers:
        if isinstance(L, ConvLayer):
            n_oct = (L.w_int8.shape[0] + ARRAY_N - 1) // ARRAY_N
            _emit_param(L.name,
                        conv_param_words(int(L.conv_qp.zero_point),
                                         int(qp_map[L.inputs[0]].zero_point),
                                         n_oct, L.b_eff, L.req_mant, L.req_shift),
                        extra={"n_oct": n_oct})
            # LUT: real activation table, or identity for act=None (heads)
            if L.act is not None:
                lut = activations.build_lut(L.act, L.conv_qp, L.act_qp, **L.act_kwargs)
            else:
                lut = identity_lut()
            la = model_alloc.alloc(256)
            param_lut_parts.append(lut.astype(np.int8).tobytes())
            lut_addr[L.name] = la
            memmap["param_luts"][L.name] = {"addr": la, "blob_off": lut_blob_off,
                                            "act": L.act or "identity"}
            lut_blob_off += 256
        elif isinstance(L, AddLayer):
            _emit_param(L.name, eltwise_param_words(qp_map[L.inputs[0]],
                                                    qp_map[L.inputs[1]], L.out_qp))
        elif isinstance(L, ConcatLayer):
            _emit_param(L.name, concat_param_words([qp_map[n] for n in L.inps],
                                                   L.out_qp))

    # --- Emit one descriptor per layer. ---
    descriptors = []
    asym_pad = []                 # layers whose asymmetric (SAME) pad needs descriptor v0.1
    for idx, L in enumerate(graph.layers):
        in_shape = shapes[L.inputs[0]]
        out_shape = shapes[L.name]
        d = D.Descriptor(
            cin=in_shape[1], cout=out_shape[1],
            hin=in_shape[2], win=in_shape[3],
            hout=out_shape[2], wout=out_shape[3],
            in_addr=memmap["tensors"][L.inputs[0]]["addr"],
            out_addr=memmap["tensors"][L.name]["addr"],
        )
        if not isinstance(L.pad if hasattr(L, "pad") else 0, int):
            asym_pad.append(L.name)               # (t,b,l,r) — v0 packs the 'begin' pad only
        if isinstance(L, ConvLayer):
            d.op = D.OP.CONV
            d.k, d.stride, d.pad, d.dilation = L.w_int8.shape[2], L.stride, _begin_pad(L.pad), L.dilation
            d.act_lut_sel = activations.LUT_SEL.get(L.act, 0) if L.act else 0
            d.w_addr = memmap["weights"][L.name]["addr"]
            d.bias_addr = memmap["requant"][L.name]["addr"]   # legacy bare requant table
            d.req_addr = param_addr[L.name]    # 4.6: HW param block (header + requant)
            d.lut_addr = lut_addr[L.name]      # 4.6: per-conv activation table
            th, tw, tc = _tile(out_shape[2], out_shape[3])
            d.tile_h, d.tile_w, d.tile_c = th, tw, tc
        elif isinstance(L, MaxPoolLayer):
            d.op = D.OP.MAXPOOL
            d.k, d.stride, d.pad = L.k, L.stride, _begin_pad(L.pad)
            d.tile_h, d.tile_w, d.tile_c = _tile_sbuf(out_shape[2], out_shape[3])
        elif isinstance(L, UpsampleLayer):
            d.op = D.OP.UPSAMPLE
            d.stride = 2
            d.tile_h, d.tile_w, d.tile_c = _tile_sbuf(out_shape[2], out_shape[3], even=True)
        elif isinstance(L, ConcatLayer):
            d.op = D.OP.CONCAT
            if len(L.inps) != 2:
                raise NotImplementedError("v0 CONCAT supports exactly 2 inputs")
            d.in_addr2 = memmap["tensors"][L.inps[1]]["addr"]
            d.req_addr = param_addr[L.name]       # 4.6: concat rescale params
            d.flags |= D.FLAG.HAS_CONCAT2
            d.tile_h, d.tile_w, d.tile_c = _tile_sbuf(out_shape[2], out_shape[3])
        elif isinstance(L, AddLayer):
            d.op = D.OP.ELTADD
            d.in_addr2 = memmap["tensors"][L.inps[1]]["addr"]
            d.req_addr = param_addr[L.name]       # 4.6: eltwise rescale params
            d.flags |= D.FLAG.HAS_RESIDUAL
            d.tile_h, d.tile_w, d.tile_c = _tile_sbuf(out_shape[2], out_shape[3])
        elif isinstance(L, SliceLayer):
            # Channel route-group: read `cout` channels starting at channel L.start.
            # In NCHW the offset is start·H·W bytes (INT8); cout is the sliced width.
            d.op = D.OP.SLICE
            d.cin = out_shape[1]
            d.in_addr = memmap["tensors"][L.inputs[0]]["addr"] + L.start * in_shape[2] * in_shape[3]
        if L.name in graph.output_names:
            d.flags |= D.FLAG.IS_OUTPUT | D.FLAG.IRQ_ON_DONE
        if idx == len(graph.layers) - 1:
            d.flags |= D.FLAG.LAST_LAYER | D.FLAG.IRQ_ON_DONE
        descriptors.append(d.validate())

    weight_blob = b"".join(weight_parts)
    stats = _stats(graph, shapes, weight_blob, descriptors)
    if asym_pad:                  # honest record of a real descriptor-v0 limitation
        stats["asym_pad_layers_need_v0_1"] = asym_pad
    return CompiledModel(descriptors, weight_blob, b"".join(requant_parts),
                         b"".join(lut_parts), memmap, stats,
                         param_blob=b"".join(param_parts),
                         param_lut_blob=b"".join(param_lut_parts))


def _stats(graph, shapes, weight_blob, descriptors):
    """Bytes/frame and a roofline fps estimate (doc 01 §5)."""
    in_bytes = int(np.prod(shapes[graph.input_name]))
    out_bytes = sum(int(np.prod(shapes[n])) for n in graph.output_names)
    weight_bytes = len(weight_blob)               # crosses boundary once/frame (WS)
    macs = 0
    for L in graph.layers:
        if isinstance(L, ConvLayer):
            _, cout, ho, wo = shapes[L.name]
            cin, kh, kw = L.w_int8.shape[1], L.w_int8.shape[2], L.w_int8.shape[3]
            macs += cout * ho * wo * cin * kh * kw
    frame_bytes = weight_bytes + in_bytes + out_bytes
    fps = {f"{bw}MBps": round(bw * 1e6 / frame_bytes, 2) for bw in (40, 80)}
    compute_fps = round(12.8e9 / macs, 2) if macs else None
    return {"num_layers": len(descriptors), "macs": int(macs),
            "weight_bytes": weight_bytes, "input_bytes": in_bytes,
            "output_bytes": out_bytes, "frame_bytes": frame_bytes,
            "fps_bandwidth_bound": fps, "fps_compute_bound_50MHz": compute_fps}
