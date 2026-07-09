#!/usr/bin/env python3
"""Export golden-model vectors as $readmemh hex for the SystemVerilog unit TBs.

The numpy `argus` package is the bit-exact oracle (its own self-tests pin it to
the scalar gemmlowp reference). This script replays that stimulus and writes the
inputs + expected outputs as 32-bit two's-complement hex, one value per line, so
dv/unit/*.sv can `$readmemh` them and assert the RTL reproduces them exactly.

Run:  python3 dv/export_vectors.py        # -> dv/unit/vectors/*.hex
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from argus import fixed, ops  # noqa: E402
from argus.quant import QParams  # noqa: E402

VEC = ROOT / "dv" / "unit" / "vectors"
SEED = 20260529


def _hx(v: int, bits: int = 32) -> str:
    return format(int(v) & ((1 << bits) - 1), "x")


def _write(name: str, arr) -> int:
    arr = np.asarray(arr, dtype=np.int64).ravel()
    with open(VEC / name, "w") as f:
        f.write("\n".join(_hx(v) for v in arr))
        f.write("\n")
    return arr.size


def main() -> None:
    VEC.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    edges = np.array(
        [0, 1, -1, fixed.INT32_MAX, fixed.INT32_MIN, fixed.INT32_MIN + 1,
         fixed.INT32_MAX - 1, 1 << 30, -(1 << 30), (1 << 30) - 1,
         1234567, -7654321],
        dtype=np.int64,
    )
    rand = rng.integers(fixed.INT32_MIN, fixed.INT32_MAX, size=1000, dtype=np.int64)
    vals = np.concatenate([edges, rand])

    # ---- SRDHM: every (val x edge) pair (exercises overflow + nudge signs) --
    A = np.repeat(vals, edges.size)
    B = np.tile(edges, vals.size)
    srdhm_exp = fixed.saturating_rounding_doubling_high_mul(A, B)
    ns = _write("srdhm_a.hex", A)
    _write("srdhm_b.hex", B)
    _write("srdhm_exp.hex", srdhm_exp)

    # ---- RDBPOT: all exponents 0..31 over the value set --------------------
    rx, rexp, rout = [], [], []
    for e in range(32):
        rx.append(vals)
        rexp.append(np.full(vals.size, e, dtype=np.int64))
        rout.append(fixed.rounding_divide_by_pot(vals, e))
    nr = _write("rdbpot_x.hex", np.concatenate(rx))
    _write("rdbpot_exp.hex", np.concatenate(rexp))
    _write("rdbpot_out.hex", np.concatenate(rout))

    # ---- MBQM: realistic 0<M<1 multipliers over random int32-range accs ----
    Ms = [0.0009765625, 0.013, 0.25, 0.3333333, 0.75, 0.99]
    Ms += list(rng.uniform(1e-4, 0.999, size=14))
    mx, mmant, mshift, mout = [], [], [], []
    for M in Ms:
        mant, shift = fixed.quantize_multiplier(float(M))   # shift<=0 for M<1
        accs = rng.integers(-(1 << 27), 1 << 27, size=2000, dtype=np.int64)
        mx.append(accs)
        mmant.append(np.full(accs.size, mant, dtype=np.int64))
        mshift.append(np.full(accs.size, shift, dtype=np.int64))
        mout.append(fixed.multiply_by_quantized_multiplier(accs, mant, shift))
    # M >= 1 (shift > 0 / left-shift path, used by concat_rescale). Small accs
    # keep x<<shift within int32 so the 32-bit RTL matches the int64 oracle.
    for M in [1.5, 2.5, 7.0, 17.0]:
        mant, shift = fixed.quantize_multiplier(float(M))   # shift > 0
        accs = rng.integers(-(1 << 22), 1 << 22, size=2000, dtype=np.int64)
        mx.append(accs)
        mmant.append(np.full(accs.size, mant, dtype=np.int64))
        mshift.append(np.full(accs.size, shift, dtype=np.int64))
        mout.append(fixed.multiply_by_quantized_multiplier(accs, mant, shift))
    nm = _write("mbqm_x.hex", np.concatenate(mx))
    _write("mbqm_mant.hex", np.concatenate(mmant))
    _write("mbqm_shift.hex", np.concatenate(mshift))
    _write("mbqm_out.hex", np.concatenate(mout))

    # ---- Requantize unit: realistic per-channel (acc,bias,mant,n,z_out) ----
    # Expected via the exact golden formula (== argus.ops.requantize_per_channel).
    NQ = 20000
    acc = rng.integers(-(1 << 26), 1 << 26, size=NQ, dtype=np.int64)
    bias = rng.integers(-(1 << 20), 1 << 20, size=NQ, dtype=np.int64)
    Mq = rng.uniform(1e-4, 0.999, size=NQ)
    mant_q = np.empty(NQ, dtype=np.int64)
    shift_q = np.empty(NQ, dtype=np.int64)
    for i in range(NQ):
        mant_q[i], shift_q[i] = fixed.quantize_multiplier(float(Mq[i]))
    n_q = (-shift_q).astype(np.int64)                       # n = -shift >= 0
    z_out = rng.integers(-128, 128, size=NQ, dtype=np.int64)

    biased = acc + bias
    scaled = fixed.multiply_by_quantized_multiplier(biased, mant_q, shift_q)
    q_exp = np.clip(scaled + z_out, fixed.INT8_MIN, fixed.INT8_MAX).astype(np.int64)

    nq = _write("rq_acc.hex", acc)
    _write("rq_bias.hex", bias)
    _write("rq_mant.hex", mant_q)
    _write("rq_n.hex", n_q)
    _write("rq_zout.hex", z_out)
    _write("rq_out.hex", q_exp)

    # ---- PE column: 16-deep weight-stationary dot products ----------------
    T, K = 256, 16
    wcol = rng.integers(-127, 128, size=(T, K), dtype=np.int64)  # INT8 sym weights
    acol = rng.integers(-128, 128, size=(T, K), dtype=np.int64)  # INT8 activations
    dot = (wcol * acol).sum(axis=1)                              # INT32 dot products
    _write("pe_w.hex", wcol)        # row-major: trial t, row k -> index t*K+k
    _write("pe_a.hex", acol)
    _write("pe_dot.hex", dot)

    # ---- Activation LUT: LeakyReLU-shaped INT8->INT8, 256 entries ----------
    # Entry i is the output for code x = i-128 (idx = x+128), so the table is
    # both the loaded contents and the expected sweep output.
    codes = np.arange(256, dtype=np.int64) - 128
    lut = np.where(codes >= 0, codes, np.rint(codes * 0.1)).astype(np.int64)
    lut = np.clip(lut, fixed.INT8_MIN, fixed.INT8_MAX)
    _write("lut.hex", lut)

    # ---- 16x16 systolic array: tiled GEMM out[n][p] = sum_k W[k][n]*A[k][p] -
    Narr, Karr, P = 16, 16, 64
    Wm = rng.integers(-127, 128, size=(Karr, Narr), dtype=np.int64)   # W[k][n]
    Am = rng.integers(-128, 128, size=(Karr, P),    dtype=np.int64)   # A[k][p]
    Om = Wm.T @ Am                                                    # out[n][p] INT32
    _write("ma_w.hex", Wm)        # index k*N+n  = W[k][n]
    _write("ma_a.hex", Am.T)      # index p*K+k  = A[k][p]  (stored [P][K])
    _write("ma_y.hex", Om.T)      # index p*N+n  = out[n][p](stored [P][N])

    # ---- maxpool: windowed max (W=25) with INT8_MIN padding entries --------
    Wmp, NMP = 25, 2000
    mpw = rng.integers(-128, 128, size=(NMP, Wmp), dtype=np.int64)
    mpw[rng.random((NMP, Wmp)) < 0.3] = -128                  # simulate OOB pad
    _write("mp_win.hex", mpw)           # index t*W + w
    _write("mp_max.hex", mpw.max(axis=1))

    # ---- eltwise_add: TFLite scale-aligned add (left_shift = 20) -----------
    NEA, LS = 8000, 20
    sa = rng.uniform(1e-3, 0.1, NEA); sb = rng.uniform(1e-3, 0.1, NEA)
    so = rng.uniform(1e-3, 0.2, NEA)
    za = rng.integers(-128, 128, NEA); zb = rng.integers(-128, 128, NEA)
    zo = rng.integers(-128, 128, NEA)
    ea_a = rng.integers(-128, 128, NEA); ea_b = rng.integers(-128, 128, NEA)
    twice_max = 2.0 * np.maximum(sa, sb)
    am = np.empty(NEA, np.int64); ash = np.empty(NEA, np.int64)
    bm = np.empty(NEA, np.int64); bsh = np.empty(NEA, np.int64)
    om = np.empty(NEA, np.int64); osh = np.empty(NEA, np.int64)
    for i in range(NEA):
        am[i], ash[i] = fixed.quantize_multiplier(sa[i] / twice_max[i])
        bm[i], bsh[i] = fixed.quantize_multiplier(sb[i] / twice_max[i])
        om[i], osh[i] = fixed.quantize_multiplier(twice_max[i] / (so[i] * (1 << LS)))
    a_s = fixed.multiply_by_quantized_multiplier((ea_a - za) << LS, am, ash)
    b_s = fixed.multiply_by_quantized_multiplier((ea_b - zb) << LS, bm, bsh)
    ea_out = np.clip(fixed.multiply_by_quantized_multiplier(a_s + b_s, om, osh) + zo,
                     fixed.INT8_MIN, fixed.INT8_MAX)
    for nm_, arr in [("ea_a", ea_a), ("ea_b", ea_b), ("ea_za", za), ("ea_zb", zb),
                     ("ea_zo", zo), ("ea_amant", am), ("ea_bmant", bm), ("ea_omant", om),
                     ("ea_ash", ash), ("ea_bsh", bsh), ("ea_osh", osh), ("ea_out", ea_out)]:
        _write(nm_ + ".hex", arr)

    # ---- concat_rescale: per-lane rescale, M = s_in/s_out (may be >= 1) -----
    NCC = 8000
    sin = rng.uniform(1e-3, 0.2, NCC); sout = rng.uniform(1e-3, 0.2, NCC)
    cc_x = rng.integers(-128, 128, NCC); cc_zin = rng.integers(-128, 128, NCC)
    cc_zout = rng.integers(-128, 128, NCC)
    ccm = np.empty(NCC, np.int64); ccsh = np.empty(NCC, np.int64)
    for i in range(NCC):
        ccm[i], ccsh[i] = fixed.quantize_multiplier(sin[i] / sout[i])
    cc_out = np.clip(fixed.multiply_by_quantized_multiplier(cc_x - cc_zin, ccm, ccsh) + cc_zout,
                     fixed.INT8_MIN, fixed.INT8_MAX)
    for nm_, arr in [("cc_x", cc_x), ("cc_zin", cc_zin), ("cc_zout", cc_zout),
                     ("cc_mant", ccm), ("cc_sh", ccsh), ("cc_out", cc_out)]:
        _write(nm_ + ".hex", arr)

    # ---- conv_tile: 16->16 single-pass conv + per-ch requant + LUT ---------
    Nc, Kc, Pc = 16, 16, 32
    Wc = rng.integers(-127, 128, size=(Kc, Nc), dtype=np.int64)   # W_arr[ic][oc]
    Acv = rng.integers(-128, 128, size=(Kc, Pc), dtype=np.int64)  # A[ic][p]
    acc = Wc.T @ Acv                                              # out[oc][p] INT32
    ct_bias = rng.integers(-(1 << 16), 1 << 16, Nc).astype(np.int64)
    ct_M = rng.uniform(1e-4, 3e-3, Nc)        # small M -> requant lands in int8
    ct_mant = np.empty(Nc, np.int64); ct_sh = np.empty(Nc, np.int64)
    for jc in range(Nc):
        ct_mant[jc], ct_sh[jc] = fixed.quantize_multiplier(float(ct_M[jc]))
    ct_n = (-ct_sh).astype(np.int64)
    ct_zout = int(rng.integers(-128, 128))
    rq = ops.requantize_per_channel(acc, ct_bias, ct_mant, ct_sh, ct_zout, ch_axis=0)
    yct = ops.apply_lut(rq, lut)              # reuse the LeakyReLU table above
    _write("ct_w.hex", Wc)                    # index ic*N + oc
    _write("ct_a.hex", Acv.T)                 # index p*K + ic
    _write("ct_bias.hex", ct_bias)
    _write("ct_mant.hex", ct_mant)
    _write("ct_n.hex", ct_n)
    _write("ct_zout.hex", np.array([ct_zout], dtype=np.int64))
    _write("ct_y.hex", yct.T)                 # index p*N + oc

    # ---- ABUF: accumulate NPASS column-vectors per position, in place ------
    # bank[lane][pos] = sum over passes of din[pass][pos][lane]; first pass
    # clears, the rest add. Magnitude bounded so the NPASS-sum stays in INT32.
    AB_NLANES, AB_P, AB_NPASS = 16, 40, 18
    ab_din = rng.integers(-(1 << 20), 1 << 20,
                          size=(AB_NPASS, AB_P, AB_NLANES), dtype=np.int64)
    ab_exp = ab_din.sum(axis=0)                       # (P, NLANES)
    _write("ab_din.hex", ab_din)        # index (pass*P + p)*NLANES + lane
    _write("ab_exp.hex", ab_exp)        # index p*NLANES + lane

    # ---- conv_engine: a real conv (Cin>16, K>1) decomposed into the dataflow
    #      (tap × ic-tile) passes, accumulated in ABUF, then requant + LUT -----
    Cin_e, Cout_e, KH_e, KW_e = 32, 16, 3, 3
    He = We = 8
    stride_e, pad_e = 1, 1
    za_e = int(rng.integers(-20, 21))                 # act zero-point = pad value
    x_e = rng.integers(-128, 128, size=(1, Cin_e, He, We), dtype=np.int64).astype(np.int8)
    w_e = rng.integers(-127, 128, size=(Cout_e, Cin_e, KH_e, KW_e), dtype=np.int64).astype(np.int8)
    acc_e = ops.conv2d_int8(x_e, w_e, stride=stride_e, pad=pad_e, pad_value=za_e)
    Pe = acc_e.shape[2] * acc_e.shape[3]
    acc_flat = acc_e.reshape(Cout_e, Pe)              # (Cout, P) INT32

    ce_bias = rng.integers(-(1 << 16), 1 << 16, Cout_e).astype(np.int64)
    ce_M = rng.uniform(1e-4, 3e-3, Cout_e)
    ce_mant = np.empty(Cout_e, np.int64); ce_sh = np.empty(Cout_e, np.int64)
    for jc in range(Cout_e):
        ce_mant[jc], ce_sh[jc] = fixed.quantize_multiplier(float(ce_M[jc]))
    ce_n = (-ce_sh).astype(np.int64)
    ce_zout = int(rng.integers(-128, 128))
    ce_rq = ops.requantize_per_channel(acc_flat, ce_bias, ce_mant, ce_sh, ce_zout, ch_axis=0)
    ce_y = ops.apply_lut(ce_rq, lut)                  # (Cout, P) int8 (LeakyReLU)

    # decompose into passes matching _im2col's reduction order (ic*K² + kh*KW + kw)
    cols, _, _ = ops._im2col(x_e.astype(np.int64), KH_e, KW_e, stride_e, pad_e, 1, za_e)
    cols2 = cols.reshape(1, Cin_e * KH_e * KW_e, Pe)[0]            # (Ktot, P)
    w2 = w_e.astype(np.int64).reshape(Cout_e, Cin_e * KH_e * KW_e)  # (Cout, Ktot)
    KK = KH_e * KW_e
    NPASS_e = KK * (Cin_e // 16)
    pw, pa = [], []
    for tap in range(KK):                             # k-tap outer (doc §3.1 loop nest)
        for ict in range(Cin_e // 16):                # ic-tile inner
            idx = [ic * KK + tap for ic in range(ict * 16, ict * 16 + 16)]
            pw.append(w2[:, idx].T)                   # (16 ic_local, Cout)
            pa.append(cols2[idx, :].T)                # (P, 16 ic_local)
    pw = np.stack(pw); pa = np.stack(pa)              # (NPASS,16,Cout), (NPASS,P,16)
    chk = sum(pw[i].T @ pa[i].T for i in range(NPASS_e))          # (Cout, P)
    assert np.array_equal(chk, acc_flat), "conv pass decomposition != conv2d_int8"

    _write("ce_w.hex", pw)         # index (pass*K + ic_local)*N + oc
    _write("ce_a.hex", pa)         # index (pass*P + p)*K + ic_local
    _write("ce_bias.hex", ce_bias)
    _write("ce_mant.hex", ce_mant)
    _write("ce_n.hex", ce_n)
    _write("ce_zout.hex", np.array([ce_zout], dtype=np.int64))
    _write("ce_y.hex", ce_y.T)     # index p*N + oc

    # ---- winform (im2col-in-hardware): the window former reproduces _im2col --
    # Proven bit-exact for (A) symmetric stride-1 conv, (B) asymmetric SAME
    # stride-2 conv (begin+end pad — the descriptor-v0.1 carry-forward), (P) the
    # maxpool sentinel (same windows, INT8_MIN fill), and (U) nearest-2x upsample.
    # Channel SLICE is covered free by ic_plane_base (the ict=1 base in A/B/P).
    # IBUF channel-plane-major: word = ic_tile*Hin*Win + iy*Win + ix, 16 channels
    # per word (lane k = channel ic_tile*16 + k), packed little-end as 16 bytes.
    def _pack16(codes):
        v = 0
        for kk in range(16):
            v |= (int(codes[kk]) & 0xFF) << (8 * kk)
        return v

    def build_ibuf(x):                              # (Cin,Hin,Win) int8 -> [128b words]
        Cin, Hin, Win = x.shape
        return [_pack16(x[t * 16:(t + 1) * 16, iy, ix])
                for t in range(Cin // 16) for iy in range(Hin) for ix in range(Win)]

    def wwords(name, words):                        # write 128-bit words (32 hex digits)
        with open(VEC / name, "w") as f:
            f.write("\n".join(format(int(w) & ((1 << 128) - 1), "032x") for w in words))
            f.write("\n")

    def conv_cols(x, KH, KW, stride, pad, pv):      # -> exp(tap,ict,p,lane), dims
        c, Hout, Wout = ops._im2col(x[None].astype(np.int64), KH, KW, stride, pad, 1, pv)
        c = c[0]                                    # (Cin,KH,KW,Hout,Wout)
        nct = x.shape[0] // 16
        Pw = Hout * Wout
        exp = np.empty((KH * KW, nct, Pw, 16), np.int64)
        for kh in range(KH):
            for kw in range(KW):
                for t in range(nct):
                    exp[kh * KW + kw, t] = c[t * 16:(t + 1) * 16, kh, kw].reshape(16, Pw).T
        return exp, Hout, Wout, Pw, nct

    def up_cols(x):                                 # nearest-2x -> exp, dims
        nct = x.shape[0] // 16
        Hin, Win = x.shape[1], x.shape[2]
        Hout, Wout = 2 * Hin, 2 * Win
        Pw = Hout * Wout
        exp = np.empty((1, nct, Pw, 16), np.int64)
        for t in range(nct):
            for oy in range(Hout):
                for ox in range(Wout):
                    exp[0, t, oy * Wout + ox] = x[t * 16:(t + 1) * 16, oy // 2, ox // 2]
        u = ops.upsample_nn2x(x[None].astype(np.int8))[0]   # cross-check vs the op
        for t in range(nct):
            assert np.array_equal(exp[0, t].T.reshape(16, Hout, Wout),
                                  u[t * 16:(t + 1) * 16]), "winform up2 != upsample_nn2x"
        return exp, Hout, Wout, Pw, nct

    x_main = rng.integers(-128, 128, size=(32, 8, 8), dtype=np.int64).astype(np.int8)
    x_up = rng.integers(-128, 128, size=(16, 4, 4), dtype=np.int64).astype(np.int8)
    za_wf = int(rng.integers(-30, 31))
    wwords("wf_ibuf_main.hex", build_ibuf(x_main))
    wwords("wf_ibuf_up.hex", build_ibuf(x_up))
    # IBUF image of the conv_engine input — feeds the winform->conv_engine
    # integration TB (im2col-in-HW driving the multi-pass GEMM, no SW columns).
    wwords("wf_ibuf_conv.hex", build_ibuf(x_e[0].astype(np.int8)))

    eA, HA, WA, PA, nA = conv_cols(x_main, 3, 3, 1, 1, za_wf)            # sym stride-1
    padB = (0, 1, 0, 1)                                                  # SAME_UPPER: stride-2 K3 on H=8
    eB, HB, WB, PB, nB = conv_cols(x_main, 3, 3, 2, padB, za_wf)
    ptB, _, plB, _ = ops._pad4(padB)
    eP, HP, WP, PP, nP = conv_cols(x_main, 3, 3, 1, 1, int(fixed.INT8_MIN))  # maxpool sentinel
    eU, HU, WU, PU, nU = up_cols(x_up)                                   # nearest-2x

    #          mode KH KW str pt  pl  Hin Win Hout Wout P  nct padval        ibsel exp
    wf_specs = [
        (0, 3, 3, 1, 1, 1, 8, 8, HA, WA, PA, nA, za_wf, 0, eA),
        (0, 3, 3, 2, ptB, plB, 8, 8, HB, WB, PB, nB, za_wf, 0, eB),
        (0, 3, 3, 1, 1, 1, 8, 8, HP, WP, PP, nP, int(fixed.INT8_MIN), 0, eP),
        (1, 1, 1, 1, 0, 0, 4, 4, HU, WU, PU, nU, 0, 1, eU),
    ]
    wf_exp_parts, wf_meta, wf_base = [], [len(wf_specs)], 0
    for (mode, KH, KW, strd, pt, pl, Hin, Win, Hout, Wout, Pw, nct, pv, ibsel, exp) in wf_specs:
        flat = exp.reshape(-1)                      # ((tap*nct + ict)*P + p)*16 + lane
        wf_exp_parts.append(flat)
        wf_meta += [mode, KH, KW, strd, 1, pt, pl, Hin, Win, Hout, Wout,
                    nct, Pw, pv, Hin * Win, ibsel, wf_base]
        wf_base += flat.size
    _write("wf_exp.hex", np.concatenate(wf_exp_parts))
    _write("wf_meta.hex", np.array(wf_meta, dtype=np.int64))

    # ---- integration layer (Phase-3 step 4a): a FULL conv layer with Cout>16,
    #      i.e. MULTIPLE oc_tiles, run through the integrated IBUF/WBUF/OBUF + DMA
    #      + winform dataflow. Same per-pass (tap,ic_tile) decomposition as
    #      conv_engine, looped over Cout/16 output-channel groups; each group is a
    #      fresh ABUF accumulation drained to a distinct OBUF base (concat
    #      placement). The drained result is the [Cout/16, P, 16] channel-plane-
    #      major tensor — the same layout as an IBUF image, so layers chain (4b).
    Cin_l, Cout_l, KH_l, KW_l = 32, 64, 3, 3
    H_l = W_l = 8
    stride_l, pad_l = 1, 1
    za_l = int(rng.integers(-20, 21))
    x_l = rng.integers(-128, 128, size=(1, Cin_l, H_l, W_l), dtype=np.int64).astype(np.int8)
    w_l = rng.integers(-127, 128, size=(Cout_l, Cin_l, KH_l, KW_l), dtype=np.int64).astype(np.int8)
    acc_l = ops.conv2d_int8(x_l, w_l, stride=stride_l, pad=pad_l, pad_value=za_l)
    P_l = acc_l.shape[2] * acc_l.shape[3]
    acc_l_flat = acc_l.reshape(Cout_l, P_l)                  # (Cout, P) INT32

    l_bias = rng.integers(-(1 << 16), 1 << 16, Cout_l).astype(np.int64)
    l_M = rng.uniform(1e-4, 3e-3, Cout_l)
    l_mant = np.empty(Cout_l, np.int64); l_sh = np.empty(Cout_l, np.int64)
    for jc in range(Cout_l):
        l_mant[jc], l_sh[jc] = fixed.quantize_multiplier(float(l_M[jc]))
    l_n = (-l_sh).astype(np.int64)
    l_zout = int(rng.integers(-128, 128))
    l_rq = ops.requantize_per_channel(acc_l_flat, l_bias, l_mant, l_sh, l_zout, ch_axis=0)
    l_y = ops.apply_lut(l_rq, lut)                           # (Cout, P) int8 (reuse LUT)

    n_oct_l = Cout_l // 16
    nct_l = Cin_l // 16
    KK_l = KH_l * KW_l
    NPASS_l = KK_l * nct_l
    cols_l, _, _ = ops._im2col(x_l.astype(np.int64), KH_l, KW_l, stride_l, pad_l, 1, za_l)
    cols2_l = cols_l.reshape(1, Cin_l * KK_l, P_l)[0]        # (Ktot, P)
    w2_l = w_l.astype(np.int64).reshape(Cout_l, Cin_l * KK_l)
    pa_l = []
    for tap in range(KK_l):                                  # activations: oc-independent
        for ict in range(nct_l):
            idx = [ic * KK_l + tap for ic in range(ict * 16, ict * 16 + 16)]
            pa_l.append(cols2_l[idx, :].T)                   # (P, 16)
    pa_l = np.stack(pa_l)                                    # (NPASS, P, 16)
    pw_l = []
    for t in range(n_oct_l):                                 # oc_tile OUTER (new vs conv_engine)
        for tap in range(KK_l):
            for ict in range(nct_l):
                idx = [ic * KK_l + tap for ic in range(ict * 16, ict * 16 + 16)]
                pw_l.append(w2_l[t * 16:(t + 1) * 16, idx].T)   # (16 ic_local, 16 oc_local)
    pw_l = np.stack(pw_l)                                    # (n_oct*NPASS, 16, 16)
    for t in range(n_oct_l):                                 # self-validate the decomposition
        chk = sum(pw_l[t * NPASS_l + i].T @ pa_l[i].T for i in range(NPASS_l))   # (16, P)
        assert np.array_equal(chk, acc_l_flat[t * 16:(t + 1) * 16]), \
            "integration-layer oc_tile decomposition != conv2d_int8"

    wwords("il_ibuf.hex", build_ibuf(x_l[0].astype(np.int8)))   # channel-plane-major feature map
    _write("il_w.hex", pw_l)        # index ((t*NPASS + pass)*K + k)*N + oc_local
    _write("il_bias.hex", l_bias)
    _write("il_mant.hex", l_mant)
    _write("il_n.hex", l_n)
    _write("il_zout.hex", np.array([l_zout], dtype=np.int64))
    _write("il_y.hex", l_y)         # index c*P + p   (channel c = t*16 + oc_local)
    _write("il_counts.hex",
           np.array([Cout_l, Cin_l, NPASS_l, P_l, H_l, W_l, KH_l, KW_l,
                     stride_l, pad_l, za_l, nct_l, n_oct_l], dtype=np.int64))

    # ---- tiled conv layer (Phase-4 step 4.3): a conv whose output footprint
    #      P = Hout*Wout EXCEEDS PMAX=128, so it cannot run in one ABUF pass-set.
    #      The sequencer must split the output into spatial (H) tiles of tile_h
    #      rows (tile_w = full Wout), DMA-filling a HALOED input row-band per tile
    #      and padding only at the TRUE image edges. Tiling is purely a HW
    #      scheduling detail: the oracle output tensor is the SAME full [Cout,P]
    #      conv result, so the tl_ vectors are produced exactly like il_ (just a
    #      larger H/W + a tile_h hint), and the per-tile RTL must reassemble to it
    #      bit-exact. Dims: Cin=32 (nct=2 -> banded multi-fill), Cout=32 (2 oc
    #      tiles -> strided per-oc drains), 12x12 -> P=144>128, tile_h=5 -> tiles
    #      5,5,2 (partial last tile + interior halo).
    Cin_t, Cout_t, KH_t, KW_t = 32, 32, 3, 3
    H_t = W_t = 12
    stride_t, pad_t = 1, 1
    tile_h_t = 5
    za_t = int(rng.integers(-20, 21))
    x_t = rng.integers(-128, 128, size=(1, Cin_t, H_t, W_t), dtype=np.int64).astype(np.int8)
    w_t = rng.integers(-127, 128, size=(Cout_t, Cin_t, KH_t, KW_t), dtype=np.int64).astype(np.int8)
    acc_t = ops.conv2d_int8(x_t, w_t, stride=stride_t, pad=pad_t, pad_value=za_t)
    P_t = acc_t.shape[2] * acc_t.shape[3]
    acc_t_flat = acc_t.reshape(Cout_t, P_t)

    t_bias = rng.integers(-(1 << 16), 1 << 16, Cout_t).astype(np.int64)
    t_M = rng.uniform(1e-4, 3e-3, Cout_t)
    t_mant = np.empty(Cout_t, np.int64); t_sh = np.empty(Cout_t, np.int64)
    for jc in range(Cout_t):
        t_mant[jc], t_sh[jc] = fixed.quantize_multiplier(float(t_M[jc]))
    t_n = (-t_sh).astype(np.int64)
    t_zout = int(rng.integers(-128, 128))
    t_rq = ops.requantize_per_channel(acc_t_flat, t_bias, t_mant, t_sh, t_zout, ch_axis=0)
    t_y = ops.apply_lut(t_rq, lut)                           # (Cout, P) int8 (reuse LUT)

    n_oct_t = Cout_t // 16
    nct_t = Cin_t // 16
    KK_t = KH_t * KW_t
    NPASS_t = KK_t * nct_t
    cols_t, _, _ = ops._im2col(x_t.astype(np.int64), KH_t, KW_t, stride_t, pad_t, 1, za_t)
    cols2_t = cols_t.reshape(1, Cin_t * KK_t, P_t)[0]        # (Ktot, P)
    w2_t = w_t.astype(np.int64).reshape(Cout_t, Cin_t * KK_t)
    pa_t = []
    for tap in range(KK_t):
        for ict in range(nct_t):
            idx = [ic * KK_t + tap for ic in range(ict * 16, ict * 16 + 16)]
            pa_t.append(cols2_t[idx, :].T)                   # (P, 16)
    pa_t = np.stack(pa_t)
    pw_t = []
    for t in range(n_oct_t):                                 # oc_tile OUTER (== il_/conv_seq)
        for tap in range(KK_t):
            for ict in range(nct_t):
                idx = [ic * KK_t + tap for ic in range(ict * 16, ict * 16 + 16)]
                pw_t.append(w2_t[t * 16:(t + 1) * 16, idx].T)
    pw_t = np.stack(pw_t)                                    # (n_oct*NPASS, 16, 16)
    for t in range(n_oct_t):                                 # self-validate the decomposition
        chk = sum(pw_t[t * NPASS_t + i].T @ pa_t[i].T for i in range(NPASS_t))
        assert np.array_equal(chk, acc_t_flat[t * 16:(t + 1) * 16]), \
            "tiled-layer oc_tile decomposition != conv2d_int8"

    wwords("tl_ibuf.hex", build_ibuf(x_t[0].astype(np.int8)))   # channel-plane-major feature map
    _write("tl_w.hex", pw_t)        # index ((t*NPASS + pass)*K + k)*N + oc_local
    _write("tl_bias.hex", t_bias)
    _write("tl_mant.hex", t_mant)
    _write("tl_n.hex", t_n)
    _write("tl_zout.hex", np.array([t_zout], dtype=np.int64))
    _write("tl_y.hex", t_y)         # index c*P + p   (channel c = t*16 + oc_local)
    _write("tl_counts.hex",
           np.array([Cout_t, Cin_t, NPASS_t, P_t, H_t, W_t, KH_t, KW_t,
                     stride_t, pad_t, za_t, nct_t, n_oct_t, tile_h_t], dtype=np.int64))

    # ---- 2-D tiled conv layer (Phase-4 W-axis tiling): the conv sequencer must
    #      split the output into a GRID of tile_h x tile_w tiles, not just rows.
    #      This is the path real models hit (Wout>>PMAX -> tile_w<Wout): the input
    #      band becomes a 2-D haloed sub-rectangle (a per-row DMA fill, narrower
    #      than the image) and each oc_tile drains row-by-row into its strided slot
    #      of the output tensor. Same oracle as a plain conv — the tw_ vectors are
    #      a normal [Cout,P] conv, and reassembling the per-2-D-tile RTL result
    #      bit-exact proves the H AND W halo/edge address-gen. Dims: Cin=32 (nct=2),
    #      Cout=32 (n_oct=2), 16x16 -> P=256>PMAX, tile_h=tile_w=6 -> tiles {6,6,4}
    #      x {6,6,4} = 9 tiles (interior halo on all sides, partial last row AND
    #      col, genuinely narrow bands cols_loaded<Win so the per-row fill fires).
    Cin_w, Cout_w, KH_w, KW_w = 32, 32, 3, 3
    H_w = W_w = 16
    stride_w, pad_w = 1, 1
    tile_h_w = tile_w_w = 6
    za_w = int(rng.integers(-20, 21))
    x_w = rng.integers(-128, 128, size=(1, Cin_w, H_w, W_w), dtype=np.int64).astype(np.int8)
    w_w = rng.integers(-127, 128, size=(Cout_w, Cin_w, KH_w, KW_w), dtype=np.int64).astype(np.int8)
    acc_w = ops.conv2d_int8(x_w, w_w, stride=stride_w, pad=pad_w, pad_value=za_w)
    P_w = acc_w.shape[2] * acc_w.shape[3]
    acc_w_flat = acc_w.reshape(Cout_w, P_w)

    w_bias = rng.integers(-(1 << 16), 1 << 16, Cout_w).astype(np.int64)
    w_M = rng.uniform(1e-4, 3e-3, Cout_w)
    w_mant = np.empty(Cout_w, np.int64); w_sh = np.empty(Cout_w, np.int64)
    for jc in range(Cout_w):
        w_mant[jc], w_sh[jc] = fixed.quantize_multiplier(float(w_M[jc]))
    w_n = (-w_sh).astype(np.int64)
    w_zout = int(rng.integers(-128, 128))
    w_rq = ops.requantize_per_channel(acc_w_flat, w_bias, w_mant, w_sh, w_zout, ch_axis=0)
    w_y = ops.apply_lut(w_rq, lut)

    n_oct_w = Cout_w // 16
    nct_w = Cin_w // 16
    KK_w = KH_w * KW_w
    NPASS_w = KK_w * nct_w
    cols_w, _, _ = ops._im2col(x_w.astype(np.int64), KH_w, KW_w, stride_w, pad_w, 1, za_w)
    cols2_w = cols_w.reshape(1, Cin_w * KK_w, P_w)[0]
    w2_w = w_w.astype(np.int64).reshape(Cout_w, Cin_w * KK_w)
    pa_w = []
    for tap in range(KK_w):
        for ict in range(nct_w):
            idx = [ic * KK_w + tap for ic in range(ict * 16, ict * 16 + 16)]
            pa_w.append(cols2_w[idx, :].T)
    pa_w = np.stack(pa_w)
    pw_w = []
    for t in range(n_oct_w):
        for tap in range(KK_w):
            for ict in range(nct_w):
                idx = [ic * KK_w + tap for ic in range(ict * 16, ict * 16 + 16)]
                pw_w.append(w2_w[t * 16:(t + 1) * 16, idx].T)
    pw_w = np.stack(pw_w)
    for t in range(n_oct_w):
        chk = sum(pw_w[t * NPASS_w + i].T @ pa_w[i].T for i in range(NPASS_w))
        assert np.array_equal(chk, acc_w_flat[t * 16:(t + 1) * 16]), \
            "2-D-tiled-layer oc_tile decomposition != conv2d_int8"

    wwords("tw_ibuf.hex", build_ibuf(x_w[0].astype(np.int8)))
    _write("tw_w.hex", pw_w)
    _write("tw_bias.hex", w_bias)
    _write("tw_mant.hex", w_mant)
    _write("tw_n.hex", w_n)
    _write("tw_zout.hex", np.array([w_zout], dtype=np.int64))
    _write("tw_y.hex", w_y)
    _write("tw_counts.hex",
           np.array([Cout_w, Cin_w, NPASS_w, P_w, H_w, W_w, KH_w, KW_w,
                     stride_w, pad_w, za_w, nct_w, n_oct_w, tile_h_w, tile_w_w],
                    dtype=np.int64))

    # ---- integration chain (Phase-3 step 4b): a SECOND conv consuming L1's
    #      activated output, proving inter-layer chaining. L1 == the il layer
    #      above (Cin=32 -> Cout=64); L2 takes l_y (Cout=64) as its Cin=64 input
    #      image. The drained [Cout/16,P,16] tensor is bit-identical in layout to
    #      build_ibuf(l_y reshaped) — channel-plane-major — so L1's HARDWARE
    #      output re-feeds directly as L2's IBUF with NO repacking; that identity
    #      is the whole point of 4b. Golden cl2_y = layer2(layer1(x)); the TB
    #      sources L2's IBUF from L1's drain region (not this golden), so a green
    #      run proves the ext->ext round trip. za2 = L1 out zero-point (the
    #      standard chain choice: a layer's output zero-point is the next layer's
    #      input zero-point / pad value).
    Cin2, Cout2, KH2, KW2 = Cout_l, 32, 3, 3
    H2 = W2 = H_l
    stride2, pad2 = 1, 1
    za2 = l_zout
    x2 = l_y.reshape(Cout_l, H_l, W_l)[None].astype(np.int8)          # (1,64,8,8)
    w2c = rng.integers(-127, 128, size=(Cout2, Cin2, KH2, KW2), dtype=np.int64).astype(np.int8)
    acc2 = ops.conv2d_int8(x2, w2c, stride=stride2, pad=pad2, pad_value=za2)
    P2 = acc2.shape[2] * acc2.shape[3]
    acc2_flat = acc2.reshape(Cout2, P2)                              # (Cout2, P2) INT32

    c2_bias = rng.integers(-(1 << 16), 1 << 16, Cout2).astype(np.int64)
    c2_M = rng.uniform(1e-4, 3e-3, Cout2)
    c2_mant = np.empty(Cout2, np.int64); c2_sh = np.empty(Cout2, np.int64)
    for jc in range(Cout2):
        c2_mant[jc], c2_sh[jc] = fixed.quantize_multiplier(float(c2_M[jc]))
    c2_n = (-c2_sh).astype(np.int64)
    c2_zout = int(rng.integers(-128, 128))
    c2_rq = ops.requantize_per_channel(acc2_flat, c2_bias, c2_mant, c2_sh, c2_zout, ch_axis=0)
    c2_y = ops.apply_lut(c2_rq, lut)                                 # (Cout2, P2) int8

    n_oct2 = Cout2 // 16
    nct2 = Cin2 // 16
    KK2 = KH2 * KW2
    NPASS2 = KK2 * nct2
    cols_c2, _, _ = ops._im2col(x2.astype(np.int64), KH2, KW2, stride2, pad2, 1, za2)
    cols2_c2 = cols_c2.reshape(1, Cin2 * KK2, P2)[0]                 # (Ktot, P)
    w2_c2 = w2c.astype(np.int64).reshape(Cout2, Cin2 * KK2)
    pa2 = []
    for tap in range(KK2):                                          # activations: oc-independent
        for ict in range(nct2):
            idx = [ic * KK2 + tap for ic in range(ict * 16, ict * 16 + 16)]
            pa2.append(cols2_c2[idx, :].T)                          # (P, 16)
    pa2 = np.stack(pa2)                                             # (NPASS2, P, 16)
    pw2 = []
    for t in range(n_oct2):                                         # oc_tile OUTER
        for tap in range(KK2):
            for ict in range(nct2):
                idx = [ic * KK2 + tap for ic in range(ict * 16, ict * 16 + 16)]
                pw2.append(w2_c2[t * 16:(t + 1) * 16, idx].T)       # (16 ic_local, 16 oc_local)
    pw2 = np.stack(pw2)                                             # (n_oct2*NPASS2, 16, 16)
    for t in range(n_oct2):                                         # self-validate the decomposition
        chk2 = sum(pw2[t * NPASS2 + i].T @ pa2[i].T for i in range(NPASS2))
        assert np.array_equal(chk2, acc2_flat[t * 16:(t + 1) * 16]), \
            "chain L2 oc_tile decomposition != conv2d_int8"

    _write("cl2_w.hex", pw2)        # index ((t*NPASS2 + pass)*K + k)*N + oc_local
    _write("cl2_bias.hex", c2_bias)
    _write("cl2_mant.hex", c2_mant)
    _write("cl2_n.hex", c2_n)
    _write("cl2_zout.hex", np.array([c2_zout], dtype=np.int64))
    _write("cl2_y.hex", c2_y)       # index c*P + p   (channel c = t*16 + oc_local)
    _write("cl2_counts.hex",
           np.array([Cout2, Cin2, NPASS2, P2, H2, W2, KH2, KW2,
                     stride2, pad2, za2, nct2, n_oct2], dtype=np.int64))

    # ---- secondary ops through the buffer path (Phase-3 step 4c) -----------
    # The four non-GEMM ops (maxpool / nearest-2x upsample / concat / eltwise),
    # already bit-exact STANDALONE (tb_secondary), now run through the integrated
    # IBUF -> winform -> sec_engine -> out_stage -> OBUF -> DMA dataflow (the same
    # path conv uses, minus the MAC array). Inputs are build_ibuf channel-plane-
    # major images; outputs are the [Cout/16, P, 16] channel-plane-major tensor
    # (chainable like a conv layer). Pool/up2 preserve the input scale (no
    # requant). Concat/eltwise carry per-tensor requant params (the same MBQM
    # formula the standalone cc_/ea_ blocks use to pin concat_rescale/eltwise_add)
    # that the TB drives into sec_engine; each is cross-checked vs the golden op.
    def _rescale(x, zin, mant, sh, zout):                    # one concat lane
        s = fixed.multiply_by_quantized_multiplier(x.astype(np.int64) - zin, mant, sh)
        return np.clip(s + zout, fixed.INT8_MIN, fixed.INT8_MAX).astype(np.int64)

    # POOL: 2x2 stride-2 maxpool, Cin=Cout=32 (2 channel-tiles), 8x8 -> 4x4.
    sp_Cin, sp_H, sp_W, sp_k, sp_str = 32, 8, 8, 2, 2
    x_sp = rng.integers(-128, 128, size=(sp_Cin, sp_H, sp_W), dtype=np.int64).astype(np.int8)
    y_sp = ops.maxpool_int8(x_sp[None], k=sp_k, stride=sp_str, pad=0)[0]      # (32,4,4)
    sp_Hout, sp_Wout = int(y_sp.shape[1]), int(y_sp.shape[2])
    sp_P = sp_Hout * sp_Wout
    sp_nct = sp_Cin // 16
    wwords("sp_ibuf.hex", build_ibuf(x_sp))
    _write("sp_y.hex", y_sp.reshape(sp_Cin, sp_P))           # index c*P + p
    _write("sp_counts.hex",
           np.array([sp_P, sp_k * sp_k, sp_nct, sp_H, sp_W, sp_k, sp_k, sp_str, 0,
                     sp_Hout, sp_Wout], dtype=np.int64))

    # UP2: nearest-2x upsample, Cin=Cout=32 (2 tiles), 4x4 -> 8x8.
    up_Cin, up_H, up_W = 32, 4, 4
    x_up2 = rng.integers(-128, 128, size=(up_Cin, up_H, up_W), dtype=np.int64).astype(np.int8)
    y_up2 = ops.upsample_nn2x(x_up2[None])[0]                # (32,8,8)
    up_Hout, up_Wout = int(y_up2.shape[1]), int(y_up2.shape[2])
    up_P = up_Hout * up_Wout
    up_nct = up_Cin // 16
    wwords("up_ibuf.hex", build_ibuf(x_up2))
    _write("up_y.hex", y_up2.reshape(up_Cin, up_P))          # index c*P + p
    _write("up_counts.hex",
           np.array([up_P, up_nct, up_H, up_W, up_Hout, up_Wout], dtype=np.int64))

    # CONCAT: join two 16-ch inputs (different input scales, one M>=1 so the MBQM
    # left-shift path runs) into a 32-ch output at adjacent channel-group slots.
    cc_H, cc_W = 8, 8
    cc_P = cc_H * cc_W
    xca = rng.integers(-128, 128, size=(16, cc_H, cc_W), dtype=np.int64).astype(np.int8)
    xcb = rng.integers(-128, 128, size=(16, cc_H, cc_W), dtype=np.int64).astype(np.int8)
    sca, scb, sco = 0.2, 0.05, 0.13                          # M_a=s_a/s_o>=1, M_b<1
    zca = int(rng.integers(-128, 128)); zcb = int(rng.integers(-128, 128))
    zco = int(rng.integers(-128, 128))
    cma, csa = fixed.quantize_multiplier(sca / sco)
    cmb, csb = fixed.quantize_multiplier(scb / sco)
    yca = _rescale(xca, zca, cma, csa, zco)                  # out channels [0,16)
    ycb = _rescale(xcb, zcb, cmb, csb, zco)                  # out channels [16,32)
    cc_y = np.concatenate([yca.reshape(16, cc_P), ycb.reshape(16, cc_P)], axis=0)  # (32,P)
    ref_cc = ops.concat_rescale([(xca[None], QParams(sca, zca)),
                                 (xcb[None], QParams(scb, zcb))], QParams(sco, zco))[0]
    assert np.array_equal(cc_y, ref_cc.reshape(32, cc_P)), "concat integration != ops.concat_rescale"
    wwords("cci_a.hex", build_ibuf(xca))
    wwords("cci_b.hex", build_ibuf(xcb))
    _write("cci_y.hex", cc_y)                                # index c*P + p
    _write("cci_params.hex", np.array([zca, cma, csa, zcb, cmb, csb, zco], dtype=np.int64))
    _write("cci_counts.hex", np.array([cc_P, 2, cc_H, cc_W], dtype=np.int64))

    # ELT: TFLite scale-aligned add of two 32-ch inputs (2 tiles), 8x8.
    el_Cin, el_H, el_W = 32, 8, 8
    el_P = el_H * el_W
    el_nct = el_Cin // 16
    xea = rng.integers(-128, 128, size=(el_Cin, el_H, el_W), dtype=np.int64).astype(np.int8)
    xeb = rng.integers(-128, 128, size=(el_Cin, el_H, el_W), dtype=np.int64).astype(np.int8)
    sea, seb, seo = 0.06, 0.09, 0.15
    zea = int(rng.integers(-128, 128)); zeb = int(rng.integers(-128, 128))
    zeo = int(rng.integers(-128, 128))
    LSx = 20
    tmx = 2.0 * max(sea, seb)
    eam, eash = fixed.quantize_multiplier(sea / tmx)
    ebm, ebsh = fixed.quantize_multiplier(seb / tmx)
    eom, eosh = fixed.quantize_multiplier(tmx / (seo * (1 << LSx)))
    a_s = fixed.multiply_by_quantized_multiplier((xea.astype(np.int64) - zea) << LSx, eam, eash)
    b_s = fixed.multiply_by_quantized_multiplier((xeb.astype(np.int64) - zeb) << LSx, ebm, ebsh)
    y_el = np.clip(fixed.multiply_by_quantized_multiplier(a_s + b_s, eom, eosh) + zeo,
                   fixed.INT8_MIN, fixed.INT8_MAX).astype(np.int64)
    ref_el = ops.eltwise_add_int8(xea[None], QParams(sea, zea), xeb[None], QParams(seb, zeb),
                                  QParams(seo, zeo), left_shift=LSx)[0]
    assert np.array_equal(y_el.reshape(el_Cin, el_P), ref_el.reshape(el_Cin, el_P)), \
        "eltwise integration != ops.eltwise_add_int8"
    wwords("eli_a.hex", build_ibuf(xea))
    wwords("eli_b.hex", build_ibuf(xeb))
    _write("eli_y.hex", y_el.reshape(el_Cin, el_P))          # index c*P + p
    _write("eli_params.hex",
           np.array([zea, zeb, zeo, eam, ebm, eom, eash, ebsh, eosh], dtype=np.int64))
    _write("eli_counts.hex", np.array([el_P, el_nct, el_H, el_W], dtype=np.int64))

    # ---- golden subgraph (Phase-3 step 4d): a small heterogeneous DAG run
    #      end-to-end through the integrated dataflow — conv_engine AND sec_engine
    #      chained over mixed op types, with a skip + slice + concat. (nano_yolo
    #      proper needs spatial tiling — P up to 1024 — and Cin=3; deferred. This
    #      fitting subgraph keeps every P<=64 and channels mult of 16 while
    #      exercising the same integrated op set: conv/pool/up2/eltwise/concat.)
    #        x0(16,8,8)
    #         L1 conv 16->32 3x3 s1p1 +LReLU  -> c1(32,8,8)   [conv_engine, 2 oct]
    #         L2 maxpool 2x2 s2 (c1)          -> p2(32,4,4)   [sec POOL]
    #         L3 conv 32->16 3x3 s1p1 +LReLU  -> c3(16,4,4)   [conv_engine]
    #         L4 upsample2x (c3)              -> u4(16,8,8)   [sec UP2]
    #         L5 eltwise(u4, c1[0:16])        -> e5(16,8,8)   [sec ELT: skip + slice]
    #         L6 concat(e5, u4)               -> out(32,8,8)  [sec CONCAT]
    #      Conv requant uses arbitrary per-ch M (like the il block); eltwise/concat
    #      use assigned per-tensor scales (like the 4c blocks). Each tensor's zp is
    #      the inter-layer contract (conv pad = producer zp; pool/up2 preserve zp).
    def _sg_conv(tag, x, zin, Cout, zout):                   # 3x3 s1p1 conv + LReLU
        Cin, H, W = x.shape
        w = rng.integers(-127, 128, size=(Cout, Cin, 3, 3), dtype=np.int64).astype(np.int8)
        acc = ops.conv2d_int8(x[None].astype(np.int64), w, stride=1, pad=1, pad_value=zin)
        P = acc.shape[2] * acc.shape[3]; accf = acc.reshape(Cout, P)
        bias = rng.integers(-(1 << 16), 1 << 16, Cout).astype(np.int64)
        Mv = rng.uniform(1e-4, 3e-3, Cout)
        mant = np.empty(Cout, np.int64); sh = np.empty(Cout, np.int64)
        for jc in range(Cout):
            mant[jc], sh[jc] = fixed.quantize_multiplier(float(Mv[jc]))
        y = ops.apply_lut(ops.requantize_per_channel(accf, bias, mant, sh, zout, ch_axis=0), lut)
        n_oct = Cout // 16; nct = Cin // 16; KK = 9; NPASS = KK * nct
        cols, _, _ = ops._im2col(x[None].astype(np.int64), 3, 3, 1, 1, 1, zin)
        cols2 = cols.reshape(1, Cin * KK, P)[0]; w2 = w.astype(np.int64).reshape(Cout, Cin * KK)
        pa = np.stack([cols2[[ic * KK + tap for ic in range(ict * 16, ict * 16 + 16)], :].T
                       for tap in range(KK) for ict in range(nct)])
        pw = np.stack([w2[t * 16:(t + 1) * 16, [ic * KK + tap for ic in range(ict * 16, ict * 16 + 16)]].T
                       for t in range(n_oct) for tap in range(KK) for ict in range(nct)])
        for t in range(n_oct):
            chk = sum(pw[t * NPASS + i].T @ pa[i].T for i in range(NPASS))
            assert np.array_equal(chk, accf[t * 16:(t + 1) * 16]), f"{tag} oc_tile decomp"
        wwords(f"{tag}_ibuf.hex", build_ibuf(x.astype(np.int8)))
        _write(f"{tag}_w.hex", pw); _write(f"{tag}_bias.hex", bias)
        _write(f"{tag}_mant.hex", mant); _write(f"{tag}_n.hex", -sh)
        _write(f"{tag}_zout.hex", np.array([zout], dtype=np.int64)); _write(f"{tag}_y.hex", y)
        _write(f"{tag}_counts.hex", np.array([Cout, Cin, NPASS, P, H, W, nct, n_oct, zin], dtype=np.int64))
        return y.reshape(Cout, acc.shape[2], acc.shape[3])

    sg_za0 = int(rng.integers(-20, 21))
    sg_x0 = rng.integers(-128, 128, size=(16, 8, 8), dtype=np.int64).astype(np.int8)
    sg_z1 = int(rng.integers(-128, 128)); sg_z3 = int(rng.integers(-128, 128))
    sg_c1 = _sg_conv("sg_l1", sg_x0, sg_za0, 32, sg_z1)              # (32,8,8)  conv_engine
    sg_p2 = ops.maxpool_int8(sg_c1[None], k=2, stride=2, pad=0)[0]   # (32,4,4)  sec POOL
    _write("sg_l2_y.hex", sg_p2.reshape(32, 16))
    _write("sg_l2_counts.hex", np.array([16, 4, 2, 8, 8, 2, 2, 2, 0, 4, 4], dtype=np.int64))
    sg_c3 = _sg_conv("sg_l3", sg_p2, sg_z1, 16, sg_z3)              # (16,4,4)  conv_engine
    sg_u4 = ops.upsample_nn2x(sg_c3[None])[0]                       # (16,8,8)  sec UP2
    _write("sg_l4_y.hex", sg_u4.reshape(16, 64))
    _write("sg_l4_counts.hex", np.array([64, 1, 4, 4, 8, 8], dtype=np.int64))
    # L5 eltwise(u4, c1[0:16]): A=u4 (s_c3,z3), B=c1[:16] (s_c1,z1) -> e5 (s_e5,ze5)
    sg_c1sl = sg_c1[:16]
    s_c3v, s_c1v, s_e5v = 0.07, 0.05, 0.12
    sg_ze5 = int(rng.integers(-128, 128))
    qa5 = QParams(s_c3v, sg_z3); qb5 = QParams(s_c1v, sg_z1); qo5 = QParams(s_e5v, sg_ze5)
    sg_e5 = ops.eltwise_add_int8(sg_u4[None], qa5, sg_c1sl[None], qb5, qo5, left_shift=20)[0]   # (16,8,8)
    t5 = 2.0 * max(s_c3v, s_c1v)
    a5m, a5s = fixed.quantize_multiplier(s_c3v / t5); b5m, b5s = fixed.quantize_multiplier(s_c1v / t5)
    o5m, o5s = fixed.quantize_multiplier(t5 / (s_e5v * (1 << 20)))
    _write("sg_l5_y.hex", sg_e5.reshape(16, 64))
    _write("sg_l5_params.hex", np.array([sg_z3, sg_z1, sg_ze5, a5m, b5m, o5m, a5s, b5s, o5s], dtype=np.int64))
    _write("sg_l5_counts.hex", np.array([64, 1, 8, 8], dtype=np.int64))
    # L6 concat(e5, u4): A=e5 (s_e5,ze5)->ch[0:16], B=u4 (s_c3,z3)->ch[16:32] -> out (s_out,zo)
    s_outv = 0.15; sg_zo = int(rng.integers(-128, 128))
    sg_out = ops.concat_rescale([(sg_e5[None], qo5), (sg_u4[None], qa5)], QParams(s_outv, sg_zo))[0]  # (32,8,8)
    a6m, a6s = fixed.quantize_multiplier(s_e5v / s_outv); b6m, b6s = fixed.quantize_multiplier(s_c3v / s_outv)
    _write("sg_l6_y.hex", sg_out.reshape(32, 64))            # FINAL subgraph output
    _write("sg_l6_params.hex", np.array([sg_ze5, a6m, a6s, sg_z3, b6m, b6s, sg_zo], dtype=np.int64))
    _write("sg_l6_counts.hex", np.array([64, 2, 8, 8], dtype=np.int64))

    _write("counts.hex",
           np.array([ns, nr, nm, nq, T, K, P, NMP, NEA, NCC, Pc,
                     AB_NPASS, AB_P, NPASS_e, Pe,
                     He, We, KH_e, KW_e, stride_e, pad_e, za_e, Cin_e], dtype=np.int64))
    print(f"exported vectors -> {VEC}")
    print(f"  srdhm={ns} rdbpot={nr} mbqm={nm} requant={nq} pe_col={T}x{K} "
          f"array={P}pos maxpool={NMP} eltadd={NEA} concat={NCC}")
    print(f"  abuf={AB_NPASS}pass×{AB_P}pos  conv_engine={NPASS_e}pass×{Pe}pos "
          f"(Cin={Cin_e},K={KH_e}×{KW_e})")
    print(f"  winform={len(wf_specs)} cases (sym/asym-SAME/pool/up2), za={za_wf}, "
          f"exp={wf_base}")
    print(f"  chain: L1 {Cin_l}->{Cout_l} -> L2 {Cin2}->{Cout2} "
          f"({NPASS2}pass×{P2}pos), ext->ext->ext")
    print(f"  sec_path 4c: pool {sp_Cin}ch {sp_H}x{sp_W}->{sp_Hout}x{sp_Wout}, "
          f"up2 {up_Cin}ch {up_H}x{up_W}->{up_Hout}x{up_Wout}, "
          f"concat 2x16->32 ({cc_P}pos), eltadd {el_Cin}ch ({el_P}pos), all ext->ext")


if __name__ == "__main__":
    main()
