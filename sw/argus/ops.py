"""Bit-exact integer operators — the golden datapath.

Every function here mirrors exactly what the RTL will compute, so a Phase-2 RTL
block can be checked bit-for-bit against it. Tensor layout: activations NCHW,
weights OIHW (ONNX/PyTorch convention).

The convolution computes a *raw* INT8xINT8 MAC in INT32 (no per-element
zero-point subtraction — see quant.fold_conv_bias for why padding uses the
activation zero-point so the folded-bias correction cancels at the borders).
"""
from __future__ import annotations

import numpy as np

from . import fixed
from .quant import QParams


# --------------------------------------------------------------------------- #
# Convolution (raw INT8 MAC -> INT32) and per-channel requantize.             #
# --------------------------------------------------------------------------- #
def _pad4(pad):
    """Normalize a pad spec to (top, bottom, left, right). A scalar is symmetric;
    a 4-tuple is (t,b,l,r) — needed for ONNX SAME_UPPER (e.g. stride-1 maxpool)."""
    if isinstance(pad, (tuple, list)):
        if len(pad) == 4:
            return tuple(int(p) for p in pad)
        if len(pad) == 2:
            return (int(pad[0]), int(pad[0]), int(pad[1]), int(pad[1]))
        raise ValueError(f"pad must be scalar, 2-tuple, or 4-tuple; got {pad}")
    p = int(pad)
    return (p, p, p, p)


def conv_output_dims(H, W, KH, KW, stride, pad, dilation):
    pt, pb, pl, pr = _pad4(pad)
    Hout = (H + pt + pb - dilation * (KH - 1) - 1) // stride + 1
    Wout = (W + pl + pr - dilation * (KW - 1) - 1) // stride + 1
    return Hout, Wout


def _im2col(x, KH, KW, stride, pad, dilation, pad_value):
    N, C, H, W = x.shape
    pt, pb, pl, pr = _pad4(pad)
    Hout, Wout = conv_output_dims(H, W, KH, KW, stride, pad, dilation)
    xp = np.full((N, C, H + pt + pb, W + pl + pr), pad_value, dtype=np.int64)
    xp[:, :, pt:pt + H, pl:pl + W] = x
    cols = np.empty((N, C, KH, KW, Hout, Wout), dtype=np.int64)
    for i in range(KH):
        i0 = i * dilation
        for j in range(KW):
            j0 = j * dilation
            cols[:, :, i, j, :, :] = xp[:, :, i0:i0 + stride * Hout:stride,
                                            j0:j0 + stride * Wout:stride]
    return cols, Hout, Wout


def conv2d_int8(x_int8, w_int8, stride=1, pad=0, dilation=1, pad_value=0):
    """Raw INT8 convolution accumulated in INT32.

    x_int8 (N,Cin,H,W) int8; w_int8 (Cout,Cin,KH,KW) int8. ``pad_value`` is the
    activation zero-point (codes inserted at borders). Returns INT32
    (N,Cout,Hout,Wout). Raises if the accumulator would exceed INT32 (a real HW
    overflow the compiler must prevent by tiling/scaling).
    """
    x_int8 = np.asarray(x_int8, dtype=np.int8)
    w_int8 = np.asarray(w_int8, dtype=np.int8)
    N, Cin, H, W = x_int8.shape
    Cout, Cin_w, KH, KW = w_int8.shape
    assert Cin == Cin_w, (x_int8.shape, w_int8.shape)
    cols, Hout, Wout = _im2col(x_int8.astype(np.int64), KH, KW, stride, pad, dilation, int(pad_value))
    cols2 = cols.reshape(N, Cin * KH * KW, Hout * Wout)        # (N, K, P)
    w2 = w_int8.astype(np.int64).reshape(Cout, Cin * KH * KW)  # (Cout, K)
    # INT8·INT8 → INT32 reduction. The arithmetic is integer, but we evaluate the
    # matmul in float64: BLAS makes it ~10-50× faster than an integer einsum and the
    # result is *bit-identical*. Every product (|w·x| ≤ 127·128) and every partial
    # sum (|acc| stays < 2³¹ for real layers, ≪ 2⁵³) is exactly representable in
    # float64, so no rounding occurs and accumulation order is irrelevant. Pinned by
    # the bit-exactness suite (test_ops / test_quant). np.rint is a safety no-op.
    acc = np.rint(np.matmul(w2.astype(np.float64), cols2.astype(np.float64)))  # (N,Cout,P)
    acc = acc.reshape(N, Cout, Hout, Wout)
    if np.any(np.abs(acc) > fixed.INT32_MAX):
        raise OverflowError("conv INT32 accumulator overflow (reduce tile / rescale)")
    return acc.astype(np.int64)


def requantize_per_channel(acc_int32, b_eff, mant, shift, z_out,
                           qmin=fixed.INT8_MIN, qmax=fixed.INT8_MAX, ch_axis=1):
    """acc + bias -> M0.2^-n per channel -> + z_out -> saturate -> int8.

    b_eff/mant/shift are per-output-channel 1-D arrays placed on ``ch_axis``.
    """
    acc = np.asarray(acc_int32, dtype=np.int64)
    bshape = [1] * acc.ndim
    bshape[ch_axis] = -1
    biased = acc + np.asarray(b_eff, dtype=np.int64).reshape(bshape)
    scaled = fixed.multiply_by_quantized_multiplier(
        biased,
        np.asarray(mant, dtype=np.int64).reshape(bshape),
        np.asarray(shift, dtype=np.int64).reshape(bshape),
    )
    out = scaled + np.int64(z_out)
    return np.clip(out, qmin, qmax).astype(np.int8)


def apply_lut(x_int8, lut):
    """Index a 256-entry INT8->INT8 LUT by (code + 128)."""
    lut = np.asarray(lut, dtype=np.int8)
    assert lut.shape == (256,), lut.shape
    return lut[np.asarray(x_int8, dtype=np.int64) + 128]


# --------------------------------------------------------------------------- #
# Secondary ops (operate directly on INT8 codes).                             #
# --------------------------------------------------------------------------- #
def maxpool_int8(x_int8, k=2, stride=2, pad=0):
    """Windowed max. Out-of-bounds (padding) uses INT8_MIN as -inf sentinel,
    which is exact: any in-bounds code >= -128 dominates it."""
    x = np.asarray(x_int8, dtype=np.int8)
    N, C, H, W = x.shape
    pt, pb, pl, pr = _pad4(pad)
    Hout, Wout = conv_output_dims(H, W, k, k, stride, pad, 1)
    xp = np.full((N, C, H + pt + pb, W + pl + pr), fixed.INT8_MIN, dtype=np.int8)
    xp[:, :, pt:pt + H, pl:pl + W] = x
    out = np.full((N, C, Hout, Wout), fixed.INT8_MIN, dtype=np.int8)
    for i in range(k):
        for j in range(k):
            win = xp[:, :, i:i + stride * Hout:stride, j:j + stride * Wout:stride]
            out = np.maximum(out, win)
    return out


def maxpool_sppf(x_int8, k=5):
    """SPPF-style: three chained k×k stride-1 'same' maxpools, returning the
    four tensors [x, p1, p2, p3] for concatenation (v5n stretch, Tier-2)."""
    pad = k // 2
    p1 = maxpool_int8(x_int8, k=k, stride=1, pad=pad)
    p2 = maxpool_int8(p1, k=k, stride=1, pad=pad)
    p3 = maxpool_int8(p2, k=k, stride=1, pad=pad)
    return [np.asarray(x_int8, dtype=np.int8), p1, p2, p3]


def upsample_nn2x(x_int8):
    """Nearest-neighbour 2x upsample (index replication)."""
    x = np.asarray(x_int8, dtype=np.int8)
    return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)


def slice_channels(x_int8, start, end):
    """Select channels [start:end] along axis 1 (YOLOv4-tiny CSP route-group). A pure
    INT8 view — no rescale, output QParams == input QParams. `end` may exceed C (clamped
    by numpy slicing). In HW this is free: the consumer reads from an offset address."""
    x = np.asarray(x_int8, dtype=np.int8)
    return np.ascontiguousarray(x[:, int(start):int(end)])


def concat_rescale(inputs, out_qp: QParams, axis=1):
    """Channel-concat of INT8 tensors, each rescaled to the common output
    QParams. ``inputs`` is a list of (x_int8, QParams)."""
    parts = []
    for x, qp in inputs:
        if qp.axis is not None or out_qp.axis is not None:
            raise ValueError("concat rescale is per-tensor")
        M = float(qp.scale) / float(out_qp.scale)
        mant, shift = fixed.quantize_multiplier(M)
        x = np.asarray(x, dtype=np.int64)
        scaled = fixed.multiply_by_quantized_multiplier(x - int(qp.zero_point), mant, shift)
        out = scaled + np.int64(out_qp.zero_point)
        parts.append(np.clip(out, out_qp.qmin, out_qp.qmax).astype(np.int8))
    return np.concatenate(parts, axis=axis)


def eltwise_add_int8(a_int8, qa: QParams, b_int8, qb: QParams, out_qp: QParams,
                     left_shift: int = 20):
    """TFLite reference INT8 elementwise add (scale-aligned)."""
    sa, sb, so = float(qa.scale), float(qb.scale), float(out_qp.scale)
    twice_max = 2.0 * max(sa, sb)
    a_mant, a_sh = fixed.quantize_multiplier(sa / twice_max)
    b_mant, b_sh = fixed.quantize_multiplier(sb / twice_max)
    o_mant, o_sh = fixed.quantize_multiplier(twice_max / (so * (1 << left_shift)))
    a = (np.asarray(a_int8, dtype=np.int64) - int(qa.zero_point)) << left_shift
    b = (np.asarray(b_int8, dtype=np.int64) - int(qb.zero_point)) << left_shift
    a_s = fixed.multiply_by_quantized_multiplier(a, a_mant, a_sh)
    b_s = fixed.multiply_by_quantized_multiplier(b, b_mant, b_sh)
    raw = a_s + b_s
    out = fixed.multiply_by_quantized_multiplier(raw, o_mant, o_sh) + np.int64(out_qp.zero_point)
    return np.clip(out, out_qp.qmin, out_qp.qmax).astype(np.int8)
