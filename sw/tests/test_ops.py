import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import ops, quant, fixed


def _ref_quant_conv(x_q, z_in, w_q, b_quant, mant, shift, z_out, stride, pad):
    """Explicit (qa - z_in)*qw reference with separate bias, same requant."""
    N, Cin, H, W = x_q.shape
    Cout, _, KH, KW = w_q.shape
    Ho, Wo = ops.conv_output_dims(H, W, KH, KW, stride, pad, 1)
    xp = np.full((N, Cin, H + 2 * pad, W + 2 * pad), z_in, np.int64)
    xp[:, :, pad:pad + H, pad:pad + W] = x_q
    acc = np.zeros((N, Cout, Ho, Wo), np.int64)
    for oc in range(Cout):
        for c in range(Cin):
            for i in range(KH):
                for j in range(KW):
                    win = xp[:, c, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
                    acc[:, oc] += (win - z_in) * int(w_q[oc, c, i, j])
    acc += b_quant[None, :, None, None]
    scaled = fixed.multiply_by_quantized_multiplier(
        acc, mant.reshape(1, -1, 1, 1), shift.reshape(1, -1, 1, 1))
    return np.clip(scaled + z_out, -128, 127).astype(np.int8)


def test_conv_zeropoint_fold_is_exact():
    rng = np.random.default_rng(3)
    for (Cin, Cout, K, stride, pad) in [(5, 7, 3, 1, 1), (4, 8, 1, 1, 0),
                                        (6, 6, 3, 2, 1), (3, 5, 3, 1, 0)]:
        x_real = rng.standard_normal((1, Cin, 11, 11))
        w_real = rng.standard_normal((Cout, Cin, K, K)) * 0.4
        b_real = rng.standard_normal(Cout) * 0.2
        s_in, z_in, s_out, z_out = 0.05, -7, 0.04, 5
        qa = quant.QParams(s_in, z_in)
        x_q = qa.quantize(x_real)
        w_q, s_w = quant.quantize_weights_per_channel(w_real)
        b_eff = quant.fold_conv_bias(b_real, s_in, s_w, z_in, w_q)
        mant, shift = quant.conv_effective_multiplier(s_in, s_w, s_out)
        acc = ops.conv2d_int8(x_q, w_q, stride, pad, 1, pad_value=z_in)
        got = ops.requantize_per_channel(acc, b_eff, mant, shift, z_out)
        b_quant = np.round(b_real / (s_in * s_w)).astype(np.int64)
        ref = _ref_quant_conv(x_q, z_in, w_q, b_quant, mant, shift, z_out, stride, pad)
        assert np.array_equal(got, ref), (Cin, Cout, K, stride, pad)


def test_conv_overflow_guard():
    # Realistic YOLO layers never overflow INT32: worst real reduction is
    # Cin*K*K ~ 512*9 = 4608, and overflow needs Cin*K*K > 2^31/127^2 ~= 133k.
    x = np.full((1, 512, 4, 4), 127, np.int8)
    w = np.full((8, 512, 3, 3), 127, np.int8)        # 512*9*127^2 = 7.4e7 << 2^31
    ops.conv2d_int8(x, w, pad=1)                      # must not raise
    # An absurd reduction depth does overflow and must be caught.
    xo = np.full((1, 200_000, 1, 1), 127, np.int8)   # 200000*127^2 = 3.2e9 > 2^31
    wo = np.full((1, 200_000, 1, 1), 127, np.int8)
    try:
        ops.conv2d_int8(xo, wo)
        raised = False
    except OverflowError:
        raised = True
    assert raised


def test_maxpool_matches_naive_with_pad():
    rng = np.random.default_rng(4)
    x = rng.integers(-128, 128, (1, 3, 7, 7), np.int8)
    got = ops.maxpool_int8(x, k=2, stride=1, pad=0)
    # naive
    exp = np.empty((1, 3, 6, 6), np.int8)
    for c in range(3):
        for i in range(6):
            for j in range(6):
                exp[0, c, i, j] = x[0, c, i:i + 2, j:j + 2].max()
    assert np.array_equal(got, exp)


def test_maxpool_same_upper_stride1_asymmetric_pad():
    """ONNX auto_pad=SAME_UPPER, k=2, s=1: pad (0,1,0,1) keeps the spatial size; the
    bottom/right edge windows clamp (the INT8_MIN pad never wins). This is the
    YOLOv3-tiny stride-1 pool — its bit-exact golden behavior."""
    rng = np.random.default_rng(7)
    x = rng.integers(-128, 128, (1, 2, 5, 5), np.int8)
    got = ops.maxpool_int8(x, k=2, stride=1, pad=(0, 1, 0, 1))   # (t,b,l,r)
    assert got.shape == (1, 2, 5, 5)                              # size preserved
    exp = np.empty((1, 2, 5, 5), np.int8)
    for c in range(2):
        for i in range(5):
            for j in range(5):
                win = x[0, c, i:i + 2, j:j + 2]                  # clamps at the last row/col
                exp[0, c, i, j] = win.max()
    assert np.array_equal(got, exp)


def test_upsample_replicates():
    x = np.arange(4, dtype=np.int8).reshape(1, 1, 2, 2)
    u = ops.upsample_nn2x(x)
    assert u.shape == (1, 1, 4, 4)
    assert u[0, 0, 0, 0] == 0 and u[0, 0, 0, 1] == 0 and u[0, 0, 2, 2] == 3


def test_concat_rescale_doubles_codes():
    x = np.array([[10, -20, 30]], np.int8).reshape(1, 3, 1, 1)
    out = ops.concat_rescale([(x, quant.QParams(0.04, 0))], quant.QParams(0.02, 0))
    # M = 0.04/0.02 = 2 -> codes double (within 1 LSB)
    assert np.max(np.abs(out.astype(int) - 2 * x.astype(int))) <= 1


def test_eltwise_add_matches_float():
    rng = np.random.default_rng(5)
    a = rng.integers(-100, 100, (1, 4, 3, 3), np.int8)
    b = rng.integers(-100, 100, (1, 4, 3, 3), np.int8)
    qa, qb, qo = quant.QParams(0.03, -2), quant.QParams(0.05, 4), quant.QParams(0.06, 1)
    got = ops.eltwise_add_int8(a, qa, b, qb, qo)
    real = qa.dequantize(a) + qb.dequantize(b)
    exp = qo.quantize(real)
    assert np.max(np.abs(got.astype(int) - exp.astype(int))) <= 2


def test_slice_channels_is_exact_view():
    # YOLOv4-tiny CSP route-group: select the second half of channels, unchanged codes.
    from argus.graph import SliceLayer
    x = (np.arange(2 * 8 * 3 * 3) % 200 - 100).astype(np.int8).reshape(2, 8, 3, 3)
    assert np.array_equal(ops.slice_channels(x, 4, 8), x[:, 4:8])
    assert np.array_equal(ops.slice_channels(x, 0, 4), x[:, 0:4])
    qp = quant.QParams(0.1, 3)
    out, oqp = SliceLayer("s", "in", 4, 8).run({"in": (x, qp)})
    assert np.array_equal(out, x[:, 4:8]) and oqp is qp     # pure view: QParams unchanged


def test_descriptor_slice_op_roundtrips():
    from argus import descriptor as D
    d = D.Descriptor(op=D.OP.SLICE, cin=128, cout=128, hin=26, win=26, hout=26, wout=26,
                     in_addr=0x1000, out_addr=0x2000).validate()
    d2 = D.Descriptor.unpack(d.pack())
    assert d2.op == D.OP.SLICE and D.OP.NAMES[d2.op] == "SLICE"
    assert d2.cout == 128 and d2.in_addr == 0x1000
