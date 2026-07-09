"""A synthetic "nano-YOLO" that exercises the entire Phase-1 pipeline offline.

It deliberately uses every Tier-1 operator (doc 03 §2): 3x3 and 1x1 conv,
LeakyReLU, stride-2 maxpool, nearest upsample, route/concat, residual add, and
two anchor detection heads. Real YOLOv4-tiny/v3-tiny weights plug into the same
`build_quant_graph` once the heavy ONNX/Ultralytics deps are installed; until
then this proves the calibrate -> quantize -> golden -> compile flow end to end.

Flow: random float weights -> float forward pass (for calibration + an oracle)
-> choose QParams -> quantize weights, fold bias, compute requant -> Graph IR.
"""
from __future__ import annotations

import numpy as np

from .quant import QParams, quantize_weights_per_channel, fold_conv_bias, conv_effective_multiplier
from .calibrate import MinMaxCalibrator
from .ops import conv_output_dims
from .graph import Graph, ConvLayer, MaxPoolLayer, UpsampleLayer, ConcatLayer, AddLayer

NUM_CLASSES = 2
NUM_ANCHORS = 3
HEAD_CH = NUM_ANCHORS * (5 + NUM_CLASSES)          # 21
INPUT_SHAPE = (1, 3, 32, 32)

# Topology: (kind, name, args...). 'act' None => linear.
_SPEC = [
    ("conv", "conv1", "input", 3, 8, 3, 1, 1, "leaky"),
    ("pool", "pool1", "conv1", 2, 2, 0),
    ("conv", "conv2", "pool1", 8, 16, 3, 1, 1, "leaky"),
    ("pool", "pool2", "conv2", 2, 2, 0),
    ("conv", "conv3", "pool2", 16, 32, 3, 1, 1, "leaky"),
    ("conv", "conv3r", "conv3", 32, 32, 3, 1, 1, "leaky"),
    ("add", "add1", ["conv3", "conv3r"]),
    ("conv", "conv4", "add1", 32, 16, 1, 1, 0, "leaky"),
    ("up", "up1", "conv4"),
    ("concat", "cc1", ["up1", "conv2"]),
    ("conv", "conv5", "cc1", 32, 16, 3, 1, 1, "leaky"),
    ("conv", "head_s", "add1", 32, HEAD_CH, 1, 1, 0, None),     # 8x8 head
    ("conv", "head_l", "conv5", 16, HEAD_CH, 1, 1, 0, None),    # 16x16 head
]
OUTPUTS = ["head_s", "head_l"]


def _rand_weights(seed=20260529):
    rng = np.random.default_rng(seed)
    W, B = {}, {}
    for item in _SPEC:
        if item[0] == "conv":
            _, name, _inp, cin, cout, k, _s, _p, _act = item
            W[name] = (rng.standard_normal((cout, cin, k, k)) * 0.15).astype(np.float64)
            B[name] = (rng.standard_normal(cout) * 0.05).astype(np.float64)
    return W, B


# --- float reference (also the calibration source and an accuracy oracle) --- #
def _conv_f(x, w, b, stride, pad):
    N, C, H, Wd = x.shape
    Co, _, KH, KW = w.shape
    Ho, Wo = conv_output_dims(H, Wd, KH, KW, stride, pad, 1)
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((N, C, KH, KW, Ho, Wo))
    for i in range(KH):
        for j in range(KW):
            cols[:, :, i, j] = xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
    y = np.einsum("ncijhw,ocij->nohw", cols, w) + b[None, :, None, None]
    return y


def _leaky(x, a=0.1):
    return np.where(x >= 0, x, a * x)


def float_forward(x, W, B):
    """Returns (env post-activation floats, pre_act conv outputs before activation)."""
    env = {"input": x}
    pre = {}
    for item in _SPEC:
        kind = item[0]
        if kind == "conv":
            _, name, inp, _ci, _co, _k, s, p, act = item
            y = _conv_f(env[inp], W[name], B[name], s, p)
            pre[name] = y
            env[name] = _leaky(y) if act == "leaky" else y
        elif kind == "pool":
            _, name, inp, k, s, p = item
            x4 = env[inp]
            N, C, H, Wd = x4.shape
            Ho, Wo = conv_output_dims(H, Wd, k, k, s, p, 1)
            out = np.full((N, C, Ho, Wo), -np.inf)
            for i in range(k):
                for j in range(k):
                    out = np.maximum(out, x4[:, :, i:i + s * Ho:s, j:j + s * Wo:s])
            env[name] = out
        elif kind == "up":
            _, name, inp = item
            env[name] = np.repeat(np.repeat(env[inp], 2, 2), 2, 3)
        elif kind == "concat":
            _, name, inps = item
            env[name] = np.concatenate([env[i] for i in inps], axis=1)
        elif kind == "add":
            _, name, inps = item
            env[name] = env[inps[0]] + env[inps[1]]
    return env, pre


def calibrate(W, B, n_batches=8, seed=12345):
    """Run the float net on random inputs; choose QParams for every tensor that
    needs one (input, conv pre/post activation, concat out, add out)."""
    rng = np.random.default_rng(seed)
    cal = MinMaxCalibrator()
    cal_pre = MinMaxCalibrator()
    for _ in range(n_batches):
        x = rng.standard_normal(INPUT_SHAPE)
        env, pre = float_forward(x, W, B)
        cal.observe("input", x)
        for name, v in env.items():
            cal.observe(name, v)
        for name, v in pre.items():
            cal_pre.observe(name, v)
    return cal, cal_pre


def build_quant_graph(W=None, B=None, seed=20260529):
    """Build the quantized Graph IR (the thing the golden model + compiler run)."""
    if W is None:
        W, B = _rand_weights(seed)
    cal, cal_pre = calibrate(W, B)

    input_qp = cal.qparams("input")
    qp = {"input": input_qp}            # layer-output QParams by tensor name
    layers = []
    for item in _SPEC:
        kind = item[0]
        if kind == "conv":
            _, name, inp, _ci, _co, k, s, p, act = item
            in_qp = qp[inp]
            conv_qp = cal_pre.qparams(name)                 # pre-activation range
            w_int8, s_w = quantize_weights_per_channel(W[name], axis=0)
            b_eff = fold_conv_bias(B[name], in_qp.scale, s_w, in_qp.zero_point, w_int8)
            mant, shift = conv_effective_multiplier(in_qp.scale, s_w, conv_qp.scale)
            if act == "leaky":
                act_qp = cal.qparams(name)
                out_qp = act_qp
            else:
                act_qp, out_qp = None, conv_qp
            layers.append(ConvLayer(name, inp, w_int8, b_eff, mant, shift, conv_qp,
                                    stride=s, pad=p, dilation=1, act=act,
                                    act_kwargs={"a": 0.1} if act == "leaky" else {},
                                    act_qp=act_qp))
            qp[name] = out_qp
        elif kind == "pool":
            _, name, inp, k, s, p = item
            layers.append(MaxPoolLayer(name, inp, k=k, stride=s, pad=p))
            qp[name] = qp[inp]                               # pass-through
        elif kind == "up":
            _, name, inp = item
            layers.append(UpsampleLayer(name, inp))
            qp[name] = qp[inp]
        elif kind == "concat":
            _, name, inps = item
            out_qp = cal.qparams(name)
            layers.append(ConcatLayer(name, inps, out_qp))
            qp[name] = out_qp
        elif kind == "add":
            _, name, inps = item
            out_qp = cal.qparams(name)
            layers.append(AddLayer(name, inps, out_qp))
            qp[name] = out_qp

    return Graph(
        name="nano_yolo", input_name="input", input_qp=input_qp,
        layers=layers, output_names=OUTPUTS, input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES,
        strides=[4, 2],                                     # head_s: 32/8, head_l: 32/16
        anchors=[[(8, 10), (12, 16), (20, 24)], [(4, 5), (6, 8), (10, 12)]],
    )


def sample_input(seed=999):
    """A deterministic quantized input image for the golden run."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(INPUT_SHAPE)
