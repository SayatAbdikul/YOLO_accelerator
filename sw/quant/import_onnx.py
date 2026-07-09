"""Import an ONNX detection model into the Argus quantized Graph IR.

Maps a model expressed in the Tier-1 op set (doc 03 §2) — Conv 1x1/3x3, LeakyReLU/
ReLU/ReLU6, stride-2 MaxPool, nearest Upsample 2x, Concat/route, eltwise Add —
from ONNX onto `argus.graph.Graph`. Targets YOLOv3-tiny / YOLOv4-tiny, but is
model-agnostic within that op set.

onnxruntime is the float oracle (doc 03 §3): it supplies the per-tensor activation
distributions for PTQ calibration *and* is the reference the INT8 graph is scored
against. We never re-implement float conv — ORT defines the semantics.

Pipeline
    ONNX  ──parse──▶  IR ops  (+ BN-folded float weights)
          ──ORT────▶  per-tensor float ranges      (calibration)
          ──quant──▶  argus.graph.Graph            (per-ch wts, folded bias, requant, LUT)

Supported subset (anything else raises a clear NotImplementedError — the importer
is honest about coverage rather than silently dropping ops):
  Conv (group=1, symmetric pad, dilation=1), BatchNormalization (folded into the
  preceding Conv), LeakyRelu / Relu / Clip(0,6), MaxPool (k=2), Resize/Upsample
  (nearest, scale 2), Concat (axis=1), Add. Reshape/Transpose/Squeeze that only
  reshape the head outputs can be truncated away via `output_tensors`.
"""
from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field

import numpy as np

# Allow `python3 sw/quant/import_onnx.py` and `from quant import import_onnx`.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from argus.quant import (QParams, quantize_weights_per_channel, fold_conv_bias,
                         conv_effective_multiplier)
from argus.calibrate import MinMaxCalibrator, PercentileCalibrator
from argus.graph import (Graph, ConvLayer, MaxPoolLayer, UpsampleLayer,
                        ConcatLayer, AddLayer, SliceLayer)

# Activation ONNX op_type -> (argus act kind, kwargs-builder).
_ACT_OPS = {"LeakyRelu", "Relu", "Clip"}


# --------------------------------------------------------------------------- #
# Lightweight IR: one record per Argus layer, in topological order. Tensor      #
# names are sanitized so they are valid filenames for the golden dump.          #
# --------------------------------------------------------------------------- #
@dataclass
class IRConv:
    out: str                     # layer output tensor (post-activation if fused)
    inp: str
    pre: str                     # pre-activation tensor name (== out if act is None)
    w: np.ndarray                # (Co,Ci,kh,kw) float
    b: np.ndarray                # (Co,) float
    stride: int
    pad: object                  # scalar (symmetric) or (t,b,l,r) tuple
    dilation: int
    act: str | None
    act_kwargs: dict = field(default_factory=dict)
    op: str = "CONV"


@dataclass
class IRPool:
    out: str
    inp: str
    k: int
    stride: int
    pad: int
    op: str = "MAXPOOL"


@dataclass
class IRUp:
    out: str
    inp: str
    op: str = "UPSAMPLE"


@dataclass
class IRSlice:
    out: str
    inp: str
    start: int
    end: int                     # channel range [start:end] on axis 1
    op: str = "SLICE"


@dataclass
class IRConcat:
    out: str
    inps: list
    op: str = "CONCAT"


@dataclass
class IRAdd:
    out: str
    inps: list
    op: str = "ELTADD"


@dataclass
class ImportedModel:
    ir: list                     # list of IR* in topological order
    input_name: str              # sanitized graph-input tensor name
    input_raw: str               # original (un-sanitized) input name for ORT feeds
    input_shape: tuple
    output_names: list           # sanitized
    output_raw: list             # original
    name_map: dict               # original tensor name -> sanitized
    pre_for_conv: dict           # sanitized conv out -> original pre-act tensor (for ORT)


# --------------------------------------------------------------------------- #
# Parsing                                                                       #
# --------------------------------------------------------------------------- #
def _sanitize(name: str) -> str:
    """Make an ONNX tensor name a safe Python/filesystem identifier."""
    s = "".join(c if c.isalnum() else "_" for c in name)
    return s if s and not s[0].isdigit() else "t_" + s


def _attr(node, key, default=None):
    import onnx
    for a in node.attribute:
        if a.name == key:
            if a.type == onnx.AttributeProto.INT:
                return a.i
            if a.type == onnx.AttributeProto.FLOAT:
                return a.f
            if a.type == onnx.AttributeProto.INTS:
                return list(a.ints)
            if a.type == onnx.AttributeProto.FLOATS:
                return list(a.floats)
            if a.type == onnx.AttributeProto.STRING:
                return a.s.decode()
    return default


def _initializers(graph):
    from onnx import numpy_helper
    return {init.name: numpy_helper.to_array(init).copy() for init in graph.initializer}


def fold_bn(w, b, gamma, beta, mean, var, eps):
    """Fold BatchNormalization into the preceding Conv weights/bias.

      y = gamma*(conv - mean)/sqrt(var+eps) + beta
        = (w * s) (x) + ((b - mean)*s + beta),  s = gamma/sqrt(var+eps)
    """
    s = gamma / np.sqrt(var + eps)
    w_f = w * s[:, None, None, None]
    b_f = (b - mean) * s + beta
    return w_f.astype(np.float64), b_f.astype(np.float64)


def _infer_spatial(model, in_raw, input_shape):
    """{tensor_name: (H, W)} after fixing the input and re-running shape inference."""
    import onnx
    mm = onnx.ModelProto(); mm.CopyFrom(model)
    for vi in mm.graph.input:
        if vi.name == in_raw:
            for d, val in zip(vi.type.tensor_type.shape.dim, input_shape):
                d.ClearField("dim_param"); d.dim_value = int(val)
    try:
        mm = onnx.shape_inference.infer_shapes(mm)
    except Exception:
        pass
    shapes = {}
    for coll in (mm.graph.input, mm.graph.value_info, mm.graph.output):
        for vi in coll:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if len(dims) == 4 and dims[2] > 0 and dims[3] > 0:
                shapes[vi.name] = (dims[2], dims[3])
    return shapes


def _same_pads(in_hw, k, stride, lower=False):
    """ONNX SAME padding -> (top, bottom, left, right). Dilation 1 (Tier-1)."""
    def per(i, ksz, s):
        out = -(-i // s)                          # ceil(i / s)
        total = max((out - 1) * s + ksz - i, 0)
        beg, end = total // 2, total - total // 2  # SAME_UPPER: extra at the end
        return (end, beg) if lower else (beg, end)
    pt, pb = per(in_hw[0], k[0], stride)
    pl, pr = per(in_hw[1], k[1], stride)
    return (pt, pb, pl, pr)


def _pads_for(node, k, stride, shapes):
    """Resolve a node's padding to a scalar (symmetric) or (t,b,l,r) tuple, honoring
    auto_pad=SAME_UPPER/SAME_LOWER (common in TF/Keras exports) and explicit pads."""
    ap = _attr(node, "auto_pad", "NOTSET")
    if ap in ("SAME_UPPER", "SAME_LOWER"):
        hw = shapes.get(node.input[0])
        if hw is None:
            raise NotImplementedError(f"auto_pad SAME needs input shape (node {node.name})")
        t, b, l, r = _same_pads(hw, k, stride, lower=(ap == "SAME_LOWER"))
    else:
        pp = _attr(node, "pads", [0, 0, 0, 0])
        if ap == "VALID" or not pp:
            t = b = l = r = 0
        else:                                      # ONNX pads = [t, l, b, r]
            t, l, b, r = int(pp[0]), int(pp[1]), int(pp[2]), int(pp[3])
    return t if t == b == l == r else (t, b, l, r)


def parse_onnx(model, output_tensors=None, input_shape=None) -> ImportedModel:
    """Walk the ONNX graph and build the topological IR. `output_tensors` (original
    names) truncates the graph there (e.g. at the raw head convs, dropping any
    baked-in Reshape/decode). `input_shape` overrides a dynamic input dim."""
    import onnx
    onnx.checker.check_model(model)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    g = model.graph
    inits = _initializers(g)

    # consumers[tensor] = list of nodes reading it (for fusion / branch detection).
    consumers: dict[str, list] = {}
    for n in g.node:
        for t in n.input:
            consumers.setdefault(t, []).append(n)
    producer = {o: n for n in g.node for o in n.output}

    out_raw_req = list(output_tensors) if output_tensors else [o.name for o in g.output]
    # When truncating, process only nodes that feed the requested outputs (drop any
    # baked-in decode/NMS subgraph past the heads — that is firmware, doc 03 §2).
    keep = None
    if output_tensors:
        keep, stack = set(), list(out_raw_req)
        while stack:
            t = stack.pop()
            n = producer.get(t)
            if n is None or id(n) in keep:
                continue
            keep.add(id(n))
            stack.extend(n.input)

    # Model input = the non-initializer graph input that feeds the kept backbone.
    # (Detectors like tiny-yolov3 carry a second `image_shape` input used only by the
    #  pruned decode/NMS tail; ignore inputs no kept node consumes.)
    fed = {t for n in g.node if (keep is None or id(n) in keep) for t in n.input}
    feeds = [i for i in g.input if i.name not in inits and i.name in fed]
    if len(feeds) != 1:
        cands = [i.name for i in g.input if i.name not in inits]
        raise NotImplementedError(f"could not select a single model input from {cands} "
                                  f"(backbone-fed: {[i.name for i in feeds]})")
    in_feed = feeds[0]
    in_raw = in_feed.name
    if input_shape is None:
        dims = in_feed.type.tensor_type.shape.dim
        input_shape = tuple((d.dim_value if d.dim_value > 0 else None) for d in dims)
        if any(v is None for v in input_shape):
            raise ValueError(f"dynamic input shape {input_shape}; pass input_shape=")
    input_shape = tuple(int(v) for v in input_shape)

    # Concrete spatial sizes per tensor — needed to resolve auto_pad=SAME. The graph
    # input is dynamic, so fix it to input_shape and re-run shape inference.
    shapes = _infer_spatial(model, in_raw, input_shape)

    name_map: dict[str, str] = {}

    def san(t):
        if t not in name_map:
            name_map[t] = _sanitize(t)
        return name_map[t]

    out_raw = out_raw_req
    stop = set(out_raw)

    ir: list = []
    absorbed: set[str] = set()        # node names consumed by a fusion
    pre_for_conv: dict[str, str] = {}

    def single_consumer(tensor):
        c = consumers.get(tensor, [])
        return c[0] if len(c) == 1 else None

    for node in g.node:
        if keep is not None and id(node) not in keep:
            continue                              # past/around the heads — pruned
        if node.name in absorbed:
            continue
        op = node.op_type
        if op == "Conv":
            g_in = node.input[0]
            w = inits[node.input[1]].astype(np.float64)
            if w.ndim != 4:
                raise NotImplementedError(f"conv weight ndim {w.ndim} (node {node.name})")
            if _attr(node, "group", 1) != 1:
                raise NotImplementedError("grouped/depthwise conv (group!=1) is out of scope (doc 03)")
            dil = _attr(node, "dilations", [1, 1])
            if list(dil) != [1, 1]:
                raise NotImplementedError(f"dilation {dil} != 1 (node {node.name})")
            co = w.shape[0]
            b = inits[node.input[2]].astype(np.float64) if len(node.input) > 2 else np.zeros(co)
            stride = _attr(node, "strides", [1, 1])[0]
            pad = _pads_for(node, (w.shape[2], w.shape[3]), stride, shapes)
            cur = node.output[0]                  # current "live" tensor after conv

            # Optionally fold a following BatchNormalization.
            nb = single_consumer(cur)
            if nb is not None and nb.op_type == "BatchNormalization" and cur not in stop:
                gamma = inits[nb.input[1]]; beta = inits[nb.input[2]]
                mean = inits[nb.input[3]]; var = inits[nb.input[4]]
                eps = float(_attr(nb, "epsilon", 1e-5))
                w, b = fold_bn(w, b, gamma, beta, mean, var, eps)
                absorbed.add(nb.name)
                cur = nb.output[0]

            # Optionally fuse a following activation.
            act, act_kwargs = None, {}
            na = single_consumer(cur)
            if na is not None and na.op_type in _ACT_OPS and cur not in stop:
                if na.op_type == "LeakyRelu":
                    act, act_kwargs = "leaky", {"a": float(_attr(na, "alpha", 0.01))}
                elif na.op_type == "Relu":
                    act = "relu"
                elif na.op_type == "Clip":
                    lo, hi = _clip_bounds(na, inits)
                    if (lo, hi) != (0.0, 6.0):
                        raise NotImplementedError(f"Clip({lo},{hi}); only ReLU6 supported")
                    act = "relu6"
                absorbed.add(na.name)
                out_t = na.output[0]
            else:
                out_t = cur

            pre_for_conv[san(out_t)] = cur        # ORT name of the pre-activation tensor
            # pad is scalar (symmetric) or a (t,b,l,r) tuple — v4-tiny's stride-2 stem
            # convs are SAME → asymmetric (0,1,0,1); ConvLayer/ops handle both bit-exactly.
            ir.append(IRConv(san(out_t), san(g_in), san(cur), w, b, int(stride), pad,
                             1, act, act_kwargs))
        elif op == "MaxPool":
            k = _attr(node, "kernel_shape", [2, 2])[0]
            stride = _attr(node, "strides", [k, k])[0]
            pad = _pads_for(node, (k, k), stride, shapes)
            ir.append(IRPool(san(node.output[0]), san(node.input[0]), int(k), int(stride), pad))
        elif op in ("Resize", "Upsample"):
            _check_nearest_2x(node, inits)
            ir.append(IRUp(san(node.output[0]), san(node.input[0])))
        elif op == "Concat":
            axis = _attr(node, "axis", 1)
            if axis not in (1, -3):
                raise NotImplementedError(f"Concat axis {axis} != channels")
            ir.append(IRConcat(san(node.output[0]), [san(t) for t in node.input]))
        elif op == "Slice":
            s, e = _slice_channel_args(node, inits)
            ir.append(IRSlice(san(node.output[0]), san(node.input[0]), s, e))
        elif op == "Add":
            ir.append(IRAdd(san(node.output[0]), [san(t) for t in node.input]))
        elif op in _ACT_OPS or op == "BatchNormalization":
            if node.name not in absorbed:
                raise NotImplementedError(
                    f"standalone {op} (node {node.name}) — not fused to a Conv; "
                    "the importer fuses act/BN into the preceding conv only")
        elif op in ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Shape",
                    "Gather", "Concat", "Slice", "Cast", "Constant"):
            if node.output[0] in stop or any(o in stop for o in node.output):
                continue
            raise NotImplementedError(
                f"{op} (node {node.name}) past the head — pass output_tensors=[...] "
                "to truncate at the raw head convs (decode is firmware, doc 03 §2)")
        else:
            raise NotImplementedError(f"unsupported op {op} (node {node.name})")
        if any(o in stop for o in node.output):
            # Reached a requested output; keep going (other branches may remain).
            pass

    return ImportedModel(
        ir=ir, input_name=san(in_raw), input_raw=in_raw, input_shape=input_shape,
        output_names=[san(t) for t in out_raw], output_raw=out_raw,
        name_map=name_map, pre_for_conv=pre_for_conv)


def _slice_channel_args(node, inits):
    """Resolve a channel-axis Slice (axis=1, step=1) to (start, end) — the only Slice the
    importer supports: YOLOv4-tiny's CSP route-group. starts/ends/axes/steps are opset-10+
    inputs (initializers). Anything else (spatial slice, step!=1, missing axes) raises."""
    def arr(i):
        t = node.input[i] if len(node.input) > i else ""
        return np.asarray(inits[t]).ravel() if t in inits else None
    starts, ends, axes, steps = arr(1), arr(2), arr(3), arr(4)
    if starts is None or ends is None or starts.size != 1 or ends.size != 1:
        raise NotImplementedError(f"Slice {node.name}: only a single-axis channel slice is supported")
    if axes is None or int(axes[0]) not in (1, -3):
        raise NotImplementedError(f"Slice {node.name}: axis must be explicit channels (1), got {axes}")
    if steps is not None and int(steps[0]) != 1:
        raise NotImplementedError(f"Slice {node.name}: step {int(steps[0])} != 1")
    start, end = int(starts[0]), int(ends[0])
    if start < 0 or end < 0:
        raise NotImplementedError(f"Slice {node.name}: negative bounds {start}:{end}")
    return start, end


def _clip_bounds(node, inits):
    """Return (min,max) for a Clip node from attrs (opset<11) or inputs (>=11)."""
    lo = _attr(node, "min", None)
    hi = _attr(node, "max", None)
    if lo is None and len(node.input) > 1 and node.input[1] in inits:
        lo = float(inits[node.input[1]])
    if hi is None and len(node.input) > 2 and node.input[2] in inits:
        hi = float(inits[node.input[2]])
    return (0.0 if lo is None else float(lo), 6.0 if hi is None else float(hi))


def _check_nearest_2x(node, inits):
    mode = _attr(node, "mode", "nearest")
    if mode != "nearest":
        raise NotImplementedError(f"Resize mode {mode!r}; only nearest 2x supported")
    scales = None
    for t in node.input[1:]:
        if t in inits:
            arr = np.asarray(inits[t]).ravel().astype(np.float64)
            if arr.size == 4 and arr[0] == 1:        # scales [1,1,2,2]
                scales = arr
    sc = _attr(node, "scales", None)                  # opset<10 Upsample
    if sc is not None:
        scales = np.asarray(sc, dtype=np.float64)
    if scales is not None and not (abs(scales[-1] - 2.0) < 1e-6 and abs(scales[-2] - 2.0) < 1e-6):
        raise NotImplementedError(f"Resize scales {scales}; only 2x supported")


# --------------------------------------------------------------------------- #
# Calibration via onnxruntime (the float oracle)                                #
# --------------------------------------------------------------------------- #
def _ort_session_all_tensors(model, im: ImportedModel):
    """An ORT session exposing every tensor we need a range for as a graph output.

    Returns (session, output_names, extra_feeds). We set the graph outputs to exactly
    the backbone tensors we need ranges for; ORT then prunes any baked-in decode/NMS
    subgraph (and its extra inputs like `image_shape`) since nothing we request depends
    on it. `extra_feeds` covers any extra input ORT still insists on (fed harmlessly)."""
    import onnx
    import onnxruntime as ort
    wanted = {im.input_raw}
    for op in im.ir:
        if isinstance(op, IRConv):
            wanted.add(im.pre_for_conv[op.out])               # pre-activation
        wanted.add(_unsan(im, op.out))                        # layer output
    wanted_out = sorted(w for w in wanted if w != im.input_raw)

    m = onnx.ModelProto(); m.CopyFrom(model)
    del m.graph.output[:]                                     # drop baked-in decode/NMS outputs
    for name in wanted_out:
        m.graph.output.append(onnx.ValueInfoProto(name=name))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])

    need = {i.name for i in sess.get_inputs()}                # inputs ORT actually requires
    initset = {i.name for i in m.graph.initializer}
    extra_feeds = {}
    H, W = int(im.input_shape[2]), int(im.input_shape[3])
    for i in m.graph.input:
        if i.name in (im.input_raw,) or i.name in initset or i.name not in need:
            continue
        dims = [d.dim_value if d.dim_value > 0 else 1 for d in i.type.tensor_type.shape.dim]
        np_dt = onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type)
        extra_feeds[i.name] = (np.array([H, W], dtype=np_dt).reshape(dims)
                               if int(np.prod(dims)) == 2 else np.zeros(dims, dtype=np_dt))
    return sess, [o.name for o in m.graph.output], extra_feeds


def _unsan(im: ImportedModel, sanitized: str) -> str:
    for raw, s in im.name_map.items():
        if s == sanitized:
            return raw
    return sanitized


def calibrate(model, im: ImportedModel, inputs, calibrator=None):
    """Run ORT on calibration `inputs` (list of float arrays shaped like the model
    input); return a calibrator holding per-tensor ranges keyed by *sanitized* name.
    Also returns the dict of last-run float tensors (for a quick fidelity check)."""
    cal = calibrator if calibrator is not None else MinMaxCalibrator()
    sess, out_names, extra = _ort_session_all_tensors(model, im)
    raw_to_san = dict(im.name_map)
    last = {}
    for x in inputs:
        x = np.asarray(x, dtype=np.float32)
        outs = sess.run(out_names, {im.input_raw: x, **extra})
        cal.observe(im.input_name, x)            # subgraph extraction drops the input as an output
        last = {}
        for name, val in zip(out_names, outs):
            san = raw_to_san.get(name, name)
            cal.observe(san, val)
            last[san] = val
    return cal, last


# --------------------------------------------------------------------------- #
# Build the quantized Graph IR (mirrors refnet.build_quant_graph)               #
# --------------------------------------------------------------------------- #
def build_graph(im: ImportedModel, cal, name="onnx_model",
                num_classes=80, strides=None, anchors=None) -> Graph:
    """Quantize the parsed IR using calibrated ranges into an argus Graph."""
    input_qp = cal.qparams(im.input_name)
    qp = {im.input_name: input_qp}
    layers = []
    for op in im.ir:
        if isinstance(op, IRConv):
            in_qp = qp[op.inp]
            conv_qp = cal.qparams(op.pre)                       # pre-activation range
            w_int8, s_w = quantize_weights_per_channel(op.w, axis=0)
            b_eff = fold_conv_bias(op.b, in_qp.scale, s_w, in_qp.zero_point, w_int8)
            mant, shift = conv_effective_multiplier(in_qp.scale, s_w, conv_qp.scale)
            if op.act is not None:
                act_qp = cal.qparams(op.out)
                out_qp = act_qp
            else:
                act_qp, out_qp = None, conv_qp
            layers.append(ConvLayer(op.out, op.inp, w_int8, b_eff, mant, shift, conv_qp,
                                    stride=op.stride, pad=op.pad, dilation=op.dilation,
                                    act=op.act, act_kwargs=op.act_kwargs, act_qp=act_qp))
            qp[op.out] = out_qp
        elif isinstance(op, IRPool):
            layers.append(MaxPoolLayer(op.out, op.inp, k=op.k, stride=op.stride, pad=op.pad))
            qp[op.out] = qp[op.inp]
        elif isinstance(op, IRUp):
            layers.append(UpsampleLayer(op.out, op.inp))
            qp[op.out] = qp[op.inp]
        elif isinstance(op, IRSlice):
            layers.append(SliceLayer(op.out, op.inp, op.start, op.end))
            qp[op.out] = qp[op.inp]                          # channel view: same QParams
        elif isinstance(op, IRConcat):
            out_qp = cal.qparams(op.out)
            layers.append(ConcatLayer(op.out, op.inps, out_qp))
            qp[op.out] = out_qp
        elif isinstance(op, IRAdd):
            out_qp = cal.qparams(op.out)
            layers.append(AddLayer(op.out, op.inps, out_qp))
            qp[op.out] = out_qp
    return Graph(name=name, input_name=im.input_name, input_qp=input_qp, layers=layers,
                 output_names=im.output_names, input_shape=im.input_shape,
                 num_classes=num_classes, strides=strides or [], anchors=anchors or [])


def import_onnx(path, calib_inputs, output_tensors=None, input_shape=None,
                name=None, calibrator=None, num_classes=80, strides=None, anchors=None):
    """Top-level: ONNX file -> (Graph, ImportedModel, calibrator). `calib_inputs` is
    a list of float input arrays for PTQ. `output_tensors` truncates the graph."""
    import onnx
    model = onnx.load(path)
    im = parse_onnx(model, output_tensors=output_tensors, input_shape=input_shape)
    cal, _ = calibrate(model, im, calib_inputs, calibrator=calibrator)
    nm = name or os.path.splitext(os.path.basename(path))[0]
    graph = build_graph(im, cal, name=nm, num_classes=num_classes,
                        strides=strides, anchors=anchors)
    return graph, im, cal
