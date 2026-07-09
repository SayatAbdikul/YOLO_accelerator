"""ONNX importer correctness, validated against onnxruntime itself.

Builds a *real* ONNX graph (onnx.helper) that exercises every supported op —
Conv 1x1/3x3 (stride/pad), BatchNormalization fold, LeakyReLU fusion, branching,
MaxPool, eltwise Add, nearest Resize-upsample 2x, channel Concat, linear heads —
runs it in onnxruntime (the float reference) and through the importer's INT8 Graph,
and asserts the INT8 path reproduces ORT within quantization rounding.

This pins the importer's interpretation of ONNX attributes (pads/strides/scales,
BN epsilon, Clip/LeakyRelu bounds) to the reference runtime's semantics. Skips
cleanly if onnx/onnxruntime are not installed, so the zero-dep suite still runs.
"""
import importlib.util
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_HAVE_ONNX = (importlib.util.find_spec("onnx") is not None
              and importlib.util.find_spec("onnxruntime") is not None)


def _skip(msg):
    print(f"  SKIP test_import_onnx: {msg}")


def _build_test_onnx(path, seed=7):
    """A small but representative detector-shaped ONNX. Returns (input_shape, out_names)."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    rng = np.random.default_rng(seed)
    inits, nodes = [], []

    def init(name, arr):
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name))

    def W(name, shape, scale=0.2):
        a = (rng.standard_normal(shape) * scale).astype(np.float32)
        init(name, a)
        return name

    def conv(out, x, w_name, wshape, b_name, pad, stride=1):
        init(b_name, (rng.standard_normal(wshape[0]) * 0.05).astype(np.float32))
        W(w_name, wshape)
        nodes.append(helper.make_node(
            "Conv", [x, w_name, b_name], [out], kernel_shape=list(wshape[2:]),
            pads=[pad, pad, pad, pad], strides=[stride, stride], group=1, dilations=[1, 1],
            name=out))

    def bn(out, x, co, prefix):
        init(prefix + "_g", np.abs(rng.standard_normal(co)).astype(np.float32) + 0.5)
        init(prefix + "_b", (rng.standard_normal(co) * 0.1).astype(np.float32))
        init(prefix + "_m", (rng.standard_normal(co) * 0.1).astype(np.float32))
        init(prefix + "_v", (np.abs(rng.standard_normal(co)) + 0.3).astype(np.float32))
        nodes.append(helper.make_node(
            "BatchNormalization", [x, prefix + "_g", prefix + "_b", prefix + "_m", prefix + "_v"],
            [out], epsilon=1e-5, name=out))

    def leaky(out, x, alpha=0.1):
        nodes.append(helper.make_node("LeakyRelu", [x], [out], alpha=alpha, name=out))

    # --- topology (input 1x3x16x16) ---
    conv("c1", "input", "w1", (8, 3, 3, 3), "b1", pad=1)
    bn("c1bn", "c1", 8, "bn1")
    leaky("a1", "c1bn")                                   # 8x16x16
    nodes.append(helper.make_node("MaxPool", ["a1"], ["p1"],
                                  kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], name="p1"))
    conv("c2", "p1", "w2", (16, 8, 3, 3), "b2", pad=1)
    leaky("a2", "c2")                                     # 16x8x8 (feeds two convs => branch)
    conv("c3a", "a2", "w3a", (16, 16, 1, 1), "b3a", pad=0)
    leaky("a3a", "c3a")
    conv("c3b", "a2", "w3b", (16, 16, 3, 3), "b3b", pad=1)
    leaky("a3b", "c3b")
    nodes.append(helper.make_node("Add", ["a3a", "a3b"], ["add1"], name="add1"))   # 16x8x8
    conv("c4", "add1", "w4", (8, 16, 1, 1), "b4", pad=0)
    leaky("a4", "c4")                                     # 8x8x8
    init("scales", np.array([1, 1, 2, 2], dtype=np.float32))
    nodes.append(helper.make_node("Resize", ["a4", "", "scales"], ["up1"],
                                  mode="nearest", name="up1"))          # 8x16x16
    nodes.append(helper.make_node("Concat", ["up1", "a1"], ["cc1"], axis=1, name="cc1"))  # 16x16x16
    conv("head_l", "cc1", "w5", (12, 16, 1, 1), "b5", pad=0)            # linear head 12x16x16
    conv("head_s", "add1", "w6", (12, 16, 1, 1), "b6", pad=0)          # linear head 12x8x8

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])
    o1 = helper.make_tensor_value_info("head_l", TensorProto.FLOAT, [1, 12, 16, 16])
    o2 = helper.make_tensor_value_info("head_s", TensorProto.FLOAT, [1, 12, 8, 8])
    graph = helper.make_graph(nodes, "test_yolo", [inp], [o1, o2], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return (1, 3, 16, 16), ["head_l", "head_s"]


def _load_and_import(path, input_shape):
    from quant import import_onnx as imp
    rng = np.random.default_rng(123)
    calib = [rng.random(input_shape, dtype=np.float32) for _ in range(24)]   # [0,1) images
    graph, im, cal = imp.import_onnx(path, calib, input_shape=input_shape, name="test_yolo",
                                     num_classes=2, strides=[8, 16])
    return graph, im, cal


def test_importer_topology():
    """Parsed IR has the right op mix and fused BN/activations correctly."""
    if not _HAVE_ONNX:
        return _skip("onnx/onnxruntime not installed")
    import onnx
    from quant import import_onnx as imp
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.onnx")
        shape, outs = _build_test_onnx(path)
        model = onnx.load(path)
        im = imp.parse_onnx(model, input_shape=shape)
    ops = [type(o).__name__ for o in im.ir]
    assert ops.count("IRConv") == 7, ops          # 7 convs (BN+leaky fused, not separate layers)
    assert ops.count("IRPool") == 1, ops
    assert ops.count("IRAdd") == 1, ops
    assert ops.count("IRUp") == 1, ops
    assert ops.count("IRConcat") == 1, ops
    # The two heads are linear; the four backbone convs are leaky-fused.
    acts = {o.out: o.act for o in im.ir if type(o).__name__ == "IRConv"}
    assert acts["head_l"] is None and acts["head_s"] is None, acts
    assert sum(1 for v in acts.values() if v == "leaky") == 5, acts
    assert im.output_names == ["head_l", "head_s"], im.output_names


def test_importer_matches_onnxruntime():
    """INT8 Graph reproduces the ORT float output within quantization rounding."""
    if not _HAVE_ONNX:
        return _skip("onnx/onnxruntime not installed")
    import onnx
    from quant import fidelity
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.onnx")
        shape, outs = _build_test_onnx(path)
        graph, im, cal = _load_and_import(path, shape)
        model = onnx.load(path)
        rng = np.random.default_rng(999)
        x = rng.random(shape, dtype=np.float32)
        rows, summary = fidelity.compare(model, im, graph, x)

    print("\n" + fidelity.format_report(rows, summary))
    # Structural: every layer had a matching float ref of the same shape.
    bad = [r for r in rows if r["cosine"] is None]
    assert not bad, f"layers without matching float ref / shape: {bad}"
    # Every conv/route layer tracks the float closely (random net, per-tensor INT8).
    for r in rows:
        assert r["cosine"] > 0.9, f"low cosine at {r['name']}: {r}"
    # End-to-end gate.
    assert summary["worst_output_cosine"] > 0.95, summary
    assert summary["worst_output_sqnr_db"] > 12.0, summary


def test_bn_fold_math():
    """fold_bn matches the textbook affine fold on a hand example."""
    if not _HAVE_ONNX:
        return _skip("onnx/onnxruntime not installed")
    from quant.import_onnx import fold_bn
    co, ci = 4, 3
    rng = np.random.default_rng(1)
    w = rng.standard_normal((co, ci, 3, 3))
    b = rng.standard_normal(co)
    g = np.abs(rng.standard_normal(co)) + 0.5
    beta = rng.standard_normal(co)
    mean = rng.standard_normal(co)
    var = np.abs(rng.standard_normal(co)) + 0.3
    eps = 1e-5
    wf, bf = fold_bn(w, b, g, beta, mean, var, eps)
    s = g / np.sqrt(var + eps)
    # `raw` stands in for (w ⊛ x), the conv sum *before* its own bias. The ONNX path
    # adds bias b then applies BN; the folded path scales raw by s and adds bf.
    for oc in range(co):
        raw = 1.234
        y_onnx = g[oc] * ((raw + b[oc]) - mean[oc]) / np.sqrt(var[oc] + eps) + beta[oc]
        y_fold = s[oc] * raw + bf[oc]
        assert abs(y_fold - y_onnx) < 1e-9, (oc, y_fold, y_onnx)
    # Weight scaling is per output channel.
    assert np.allclose(wf, w * s[:, None, None, None])
