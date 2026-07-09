import os
import sys
import tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import refnet, compiler, decode


def test_golden_run_is_deterministic():
    g = refnet.build_quant_graph()
    x = g.input_qp.quantize(refnet.sample_input())
    a = g.run(x)
    b = g.run(x)
    for name in a:
        assert np.array_equal(a[name][0], b[name][0]), name


def test_golden_vector_dump_and_reload():
    g = refnet.build_quant_graph()
    x = g.input_qp.quantize(refnet.sample_input())
    with tempfile.TemporaryDirectory() as d:
        env = g.run(x, dump_dir=d)
        gdir = os.path.join(d, g.name)
        assert os.path.exists(os.path.join(gdir, "manifest.json"))
        for L in g.layers:
            npz = np.load(os.path.join(gdir, f"{L.name}.npz"))
            assert np.array_equal(npz["out"], env[L.name][0])


def test_quantized_heads_track_float_oracle():
    """Quantization must preserve the head signal (proxy for mAP retention)."""
    W, B = refnet._rand_weights()
    g = refnet.build_quant_graph(W, B)
    x_float = refnet.sample_input()
    fenv, _pre = refnet.float_forward(x_float, W, B)
    env = g.run(g.input_qp.quantize(x_float))
    for name in g.output_names:
        deq = env[name][1].dequantize(env[name][0]).ravel()
        ref = fenv[name].ravel()
        corr = np.corrcoef(deq, ref)[0, 1]
        assert corr > 0.8, (name, corr)


def test_compile_roundtrip_and_write(tmp_path_factory=None):
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    with tempfile.TemporaryDirectory() as d:
        info = cm.write(d)
        for f in ["weights.bin", "requant.bin", "luts.bin",
                  "descriptors.bin", "descriptors.json", "memmap.json"]:
            assert os.path.exists(os.path.join(d, f)), f
        assert os.path.getsize(os.path.join(d, "weights.bin")) == info["weight_bytes"]


def test_nms_suppresses_overlap():
    # two near-identical same-class boxes -> 1 kept; a different class -> kept
    boxes = [[0, 0, 10, 10, 0.9, 0], [1, 1, 11, 11, 0.8, 0], [0, 0, 10, 10, 0.7, 1]]
    kept = decode.nms(boxes, iou_thresh=0.45)
    assert len(kept) == 2
    assert kept[0][4] == 0.9


def test_decode_head_shapes():
    head = np.zeros((1, 3 * (5 + 2), 4, 4))
    boxes = decode.decode_head(head, [(8, 10), (12, 16), (20, 24)], stride=8,
                               num_classes=2, conf_thresh=0.01)
    # sigmoid(0)=0.5 -> score 0.25 > 0.01, every cell*anchor fires
    assert len(boxes) == 3 * 4 * 4
