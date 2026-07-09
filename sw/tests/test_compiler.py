import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import compiler, refnet
from argus.graph import ConvLayer


def test_weight_pack_unpack_roundtrip():
    rng = np.random.default_rng(7)
    for (cout, cin, k) in [(8, 3, 3), (16, 8, 1), (20, 17, 3), (32, 32, 3)]:
        w = rng.integers(-127, 128, (cout, cin, k, k), np.int8)
        blob = compiler.pack_conv_weights(w)
        back = compiler.unpack_conv_weights(blob, cout, cin, k, k)
        assert np.array_equal(w, back), (cout, cin, k)


def test_packed_weight_size_is_tile_padded():
    w = np.zeros((20, 17, 3, 3), np.int8)            # pads to 32x32 oc/ic tiles
    blob = compiler.pack_conv_weights(w)
    assert len(blob) == 2 * 2 * 3 * 3 * 16 * 16      # n_oct*n_ict*K*K*16*16


def test_infer_shapes_matches_golden_run():
    g = refnet.build_quant_graph()
    shapes = compiler.infer_shapes(g)
    env = g.run(g.input_qp.quantize(refnet.sample_input()))
    for name, (arr, _qp) in env.items():
        assert shapes[name] == arr.shape, name


def test_compile_artifacts_and_stats():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    assert len(cm.descriptors) == len(g.layers)
    assert cm.stats["weight_bytes"] > 0 and cm.stats["macs"] > 0
    # every CONV descriptor's tile fits the ABUF budget
    for L, d in zip(g.layers, cm.descriptors):
        if isinstance(L, ConvLayer):
            assert compiler.ARRAY_N * d.tile_h * d.tile_w * 4 <= compiler.ABUF_BYTES
    # requant blob is 12 bytes per output channel, summed over conv layers
    conv_cout = sum(L.w_int8.shape[0] for L in g.layers if isinstance(L, ConvLayer))
    assert len(cm.requant_blob) == 12 * conv_cout


def test_requant_blob_decodes():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    recs = np.frombuffer(cm.requant_blob, dtype="<i4").reshape(-1, 3)  # bias,mant,n
    assert recs.shape[0] == sum(L.w_int8.shape[0] for L in g.layers
                                if isinstance(L, ConvLayer))
    assert np.all(recs[:, 1] > 0)                    # mantissa always positive
