"""Phase-4 step 4.6: the compiler's per-layer PARAM BLOCKS (HW param store).

Pins the bytes the compiler emits to the frozen doc-09 §15 layout AND to the
golden rescale math the RTL (param_ram + conv_engine/sec_engine) consumes. This
is the SW twin of dv/unit/tb_argus_param.sv's hand-packed blocks: same byte
order, same MBQM params, so the compiler-emitted params.bin/param_luts.bin drop
straight into the autonomous core.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import compiler, refnet, fixed, descriptor as D, activations
from argus.graph import ConvLayer, ConcatLayer, AddLayer


def _words(blob, off_bytes, n):
    return np.frombuffer(blob, dtype="<i4", count=n, offset=off_bytes).astype(np.int64)


def test_descriptor_v1_has_lut_addr():
    assert D.FORMAT_VERSION == 1
    names = [f[0] for f in D.FIELDS]
    assert names[-1] == "lut_addr"
    # lut_addr packs at LSB offset 311 (the RTL reads desc_rec[311+:32])
    off = sum(w for n, w in D.FIELDS if names.index(n) < names.index("lut_addr"))
    assert off == 311, off
    d = D.Descriptor(op=D.OP.CONV, lut_addr=0xABCD1234, req_addr=0x55).pack()
    assert D.Descriptor.unpack(d).lut_addr == 0xABCD1234
    assert len(d) == D.RECORD_BYTES


def test_conv_param_block_matches_oracle():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    qp = _qpmap(g)
    for L in g.layers:
        if not isinstance(L, ConvLayer):
            continue
        meta = cm.memmap["params"][L.name]
        n_oct = meta["n_oct"]
        # header [z_out, za, n_oct, rsvd]
        hdr = _words(cm.param_blob, _pboff(cm, L.name), 4)
        assert hdr[0] == int(L.conv_qp.zero_point)          # z_out (requant target zp)
        za_in = int(qp[L.inp].zero_point)
        assert (hdr[1] & 0xFF) == (za_in & 0xFF)            # za (low byte = INT8 zp)
        assert hdr[2] == n_oct
        # per-oc records [bias, M0, n], padded to n_oct*16
        recs = _words(cm.param_blob, _pboff(cm, L.name) + 16, n_oct * 16 * 3).reshape(-1, 3)
        cout = L.w_int8.shape[0]
        exp_n = np.array([fixed.shift_to_n(int(s)) for s in L.req_shift], dtype=np.int64)
        assert np.array_equal(recs[:cout, 0], np.asarray(L.b_eff, np.int64))
        assert np.array_equal(recs[:cout, 1], np.asarray(L.req_mant, np.int64))
        assert np.array_equal(recs[:cout, 2], exp_n)
        assert np.all(recs[cout:] == 0)                     # padding lanes zeroed


def test_eltwise_param_block_matches_oracle():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    qp = _qpmap(g)
    for L in g.layers:
        if not isinstance(L, AddLayer):
            continue
        w = _words(cm.param_blob, _pboff(cm, L.name), 9)
        qa, qb, qo = qp[L.inps[0]], qp[L.inps[1]], L.out_qp
        tmax = 2.0 * max(float(qa.scale), float(qb.scale))
        am, ash = fixed.quantize_multiplier(float(qa.scale) / tmax)
        bm, bsh = fixed.quantize_multiplier(float(qb.scale) / tmax)
        om, osh = fixed.quantize_multiplier(tmax / (float(qo.scale) * (1 << 20)))
        exp = [qa.zero_point, qb.zero_point, qo.zero_point, am, bm, om, ash, bsh, osh]
        assert np.array_equal(w, np.array(exp, np.int64)), L.name


def test_concat_param_block_matches_oracle():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    qp = _qpmap(g)
    for L in g.layers:
        if not isinstance(L, ConcatLayer):
            continue
        w = _words(cm.param_blob, _pboff(cm, L.name), 7)
        exp = []
        for n in L.inps:
            m, sh = fixed.quantize_multiplier(float(qp[n].scale) / float(L.out_qp.scale))
            exp += [qp[n].zero_point, m, sh]
        exp.append(L.out_qp.zero_point)
        assert np.array_equal(w, np.array(exp, np.int64)), L.name


def test_param_lut_is_per_conv_and_identity_for_heads():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    convs = [L for L in g.layers if isinstance(L, ConvLayer)]
    assert len(cm.param_lut_blob) == 256 * len(convs)        # one 256-B table per conv
    ident = compiler.identity_lut()
    for L in convs:
        la = cm.memmap["param_luts"][L.name]["blob_off"]
        tbl = np.frombuffer(cm.param_lut_blob, dtype=np.int8, count=256, offset=la)
        if L.act is None:                                    # detection head -> identity
            assert np.array_equal(tbl, ident), L.name
        else:
            exp = activations.build_lut(L.act, L.conv_qp, L.act_qp, **L.act_kwargs)
            assert np.array_equal(tbl, exp.astype(np.int8)), L.name


def test_descriptor_points_at_param_and_lut():
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    for L, d in zip(g.layers, cm.descriptors):
        if isinstance(L, ConvLayer):
            assert d.req_addr == cm.memmap["params"][L.name]["addr"]
            assert d.lut_addr == cm.memmap["param_luts"][L.name]["addr"]
        elif isinstance(L, (ConcatLayer, AddLayer)):
            assert d.req_addr == cm.memmap["params"][L.name]["addr"]


def test_param_block_byte_length_matches_seq_word_count():
    """The DW(128b) word count seq computes (conv 1+12*n_oct, eltwise 3, concat 2)
    must equal the emitted block length / 16 bytes."""
    g = refnet.build_quant_graph()
    cm = compiler.compile_graph(g)
    for L in g.layers:
        if isinstance(L, ConvLayer):
            n_oct = cm.memmap["params"][L.name]["n_oct"]
            assert cm.memmap["params"][L.name]["bytes"] == 16 * (1 + 12 * n_oct)
        elif isinstance(L, AddLayer):
            assert cm.memmap["params"][L.name]["bytes"] == 16 * 3      # 9 i32 -> 3 DW
        elif isinstance(L, ConcatLayer):
            assert cm.memmap["params"][L.name]["bytes"] == 16 * 2      # 7 i32 -> 2 DW


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _pboff(cm, name):
    return cm.memmap["params"][name]["blob_off"]


def _qpmap(g):
    """Per-tensor output QParams (input + every layer), the same map the compiler
    builds — self-contained so tests have no cross-call ordering dependency."""
    qp = {g.input_name: g.input_qp}
    for L in g.layers:
        if isinstance(L, ConvLayer):
            qp[L.name] = L.act_qp if L.act is not None else L.conv_qp
        elif isinstance(L, (ConcatLayer, AddLayer)):
            qp[L.name] = L.out_qp
        else:
            qp[L.name] = qp[L.inputs[0]]
    return qp
