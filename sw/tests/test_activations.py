import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import activations, ops
from argus.quant import QParams


def test_all_luts_bit_exact():
    qin = QParams(0.05, -7)
    qout = QParams(0.03, 2)
    codes = np.arange(-128, 128, dtype=np.int8)
    x = qin.scale * (codes.astype(np.float64) - qin.zero_point)
    for kind in activations.FUNCS:
        lut = activations.build_lut(kind, qin, qout)
        got = ops.apply_lut(codes, lut)
        y = activations.FUNCS[kind](x)
        exp = np.clip(np.round(y / qout.scale) + qout.zero_point, -128, 127).astype(np.int8)
        assert np.array_equal(got, exp), kind


def test_leaky_negative_slope():
    qin = QParams(0.1, 0)
    qout = QParams(0.1, 0)
    lut = activations.build_lut("leaky", qin, qout, a=0.1)
    out = ops.apply_lut(np.array([-100, -10, 10, 100], np.int8), lut)
    # leaky(0.1) at scale-preserving qparams: positive passes, negative *0.1
    assert out[2] == 10 and out[3] == 100
    assert out[0] == -10 and out[1] == -1


def test_lut_index_bounds():
    assert activations.lut_index(np.int8(-128)) == 0
    assert activations.lut_index(np.int8(127)) == 255
