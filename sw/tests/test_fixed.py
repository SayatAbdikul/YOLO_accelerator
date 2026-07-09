import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import fixed


def test_selftest_passes():
    fixed._selftest()                       # raises on any bit-exactness failure


def test_rdbpot_known_vectors():
    assert fixed.rdbpot_scalar(7, 1) == 4   # 3.5 -> 4 (round half up, positive)
    assert fixed.rdbpot_scalar(-7, 1) == -4
    assert fixed.rdbpot_scalar(5, 2) == 1   # 1.25 -> 1
    assert fixed.rdbpot_scalar(6, 2) == 2   # 1.50 -> 2
    assert fixed.rdbpot_scalar(123, 0) == 123


def test_mbqm_identity_when_M_is_one():
    m, s = fixed.quantize_multiplier(1.0)
    for v in [0, 1, -1, 12345, -9999, fixed.INT32_MAX // 4]:
        assert fixed.mbqm_scalar(v, m, s) == v


def test_quantize_multiplier_range():
    for M in [1e-6, 1e-3, 0.1, 0.4999, 0.5, 0.9999, 2.0, 100.0]:
        m, s = fixed.quantize_multiplier(M)
        assert 0 < m <= fixed.INT32_MAX
        assert abs(m * 2.0 ** (s - 31) - M) <= M * 1e-8 + 1e-12


def test_vectorized_matches_scalar_random():
    rng = np.random.default_rng(1)
    a = rng.integers(fixed.INT32_MIN, fixed.INT32_MAX, 5000, dtype=np.int64)
    b = rng.integers(fixed.INT32_MIN, fixed.INT32_MAX, 5000, dtype=np.int64)
    got = fixed.saturating_rounding_doubling_high_mul(a, b)
    exp = np.array([fixed.srdhm_scalar(int(x), int(y)) for x, y in zip(a, b)])
    assert np.array_equal(got, exp)
