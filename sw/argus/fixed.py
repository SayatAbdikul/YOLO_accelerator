"""Fixed-point primitives — bit-exact reimplementation of gemmlowp / TFLite.

This module is the single most important piece of the numeric spec. The RTL
requantize unit (Phase 2) must reproduce these functions *exactly*; the compiler
(`compiler.py`) uses `quantize_multiplier` offline to turn a real-valued effective
multiplier M into the (mantissa, shift) pair the hardware consumes.

Reference: gemmlowp `fixedpoint.h` and TFLite
`tensorflow/lite/kernels/internal/common.h`.

Conventions
-----------
* All public vectorized functions take/return numpy integer arrays held in
  ``int64`` dtype but with values guaranteed to lie in the int32 range
  [-2**31, 2**31-1]. Working in int64 lets us model the intermediate products
  exactly without Python-object overhead.
* ``shift`` follows the TFLite sign convention: ``shift > 0`` => left shift,
  ``shift <= 0`` => right shift by ``-shift``. The hardware/datasheet field
  ``n`` (doc 02 §2.1, "n = right-shift") is simply ``n = -shift`` for the common
  0 < M < 1 case. Use `shift_to_n` / `n_to_shift` to convert.
"""
from __future__ import annotations

import math
import numpy as np

INT8_MIN, INT8_MAX = -128, 127
INT16_MIN, INT16_MAX = -(2**15), 2**15 - 1
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


# --------------------------------------------------------------------------- #
# Scalar references (literal translations of the gemmlowp C++).               #
# These ARE the oracle: the vectorized versions below are tested against them.#
# --------------------------------------------------------------------------- #
def srdhm_scalar(a: int, b: int) -> int:
    """SaturatingRoundingDoublingHighMul (gemmlowp), scalar pure-Python."""
    a = int(a)
    b = int(b)
    overflow = (a == INT32_MIN and b == INT32_MIN)
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    t = ab + nudge
    # C++ integer division truncates toward zero.
    q = (t // (1 << 31)) if t >= 0 else -((-t) // (1 << 31))
    return INT32_MAX if overflow else q


def rdbpot_scalar(x: int, exponent: int) -> int:
    """RoundingDivideByPOT (gemmlowp), scalar pure-Python. 0 <= exponent <= 31."""
    x = int(x)
    if exponent == 0:
        return x
    mask = (1 << exponent) - 1
    remainder = x & mask          # two's-complement low bits (matches int32)
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    shifted = x >> exponent       # arithmetic shift (floor toward -inf)
    return shifted + (1 if remainder > threshold else 0)


def mbqm_scalar(x: int, mantissa: int, shift: int) -> int:
    """MultiplyByQuantizedMultiplier (TFLite), scalar pure-Python."""
    left = shift if shift > 0 else 0
    right = 0 if shift > 0 else -shift
    return rdbpot_scalar(srdhm_scalar(int(x) << left, mantissa), right)


# --------------------------------------------------------------------------- #
# Multiplier decomposition (offline, in the compiler).                        #
# --------------------------------------------------------------------------- #
def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """TFLite QuantizeMultiplier: real M (>0) -> (mantissa:int32, shift).

    M is represented as ``mantissa * 2**-31 * 2**shift`` with the mantissa in
    [2**30, 2**31). Clamps follow TFLite exactly (underflow -> 0, overflow ->
    saturate). Returns the TFLite sign convention for ``shift``.
    """
    if real_multiplier == 0.0:
        return 0, 0
    if real_multiplier < 0:
        raise ValueError("requant multiplier must be > 0 (got %r)" % real_multiplier)
    mant, shift = math.frexp(real_multiplier)        # M = mant * 2**shift, mant in [0.5,1)
    q = int(round(mant * (1 << 31)))
    if q == (1 << 31):                               # mant rounded up to 1.0
        q //= 2
        shift += 1
    if shift < -31:                                  # underflow to zero
        return 0, 0
    if shift > 30:                                   # saturate
        return INT32_MAX, 30
    assert 0 < q <= INT32_MAX, q
    return q, shift


def shift_to_n(shift: int) -> int:
    """Datasheet right-shift count ``n`` from TFLite ``shift`` (n = -shift)."""
    return -shift


def n_to_shift(n: int) -> int:
    return -n


# --------------------------------------------------------------------------- #
# Vectorized (numpy) versions — used by the golden model operators.           #
# --------------------------------------------------------------------------- #
def _i64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.int64)


def saturating_rounding_doubling_high_mul(a, b) -> np.ndarray:
    """Vectorized SRDHM. a, b: int32-range arrays. Returns int64 (int32-valued)."""
    a = _i64(a)
    b = _i64(b)
    ab = a * b                                       # fits int64: |a|,|b| < 2**31
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    t = ab + nudge
    D = np.int64(1) << 31
    q = np.where(t >= 0, t // D, -((-t) // D))       # truncate toward zero
    overflow = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(overflow, np.int64(INT32_MAX), q)


def rounding_divide_by_pot(x, exponent) -> np.ndarray:
    """Vectorized RoundingDivideByPOT. ``exponent`` broadcasts; values in [0,31]."""
    x = _i64(x)
    e = _i64(exponent)
    mask = (np.int64(1) << e) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    shifted = x >> e                                 # arithmetic shift (signed int64)
    return shifted + (remainder > threshold).astype(np.int64)


def multiply_by_quantized_multiplier(x, mantissa, shift) -> np.ndarray:
    """Vectorized MultiplyByQuantizedMultiplier. ``mantissa``/``shift`` broadcast
    over ``x`` (e.g. per-output-channel requant params)."""
    x = _i64(x)
    mantissa = _i64(mantissa)
    shift = _i64(shift)
    left = np.where(shift > 0, shift, 0)
    right = np.where(shift > 0, 0, -shift)
    xl = x << left
    prod = saturating_rounding_doubling_high_mul(xl, mantissa)
    return rounding_divide_by_pot(prod, right)


def saturate(x, lo: int = INT8_MIN, hi: int = INT8_MAX) -> np.ndarray:
    """Clamp to [lo, hi] and return int8 (default) — the requant output stage."""
    x = _i64(x)
    x = np.clip(x, lo, hi)
    return x.astype(np.int8) if (lo, hi) == (INT8_MIN, INT8_MAX) else x


# --------------------------------------------------------------------------- #
# Self-test: prove the vectorized path is bit-exact vs the scalar oracle.     #
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    rng = np.random.default_rng(20260529)
    # Edge values that exercise saturation, sign, and the nudge boundaries.
    edges = [0, 1, -1, INT32_MAX, INT32_MIN, INT32_MIN + 1, INT32_MAX - 1,
             1 << 30, -(1 << 30), (1 << 30) - 1, 1234567, -7654321]
    rand = rng.integers(INT32_MIN, INT32_MAX, size=4000, dtype=np.int64)
    vals = np.concatenate([np.array(edges, dtype=np.int64), rand])

    # SRDHM: every (edge x edge) pair + random pairs.
    A = np.repeat(vals, len(edges))
    B = np.tile(np.array(edges, dtype=np.int64), len(vals))
    got = saturating_rounding_doubling_high_mul(A, B)
    exp = np.array([srdhm_scalar(int(a), int(b)) for a, b in zip(A, B)], dtype=np.int64)
    assert np.array_equal(got, exp), "SRDHM mismatch"

    # RDBPOT: all exponents 0..31 over the value set.
    for e in range(32):
        got = rounding_divide_by_pot(vals, e)
        exp = np.array([rdbpot_scalar(int(v), e) for v in vals], dtype=np.int64)
        assert np.array_equal(got, exp), f"RDBPOT mismatch at exponent {e}"

    # quantize_multiplier round-trips M to within 1 part in 2**31.
    for M in [0.999999, 0.5, 0.4999, 0.1, 0.01, 1e-3, 1e-6, 0.7320508, 2.5, 17.0]:
        m, s = quantize_multiplier(M)
        recon = m * (2.0 ** (s - 31))
        assert abs(recon - M) <= M * 2e-9 + 1e-12, (M, m, s, recon)

    # End-to-end MultiplyByQuantizedMultiplier vs. exact real multiply: <= 1 LSB.
    accs = rng.integers(-(1 << 27), 1 << 27, size=20000, dtype=np.int64)
    for M in [0.0009765625, 0.013, 0.25, 0.3333333, 0.75, 0.99]:
        m, s = quantize_multiplier(M)
        got = multiply_by_quantized_multiplier(accs, m, s)
        ref = np.round(accs.astype(np.float64) * M).astype(np.int64)
        assert np.max(np.abs(got - ref)) <= 1, (M, np.max(np.abs(got - ref)))
        # scalar/vector agreement
        sca = np.array([mbqm_scalar(int(a), m, s) for a in accs[:500]], dtype=np.int64)
        assert np.array_equal(got[:500], sca), M

    print("fixed.py self-test OK (SRDHM, RDBPOT, quantize_multiplier, MBQM bit-exact)")


if __name__ == "__main__":
    _selftest()
