"""Quantization types and the offline math the compiler runs.

Scheme (doc 02 §2.1, decision D4), matching TFLite/gemmlowp:
  * activations : INT8, asymmetric, per-tensor   (scale s_a, zero_point z_a)
  * weights     : INT8, symmetric, per-output-ch (scale s_w[oc], zero_point 0)
  * accumulate  : INT32
  * requantize  : per-channel M0.2^-n + bias + zero_point + saturate

The key trick (decision rationale: a weight-stationary INT8 array must NOT
subtract the activation zero-point per element): the input zero-point is folded
into an effective INT32 bias, so the hardware computes a *raw* INT8xINT8 MAC,
adds the per-channel folded bias, then requantizes. See `fold_conv_bias`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import fixed


@dataclass(frozen=True)
class QParams:
    """Affine quantization parameters. real = scale * (q - zero_point).

    Per-tensor: ``scale`` float, ``zero_point`` int, ``axis`` None.
    Per-channel: ``scale``/``zero_point`` arrays, ``axis`` the channel dim.
    """
    scale: float | np.ndarray
    zero_point: int | np.ndarray = 0
    axis: int | None = None          # None => per-tensor
    dtype: str = "int8"

    @property
    def qmin(self) -> int:
        return -128 if self.dtype == "int8" else 0

    @property
    def qmax(self) -> int:
        return 127 if self.dtype == "int8" else 255

    def _bshape(self, ndim: int) -> tuple[int, ...]:
        """Broadcast shape that places per-channel params on ``axis``."""
        if self.axis is None:
            return ()
        shp = [1] * ndim
        shp[self.axis] = -1
        return tuple(shp)

    def quantize(self, real: np.ndarray) -> np.ndarray:
        real = np.asarray(real, dtype=np.float64)
        s = np.asarray(self.scale, dtype=np.float64).reshape(self._bshape(real.ndim))
        z = np.asarray(self.zero_point).reshape(self._bshape(real.ndim))
        q = np.round(real / s) + z
        q = np.clip(q, self.qmin, self.qmax)
        return q.astype(np.int8 if self.dtype == "int8" else np.uint8)

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        s = np.asarray(self.scale, dtype=np.float64).reshape(self._bshape(q.ndim))
        z = np.asarray(self.zero_point, dtype=np.float64).reshape(self._bshape(q.ndim))
        return s * (q - z)


def quantize_weights_per_channel(w_real: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 weight quantization (range [-127,127]).

    Returns (w_int8, scale[oc]). A channel of all zeros gets scale=1 (avoids /0).
    """
    w_real = np.asarray(w_real, dtype=np.float64)
    red = tuple(i for i in range(w_real.ndim) if i != axis)
    amax = np.max(np.abs(w_real), axis=red)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    bshape = [1] * w_real.ndim
    bshape[axis] = -1
    q = np.round(w_real / scale.reshape(bshape))
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scale


def conv_effective_multiplier(s_in: float, s_w: np.ndarray, s_out: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel (mantissa, shift) for M[oc] = s_in*s_w[oc]/s_out."""
    s_w = np.asarray(s_w, dtype=np.float64)
    M = (s_in * s_w) / s_out
    mant = np.empty(M.shape, dtype=np.int64)
    shift = np.empty(M.shape, dtype=np.int64)
    flat_m, flat_s = mant.ravel(), shift.ravel()
    for i, m in enumerate(M.ravel()):
        flat_m[i], flat_s[i] = fixed.quantize_multiplier(float(m))
    return mant, shift


def fold_conv_bias(bias_real: np.ndarray, s_in: float, s_w: np.ndarray,
                   z_in: int, w_int: np.ndarray, w_axis: int = 0) -> np.ndarray:
    """Fold the input zero-point into an INT32 effective bias (per output ch).

      b_eff[oc] = round(bias_real[oc] / (s_in*s_w[oc])) - z_in * sum_ic,kh,kw w_int[oc]

    so that  q_out = requant_M( raw_int8_MAC + b_eff ) + z_out.
    """
    s_w = np.asarray(s_w, dtype=np.float64)
    acc_scale = s_in * s_w
    red = tuple(i for i in range(w_int.ndim) if i != w_axis)
    wsum = w_int.astype(np.int64).sum(axis=red)
    b_quant = np.round(np.asarray(bias_real, dtype=np.float64) / acc_scale).astype(np.int64)
    b_eff = b_quant - np.int64(z_in) * wsum
    if np.any(np.abs(b_eff) > fixed.INT32_MAX):
        raise OverflowError("folded bias exceeds INT32 range")
    return b_eff.astype(np.int64)
