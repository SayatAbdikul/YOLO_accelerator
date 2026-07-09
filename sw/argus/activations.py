"""Activation functions as 256-entry INT8->INT8 lookup tables (decision D7).

One programmable table runs LeakyReLU/ReLU/ReLU6 now and SiLU/sigmoid/tanh later
on the *same silicon*. The compiler precomputes the table for each activation
from the input and output QParams; the hardware just indexes it.

Table layout: a flat ``int8[256]`` indexed by the *unsigned* code ``c + 128``
where ``c`` is the INT8 input value. Entry = quantized f(dequantize(c)).
"""
from __future__ import annotations

import numpy as np

from .quant import QParams

# Registry of real-valued activation functions f(x).
FUNCS = {
    "identity": lambda x: x,
    "relu": lambda x: np.maximum(x, 0.0),
    "relu6": lambda x: np.clip(x, 0.0, 6.0),
    "leaky": lambda x, a=0.1: np.where(x >= 0, x, a * x),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "tanh": lambda x: np.tanh(x),
    "silu": lambda x: x / (1.0 + np.exp(-x)),          # x * sigmoid(x)
    "hardswish": lambda x: x * np.clip(x + 3.0, 0.0, 6.0) / 6.0,
}

# Which LUT-select index each activation gets in the descriptor's act_lut_sel
# field (2 bits => 4 live tables loadable at once; superset listed for the SW).
LUT_SEL = {"identity": 0, "leaky": 1, "relu": 2, "silu": 3}


def build_lut(kind: str, qin: QParams, qout: QParams, **kwargs) -> np.ndarray:
    """Return int8[256] LUT implementing f, indexed by (input_code + 128).

    qin/qout must be per-tensor INT8 QParams. ``kwargs`` pass function params
    (e.g. ``a=0.1`` for leaky).
    """
    if kind not in FUNCS:
        raise KeyError(f"unknown activation {kind!r}; have {sorted(FUNCS)}")
    if qin.axis is not None or qout.axis is not None:
        raise ValueError("activation LUTs are per-tensor only")
    codes = np.arange(-128, 128, dtype=np.int64)            # all INT8 inputs
    x = float(qin.scale) * (codes - int(qin.zero_point))    # dequantize
    y = FUNCS[kind](x, **kwargs) if kwargs else FUNCS[kind](x)
    q = np.round(np.asarray(y, dtype=np.float64) / float(qout.scale)) + int(qout.zero_point)
    q = np.clip(q, qout.qmin, qout.qmax).astype(np.int8)
    return q                                                # index 0 == code -128


def lut_index(code_int8: np.ndarray) -> np.ndarray:
    """Map signed INT8 codes to the unsigned [0,255] LUT index."""
    return np.asarray(code_int8, dtype=np.int64) + 128
