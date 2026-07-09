"""PTQ activation-range calibration (doc 04 §1.1).

Observes activation tensors over a calibration set and chooses per-tensor INT8
asymmetric QParams via TFLite's ChooseQuantizationParams. Min/max and percentile
estimators are provided (percentile is more robust to outliers, which matters for
the wide-range first conv and detection head — doc 03 §3).
"""
from __future__ import annotations

import numpy as np

from .quant import QParams


def choose_qparams(rmin: float, rmax: float, qmin: int = -128, qmax: int = 127,
                   symmetric: bool = False) -> QParams:
    """TFLite ChooseQuantizationParams for INT8 asymmetric (range includes 0)."""
    rmin = min(float(rmin), 0.0)
    rmax = max(float(rmax), 0.0)
    if rmax == rmin:
        return QParams(1.0, 0)
    if symmetric:
        absmax = max(abs(rmin), abs(rmax))
        return QParams(absmax / qmax, 0)
    scale = (rmax - rmin) / (qmax - qmin)
    zp = int(round(np.clip(qmin - rmin / scale, qmin, qmax)))
    return QParams(scale, zp)


class MinMaxCalibrator:
    """Tracks the running [min,max] of each named tensor."""

    def __init__(self):
        self.lo: dict[str, float] = {}
        self.hi: dict[str, float] = {}

    def observe(self, name: str, x: np.ndarray) -> None:
        lo, hi = float(np.min(x)), float(np.max(x))
        self.lo[name] = min(self.lo.get(name, lo), lo)
        self.hi[name] = max(self.hi.get(name, hi), hi)

    def qparams(self, name: str, **kw) -> QParams:
        return choose_qparams(self.lo[name], self.hi[name], **kw)


class PercentileCalibrator:
    """Collects samples per tensor and clips to a symmetric percentile."""

    def __init__(self, pct: float = 99.99, max_samples: int = 200_000):
        self.pct = pct
        self.max_samples = max_samples
        self.buf: dict[str, list] = {}

    def observe(self, name: str, x: np.ndarray) -> None:
        flat = np.asarray(x, dtype=np.float64).ravel()
        b = self.buf.setdefault(name, [])
        if sum(a.size for a in b) < self.max_samples:
            b.append(flat)

    def qparams(self, name: str, **kw) -> QParams:
        vals = np.concatenate(self.buf[name])
        hi = float(np.percentile(np.abs(vals), self.pct))
        lo = float(np.percentile(vals, 100 - self.pct))
        return choose_qparams(min(lo, -hi if lo < 0 else lo), hi, **kw)
