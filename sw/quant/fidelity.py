"""Float-vs-INT8 fidelity: score the quantized Graph against the ONNX float oracle.

The doc-03 §3 validation says the golden model must reproduce the float ONNX-runtime
output within rounding. This module quantifies "within rounding": it runs onnxruntime
(float) and the argus INT8 Graph on the same input and reports, per layer and end to
end, SQNR (dB) and cosine similarity in dequantized real units. The same machinery,
fed a detector's two heads + COCO labels, becomes the mAP gate (see eval_map()).
"""
from __future__ import annotations

import numpy as np

from .import_onnx import _ort_session_all_tensors, IRConv


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB (higher = closer). inf if exact."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    test = np.asarray(test, dtype=np.float64).ravel()
    noise = np.sum((ref - test) ** 2)
    if noise == 0:
        return float("inf")
    sig = np.sum(ref ** 2)
    if sig == 0:
        return float("-inf")
    return float(10.0 * np.log10(sig / noise))


def cosine(ref: np.ndarray, test: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(test, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def run_float(model, im, x) -> dict:
    """Run ORT once; return {sanitized_tensor_name: float ndarray} for every tensor."""
    sess, out_names, extra = _ort_session_all_tensors(model, im)
    raw_to_san = dict(im.name_map)
    outs = sess.run(out_names, {im.input_raw: np.asarray(x, dtype=np.float32), **extra})
    return {raw_to_san.get(n, n): v for n, v in zip(out_names, outs)}


def compare(model, im, graph, x):
    """Run both models on float input `x`; return a list of per-layer fidelity dicts
    and an end-to-end summary. INT8 outputs are dequantized before comparison."""
    fref = run_float(model, im, x)
    x_int8 = graph.input_qp.quantize(np.asarray(x, dtype=np.float64))
    env = graph.run(x_int8)

    rows = []
    for layer in graph.layers:
        q, qp = env[layer.name]
        deq = qp.dequantize(q)
        ref = fref.get(layer.name)
        if ref is None or ref.shape != deq.shape:
            rows.append({"name": layer.name, "op": layer.op, "shape": list(deq.shape),
                         "sqnr_db": None, "cosine": None,
                         "note": "no float ref" if ref is None else f"shape {ref.shape}!={deq.shape}"})
            continue
        rows.append({"name": layer.name, "op": layer.op, "shape": list(deq.shape),
                     "sqnr_db": round(sqnr_db(ref, deq), 2),
                     "cosine": round(cosine(ref, deq), 5)})
    # End to end over the declared outputs.
    outs = []
    for nm in graph.output_names:
        q, qp = env[nm]
        deq = qp.dequantize(q)
        ref = fref[nm]
        outs.append({"name": nm, "sqnr_db": round(sqnr_db(ref, deq), 2),
                     "cosine": round(cosine(ref, deq), 5),
                     "max_abs_err": float(np.max(np.abs(ref - deq))),
                     "ref_rms": float(np.sqrt(np.mean(ref ** 2)))})
    worst_sqnr = min((o["sqnr_db"] for o in outs), default=float("inf"))
    worst_cos = min((o["cosine"] for o in outs), default=1.0)
    summary = {"outputs": outs, "worst_output_sqnr_db": worst_sqnr,
               "worst_output_cosine": worst_cos}
    return rows, summary


def format_report(rows, summary) -> str:
    lines = [f"{'layer':<22}{'op':<10}{'shape':<20}{'SQNR dB':>9}{'cosine':>9}"]
    lines.append("-" * 70)
    for r in rows:
        s = "" if r["sqnr_db"] is None else f"{r['sqnr_db']:>9.2f}"
        c = r.get("note", "") if r["cosine"] is None else f"{r['cosine']:>9.5f}"
        lines.append(f"{r['name']:<22}{r['op']:<10}{str(r['shape']):<20}{s}{c}")
    lines.append("-" * 70)
    for o in summary["outputs"]:
        lines.append(f"OUT {o['name']:<18}{'':10}{'':20}{o['sqnr_db']:>9.2f}{o['cosine']:>9.5f}"
                     f"   max|e|={o['max_abs_err']:.4g} rms={o['ref_rms']:.4g}")
    lines.append(f"\nworst output: SQNR {summary['worst_output_sqnr_db']:.2f} dB, "
                 f"cosine {summary['worst_output_cosine']:.5f}")
    return "\n".join(lines)
