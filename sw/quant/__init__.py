"""Argus quantization toolchain: ONNX import + float-vs-INT8 fidelity scoring.

Turns a trained detector (ONNX) into the quantized `argus.graph.Graph` and scores
the result against the onnxruntime float oracle (doc 03 §3). Kept separate from the
`argus` numeric core because it depends on onnx/onnxruntime; the core is numpy-only.
"""
