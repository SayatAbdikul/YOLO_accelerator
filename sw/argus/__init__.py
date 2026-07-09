"""Argus-130 software stack — the bit-exact golden model, quantizer, descriptor
contract, and compiler for the open-source SKY130 YOLO accelerator.

This package is the *numeric specification* of the chip. Every RTL block (Phase 2+)
is verified bit-exactly against the operators implemented here (decision D17).

Submodules (mirrors the doc's sw/{sim,quant,compiler,runtime} roles):
  fixed        gemmlowp-exact fixed-point primitives (the heart of requantize)
  quant        QParams, (de)quantize, per-channel weight + per-tensor activation
  activations  256-entry INT8->INT8 activation LUT builders (LeakyReLU/ReLU/SiLU/...)
  ops          bit-exact integer operators (conv/requant/lut/pool/upsample/concat/add)
  graph        Graph IR + the golden-model runner (the verification oracle)  [sw/sim]
  calibrate    activation-range calibration for PTQ                          [sw/quant]
  descriptor   Descriptor format v0 — the frozen HW/SW contract              [sw/compiler]
  compiler     Graph IR -> descriptor list + packed weight blob              [sw/compiler]
  refnet       synthetic "nano-YOLO" to exercise the whole pipeline offline
  decode       anchor box decode + NMS reference (PicoRV32 firmware side)     [sw/runtime]
"""

__version__ = "0.1.0"  # Phase 1 (P1) — modeling + toolchain
