"""Graph IR + the golden-model runner (the verification oracle, decision D17).

A quantized network is a list of typed layers over a tensor environment. The
runner executes them with the bit-exact integer operators in `ops`, so its
per-layer outputs are the reference every RTL block is checked against. It can
dump per-layer input/output vectors into `dv/golden/` for Phase-2 cocotb tests.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
import numpy as np

from . import ops, activations
from .quant import QParams


# --------------------------------------------------------------------------- #
# Layer types. Each has a name, its input tensor name(s), and a run() that      #
# takes/returns the tensor environment {name: (int8 array, QParams)}.          #
# --------------------------------------------------------------------------- #
@dataclass
class ConvLayer:
    name: str
    inp: str
    w_int8: np.ndarray            # (Cout, Cin, KH, KW) int8
    b_eff: np.ndarray             # (Cout,) int64  (folded bias)
    req_mant: np.ndarray          # (Cout,) int32
    req_shift: np.ndarray         # (Cout,) int
    conv_qp: QParams              # requant target == activation input qp
    stride: int = 1
    pad: int = 0
    dilation: int = 1
    act: str | None = None        # None => linear (e.g. detection head)
    act_kwargs: dict = field(default_factory=dict)
    act_qp: QParams | None = None  # activation output qp (== layer output qp)
    op = "CONV"

    @property
    def inputs(self):
        return [self.inp]

    def run(self, env):
        x, xqp = env[self.inp]
        acc = ops.conv2d_int8(x, self.w_int8, self.stride, self.pad,
                              self.dilation, pad_value=int(xqp.zero_point))
        q = ops.requantize_per_channel(acc, self.b_eff, self.req_mant,
                                       self.req_shift, int(self.conv_qp.zero_point))
        if self.act is None:
            return q, self.conv_qp
        lut = activations.build_lut(self.act, self.conv_qp, self.act_qp, **self.act_kwargs)
        return ops.apply_lut(q, lut), self.act_qp


@dataclass
class MaxPoolLayer:
    name: str
    inp: str
    k: int = 2
    stride: int = 2
    pad: int = 0
    op = "MAXPOOL"

    @property
    def inputs(self):
        return [self.inp]

    def run(self, env):
        x, xqp = env[self.inp]
        return ops.maxpool_int8(x, self.k, self.stride, self.pad), xqp   # qp unchanged


@dataclass
class UpsampleLayer:
    name: str
    inp: str
    op = "UPSAMPLE"

    @property
    def inputs(self):
        return [self.inp]

    def run(self, env):
        x, xqp = env[self.inp]
        return ops.upsample_nn2x(x), xqp


@dataclass
class SliceLayer:
    name: str
    inp: str
    start: int
    end: int                      # channel range [start:end] on axis 1
    op = "SLICE"

    @property
    def inputs(self):
        return [self.inp]

    def run(self, env):
        x, xqp = env[self.inp]
        return ops.slice_channels(x, self.start, self.end), xqp   # qp unchanged (view)


@dataclass
class ConcatLayer:
    name: str
    inps: list
    out_qp: QParams
    op = "CONCAT"

    @property
    def inputs(self):
        return list(self.inps)

    def run(self, env):
        pairs = [(env[n][0], env[n][1]) for n in self.inps]
        return ops.concat_rescale(pairs, self.out_qp, axis=1), self.out_qp


@dataclass
class AddLayer:
    name: str
    inps: list                    # [a, b]
    out_qp: QParams
    op = "ELTADD"

    @property
    def inputs(self):
        return list(self.inps)

    def run(self, env):
        (a, aqp), (b, bqp) = env[self.inps[0]], env[self.inps[1]]
        return ops.eltwise_add_int8(a, aqp, b, bqp, self.out_qp), self.out_qp


@dataclass
class Graph:
    name: str
    input_name: str
    input_qp: QParams
    layers: list
    output_names: list
    input_shape: tuple | None = None                 # (N,C,H,W); enables shape inference
    # decode metadata (anchor-based heads)
    num_classes: int = 80
    strides: list = field(default_factory=list)     # per output head
    anchors: list = field(default_factory=list)      # per head: [(w,h),...] in pixels

    def run(self, x_int8, dump_dir: str | None = None):
        """Execute the graph. Returns {name: (int8 array, QParams)}. If
        ``dump_dir`` is given, writes per-layer golden vectors + a manifest."""
        env = {self.input_name: (np.asarray(x_int8, dtype=np.int8), self.input_qp)}
        manifest = []
        for layer in self.layers:
            out, oqp = layer.run(env)
            env[layer.name] = (out, oqp)
            manifest.append({
                "name": layer.name, "op": layer.op,
                "inputs": layer.inputs, "shape": list(out.shape),
                "scale": _scale_list(oqp.scale), "zero_point": _zp_list(oqp.zero_point),
            })
            if dump_dir:
                _dump_layer(dump_dir, self.name, layer, env, out)
        if dump_dir:
            _write_manifest(dump_dir, self.name, manifest, self.output_names)
        return env


def _scale_list(s):
    return float(s) if np.ndim(s) == 0 else [float(v) for v in np.ravel(s)]


def _zp_list(z):
    return int(z) if np.ndim(z) == 0 else [int(v) for v in np.ravel(z)]


def _dump_layer(dump_dir, gname, layer, env, out):
    d = os.path.join(dump_dir, gname)
    os.makedirs(d, exist_ok=True)
    arrays = {f"in_{i}": np.asarray(env[n][0]) for i, n in enumerate(layer.inputs)}
    arrays["out"] = np.asarray(out)
    np.savez_compressed(os.path.join(d, f"{layer.name}.npz"), **arrays)


def _write_manifest(dump_dir, gname, manifest, outputs):
    d = os.path.join(dump_dir, gname)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"graph": gname, "outputs": outputs, "layers": manifest}, f, indent=2)
