"""Descriptor format v0 — the frozen hardware/software contract (doc 02 §5.1).

The compiler emits a list of these fixed-size records into descriptor RAM; the
RTL sequencer (Phase 2/4) expands each into the tiled loop nest. This module is
the single source of truth for the bit layout: change it only by bumping
FORMAT_VERSION and updating doc 02 §5.1 together.

Record: 48 bytes, little-endian, fields packed LSB-first in declaration order.
311 bits used, 73 reserved for v0.x growth (e.g. extra residual/concat sources).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as dc_fields
import json

FORMAT_VERSION = 1   # v1: + lut_addr field (activation-LUT base for the HW param store)
MAGIC = b"AR13"
RECORD_BYTES = 48
HEADER_BYTES = 16


# Opcodes (descriptor `op` field).
class OP:
    CONV = 0
    DWCONV = 1        # reserved (no depthwise in baseline, decision D8)
    MAXPOOL = 2
    UPSAMPLE = 3
    CONCAT = 4
    ELTADD = 5
    ACT = 6           # standalone activation/requant pass
    SLICE = 7         # channel route-group (YOLOv4-tiny CSP); a view, foldable to addressing
    NAMES = {0: "CONV", 1: "DWCONV", 2: "MAXPOOL", 3: "UPSAMPLE",
             4: "CONCAT", 5: "ELTADD", 6: "ACT", 7: "SLICE"}


# `flags` bit assignments.
class FLAG:
    LAST_LAYER = 1 << 0     # final descriptor in the list
    IRQ_ON_DONE = 1 << 1    # raise user_irq when this descriptor completes
    HAS_RESIDUAL = 1 << 2   # in_addr2 is a residual-add source
    HAS_CONCAT2 = 1 << 3    # in_addr2 is a concat partner
    IS_OUTPUT = 1 << 4      # output is a network head (read back by firmware)


# (name, bit-width). Order defines the LSB-first packing. Keep in sync with doc.
FIELDS = [
    ("op", 4),
    ("cin", 12), ("cout", 12),
    ("hin", 12), ("win", 12), ("hout", 12), ("wout", 12),
    ("k", 3), ("stride", 2), ("pad", 2), ("dilation", 2),
    ("act_lut_sel", 2),
    ("tile_h", 8), ("tile_w", 8), ("tile_c", 8),
    ("flags", 8),
    ("in_addr", 32), ("in_addr2", 32), ("w_addr", 32),
    ("out_addr", 32), ("bias_addr", 32), ("req_addr", 32),
    ("lut_addr", 32),                      # v1: activation-LUT base (offset 311); HW reads desc_rec[311+:32]
]
_TOTAL_BITS = sum(w for _, w in FIELDS)
assert _TOTAL_BITS <= RECORD_BYTES * 8, (_TOTAL_BITS, RECORD_BYTES * 8)


@dataclass
class Descriptor:
    op: int = OP.CONV
    cin: int = 0
    cout: int = 0
    hin: int = 0
    win: int = 0
    hout: int = 0
    wout: int = 0
    k: int = 1
    stride: int = 1
    pad: int = 0
    dilation: int = 1
    act_lut_sel: int = 0
    tile_h: int = 0
    tile_w: int = 0
    tile_c: int = 0
    flags: int = 0
    in_addr: int = 0
    in_addr2: int = 0
    w_addr: int = 0
    out_addr: int = 0
    bias_addr: int = 0
    req_addr: int = 0
    lut_addr: int = 0

    def validate(self) -> "Descriptor":
        for name, width in FIELDS:
            v = getattr(self, name)
            if not isinstance(v, int) or v < 0 or v >= (1 << width):
                raise ValueError(f"{name}={v!r} does not fit unsigned {width}-bit field")
        return self

    def pack(self) -> bytes:
        self.validate()
        acc = 0
        pos = 0
        for name, width in FIELDS:
            acc |= (getattr(self, name) & ((1 << width) - 1)) << pos
            pos += width
        return acc.to_bytes(RECORD_BYTES, "little")

    @classmethod
    def unpack(cls, b: bytes) -> "Descriptor":
        if len(b) != RECORD_BYTES:
            raise ValueError(f"expected {RECORD_BYTES} bytes, got {len(b)}")
        acc = int.from_bytes(b, "little")
        pos = 0
        kw = {}
        for name, width in FIELDS:
            kw[name] = (acc >> pos) & ((1 << width) - 1)
            pos += width
        return cls(**kw)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in dc_fields(self)}
        d["op_name"] = OP.NAMES.get(self.op, "?")
        return d


# --------------------------------------------------------------------------- #
# Descriptor list (binary blob with header + JSON sidecar).                   #
# --------------------------------------------------------------------------- #
def pack_list(descriptors) -> bytes:
    body = b"".join(d.pack() for d in descriptors)
    header = (MAGIC
              + FORMAT_VERSION.to_bytes(2, "little")
              + RECORD_BYTES.to_bytes(2, "little")
              + len(descriptors).to_bytes(4, "little")
              + (0).to_bytes(4, "little"))               # reserved
    assert len(header) == HEADER_BYTES
    return header + body


def unpack_list(blob: bytes):
    if blob[:4] != MAGIC:
        raise ValueError("bad descriptor blob magic")
    version = int.from_bytes(blob[4:6], "little")
    rec = int.from_bytes(blob[6:8], "little")
    count = int.from_bytes(blob[8:12], "little")
    if version != FORMAT_VERSION:
        raise ValueError(f"descriptor format version {version} != {FORMAT_VERSION}")
    if rec != RECORD_BYTES:
        raise ValueError(f"record size {rec} != {RECORD_BYTES}")
    out = []
    off = HEADER_BYTES
    for _ in range(count):
        out.append(Descriptor.unpack(blob[off:off + RECORD_BYTES]))
        off += RECORD_BYTES
    return out


def dump_json(descriptors, path: str) -> None:
    with open(path, "w") as f:
        json.dump({"format_version": FORMAT_VERSION, "record_bytes": RECORD_BYTES,
                   "count": len(descriptors),
                   "descriptors": [d.to_dict() for d in descriptors]}, f, indent=2)
