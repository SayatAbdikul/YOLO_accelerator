import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from argus import descriptor as D


def test_record_size_and_pack_length():
    d = D.Descriptor(op=D.OP.CONV, cin=3, cout=16, hin=32, win=32, hout=32, wout=32, k=3)
    assert len(d.pack()) == D.RECORD_BYTES


def test_field_overflow_rejected():
    for bad in [D.Descriptor(cin=4096),         # 12-bit field max 4095
                D.Descriptor(k=8),               # 3-bit field max 7
                D.Descriptor(stride=4),          # 2-bit field max 3
                D.Descriptor(in_addr=1 << 32)]:  # 32-bit field
        try:
            bad.pack()
            raised = False
        except ValueError:
            raised = True
        assert raised


def test_roundtrip_random():
    rng = np.random.default_rng(11)
    for _ in range(200):
        d = D.Descriptor(
            op=int(rng.integers(0, 7)),
            cin=int(rng.integers(0, 4096)), cout=int(rng.integers(0, 4096)),
            hin=int(rng.integers(0, 4096)), win=int(rng.integers(0, 4096)),
            hout=int(rng.integers(0, 4096)), wout=int(rng.integers(0, 4096)),
            k=int(rng.integers(0, 8)), stride=int(rng.integers(0, 4)),
            pad=int(rng.integers(0, 4)), dilation=int(rng.integers(0, 4)),
            act_lut_sel=int(rng.integers(0, 4)),
            tile_h=int(rng.integers(0, 256)), tile_w=int(rng.integers(0, 256)),
            tile_c=int(rng.integers(0, 256)), flags=int(rng.integers(0, 256)),
            in_addr=int(rng.integers(0, 1 << 32)), in_addr2=int(rng.integers(0, 1 << 32)),
            w_addr=int(rng.integers(0, 1 << 32)), out_addr=int(rng.integers(0, 1 << 32)),
            bias_addr=int(rng.integers(0, 1 << 32)), req_addr=int(rng.integers(0, 1 << 32)),
        )
        assert D.Descriptor.unpack(d.pack()) == d


def test_blob_header_and_list_roundtrip():
    ds = [D.Descriptor(op=D.OP.CONV, cout=i + 1) for i in range(5)]
    blob = D.pack_list(ds)
    assert blob[:4] == D.MAGIC
    assert len(blob) == D.HEADER_BYTES + 5 * D.RECORD_BYTES
    assert D.unpack_list(blob) == ds


def test_bad_magic_and_version():
    blob = bytearray(D.pack_list([D.Descriptor()]))
    try:
        D.unpack_list(b"XXXX" + bytes(blob[4:]))
        raised = False
    except ValueError:
        raised = True
    assert raised
