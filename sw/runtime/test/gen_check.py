#!/usr/bin/env python3
"""gen_check.py — validate the C firmware (argus_detect) against the numpy oracle
sw/argus/decode.py on the nano_yolo two-head config.

Builds two INT8 head tensors (head_s 8x8 stride4, head_l 16x16 stride2; 3 anchors,
2 classes — refnet.py) with a handful of planted detections, including one
deliberately overlapping same-class pair so NMS must suppress one. Runs decode.py
(dequantize -> decode_head per head -> nms) for the golden boxes, runs the
compiled C `decode_test` on the byte-identical tensors, and asserts the two box
sets match (count + per-box coords/score/class to within float-library rounding).

  usage: gen_check.py <path-to-compiled-decode_test>
"""
import os
import sys
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.abspath(os.path.join(HERE, "..", ".."))      # repo/sw
sys.path.insert(0, SW)
import argus.decode as D   # noqa: E402

C = 2
A = 3
F = 5 + C                                                  # 7
HEAD_CH = A * F                                            # 21
ANCH_S = [(8, 10), (12, 16), (20, 24)]
ANCH_L = [(4, 5), (6, 8), (10, 12)]
SCALE_S, SCALE_L = 0.05, 0.04
CONF, IOU = 0.25, 0.45
HS_BIN, HL_BIN = "/tmp/argus_head_s.bin", "/tmp/argus_head_l.bin"


def planted(H, W):
    """(HEAD_CH,H,W) int8: background gated off (obj logit -100)."""
    t = np.zeros((HEAD_CH, H, W), dtype=np.int16)
    for a in range(A):
        t[a * F + 4, :, :] = -100        # objectness off everywhere
    return t


def put(t, a, gy, gx, cls, obj, tw, th, tx=10, ty=-10):
    base = a * F
    t[base + 0, gy, gx] = tx
    t[base + 1, gy, gx] = ty
    t[base + 2, gy, gx] = tw
    t[base + 3, gy, gx] = th
    t[base + 4, gy, gx] = obj
    for c in range(C):
        t[base + 5 + c, gy, gx] = 100 if c == cls else -100


def build():
    hs = planted(8, 8)
    # D1 big cls0 ; D2 big cls0 overlapping D1 (lower score -> suppressed) ; D3 small cls1
    put(hs, 0, 1, 1, 0, obj=100, tw=30, th=30)
    put(hs, 0, 1, 2, 0, obj=90,  tw=30, th=30)
    put(hs, 0, 6, 6, 1, obj=80,  tw=-50, th=-50)

    hl = planted(16, 16)
    # D4 small cls0 ; D5 small cls1 (both kept, far apart)
    put(hl, 0, 2, 2, 0, obj=70, tw=-50, th=-50)
    put(hl, 0, 12, 12, 1, obj=60, tw=-50, th=-50)

    hs = np.clip(hs, -128, 127).astype(np.int8)
    hl = np.clip(hl, -128, 127).astype(np.int8)
    return hs, hl


def oracle(hs, hl):
    hsf = (hs.astype(np.float64) * SCALE_S)[None]          # (1,21,8,8)
    hlf = (hl.astype(np.float64) * SCALE_L)[None]          # (1,21,16,16)
    boxes = D.decode_head(hsf, ANCH_S, 4, C, conf_thresh=CONF)
    boxes += D.decode_head(hlf, ANCH_L, 2, C, conf_thresh=CONF)
    kept = D.nms(boxes, iou_thresh=IOU)
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
             float(b[4]), int(b[5])) for b in kept]


def parse(text):
    out = []
    for line in text.strip().splitlines():
        if line.strip():
            p = line.split()
            out.append((float(p[0]), float(p[1]), float(p[2]), float(p[3]),
                        float(p[4]), int(p[5])))
    return out


def main():
    if len(sys.argv) != 2:
        print("usage: gen_check.py <decode_test-binary>"); return 1
    cbin = sys.argv[1]

    hs, hl = build()
    hs.tofile(HS_BIN)                                       # C-order CHW bytes
    hl.tofile(HL_BIN)

    gold = oracle(hs, hl)
    res = subprocess.run([cbin, HS_BIN, str(SCALE_S), HL_BIN, str(SCALE_L)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print("FAIL: decode_test rc=%d\n%s" % (res.returncode, res.stderr)); return 1
    got = parse(res.stdout)

    print("  oracle boxes: %d   firmware boxes: %d  (5 planted, 1 overlap "
          "-> NMS should keep 4)" % (len(gold), len(got)))
    if len(gold) != len(got):
        print("FAIL: box-count mismatch\n  gold:", gold, "\n  got :", got); return 1
    if len(gold) != 4:
        print("FAIL: expected 4 kept after NMS, got %d (NMS not exercised?)" % len(gold))
        return 1

    EPS_XY, EPS_SC = 1e-3, 1e-5
    errs = 0
    for i, (g, c) in enumerate(zip(gold, got)):   # both score-desc => aligned
        if g[5] != c[5]:
            print("FAIL box %d class %d!=%d" % (i, c[5], g[5])); errs += 1
        for j, nm in enumerate(("x1", "y1", "x2", "y2")):
            if abs(g[j] - c[j]) > EPS_XY:
                print("FAIL box %d %s %.6f vs %.6f" % (i, nm, c[j], g[j])); errs += 1
        if abs(g[4] - c[4]) > EPS_SC:
            print("FAIL box %d score %.8f vs %.8f" % (i, c[4], g[4])); errs += 1

    if errs:
        print("FW DECODE: FAIL (%d field errors)" % errs); return 1
    print("FW DECODE: PASS (%d boxes match decode.py within %.0e px / %.0e score; "
          "per-class NMS suppressed 1 overlap)" % (len(gold), EPS_XY, EPS_SC))
    return 0


if __name__ == "__main__":
    sys.exit(main())
