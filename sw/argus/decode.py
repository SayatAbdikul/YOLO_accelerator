"""Detection head decode + NMS — reference for the PicoRV32 firmware (decision
D9: this runs in software, not hardware). Consumes *dequantized* head tensors.

Anchor-based decode (YOLOv3/v4-tiny convention): each head has A anchors and the
channel axis is grouped per anchor as [tx, ty, tw, th, obj, cls_0..cls_{C-1}].
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def decode_head(head, anchors, stride, num_classes, conf_thresh=0.25):
    """head: (1, A*(5+C), H, W) float. Returns list of
    [x1, y1, x2, y2, score, class] in input-pixel coords."""
    head = np.asarray(head, dtype=np.float64)
    _, ch, H, W = head.shape
    A = len(anchors)
    assert ch == A * (5 + num_classes), (ch, A, num_classes)
    t = head.reshape(A, 5 + num_classes, H, W)
    gy, gx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    boxes = []
    for a, (aw, ah) in enumerate(anchors):
        tx, ty, tw, th, obj = t[a, 0], t[a, 1], t[a, 2], t[a, 3], t[a, 4]
        bx = (sigmoid(tx) + gx) * stride
        by = (sigmoid(ty) + gy) * stride
        bw = aw * np.exp(np.clip(tw, -10, 10))
        bh = ah * np.exp(np.clip(th, -10, 10))
        conf = sigmoid(obj)
        cls = sigmoid(t[a, 5:])                       # independent logistic (v3/v4)
        cls_id = np.argmax(cls, axis=0)
        cls_best = np.max(cls, axis=0)
        score = conf * cls_best
        ys, xs = np.nonzero(score > conf_thresh)
        for yy, xx in zip(ys, xs):
            cx, cy, w, h = bx[yy, xx], by[yy, xx], bw[yy, xx], bh[yy, xx]
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                          float(score[yy, xx]), int(cls_id[yy, xx])])
    return boxes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, iou_thresh=0.45):
    """Greedy per-class NMS. boxes: list of [x1,y1,x2,y2,score,class]."""
    out = []
    for c in {int(b[5]) for b in boxes}:
        cls = sorted([b for b in boxes if int(b[5]) == c], key=lambda b: -b[4])
        keep = []
        while cls:
            best = cls.pop(0)
            keep.append(best)
            cls = [b for b in cls if iou(best, b) < iou_thresh]
        out.extend(keep)
    return sorted(out, key=lambda b: -b[4])


def detect(heads, anchors_per_head, strides, num_classes,
           conf_thresh=0.25, iou_thresh=0.45):
    """Full post-processing across all heads -> final detections."""
    all_boxes = []
    for head, anchors, stride in zip(heads, anchors_per_head, strides):
        all_boxes.extend(decode_head(head, anchors, stride, num_classes, conf_thresh))
    return nms(all_boxes, iou_thresh)
