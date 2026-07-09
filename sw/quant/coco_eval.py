"""Self-contained COCO detection mAP (no pycocotools).

The Phase-1 fidelity gate (doc 03 §3) is *relative*: INT8 must stay within ~2 mAP
points of the float model. Both graphs are scored by the identical metric here, so
the delta is what the gate reads; the absolute number is a sanity check (it should
land near the published YOLOv3-tiny ~33 % mAP@0.5). We deliberately avoid the
pycocotools C-extension (tight disk, no compiler dependency) and reimplement COCO's
101-point AP — validated by the float number matching the model card.

Everything works in the 80 contiguous detector class indices (0..79). COCO stores
`category_id` in a sparse 1..90 space; `coco91_to_80` maps it back.
"""
from __future__ import annotations

import json

import numpy as np

# Canonical 80→91 COCO category map (detector index → COCO category_id).
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
COCO91_TO_80 = {c: i for i, c in enumerate(COCO80_TO_91)}


def xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def letterbox_inverse(box_xyxy, orig_h, orig_w, size=416):
    """Map a box from letterboxed `size`×`size` pixels back to original-image pixels.
    Mirrors quant.images.letterbox (aspect-preserving, centered pad)."""
    scale = size / max(orig_h, orig_w)
    nh, nw = max(1, round(orig_h * scale)), max(1, round(orig_w * scale))
    top, left = (size - nh) // 2, (size - nw) // 2
    x1, y1, x2, y2 = box_xyxy
    ix1 = min(max((x1 - left) / scale, 0.0), orig_w)
    iy1 = min(max((y1 - top) / scale, 0.0), orig_h)
    ix2 = min(max((x2 - left) / scale, 0.0), orig_w)
    iy2 = min(max((y2 - top) / scale, 0.0), orig_h)
    return [ix1, iy1, ix2, iy2]


def load_annotations(ann_path):
    """Parse instances_val2017.json → (gt, sizes, file_names).
    gt[image_id] = list of (class80, [x1,y1,x2,y2]); crowd annotations dropped.
    sizes[image_id] = (height, width); file_names[image_id] = 'xx…x.jpg'."""
    with open(ann_path) as f:
        data = json.load(f)
    sizes, file_names = {}, {}
    for im in data["images"]:
        sizes[im["id"]] = (im["height"], im["width"])
        file_names[im["id"]] = im["file_name"]
    gt = {}
    for a in data["annotations"]:
        if a.get("iscrowd", 0):
            continue
        cls = COCO91_TO_80.get(a["category_id"])
        if cls is None:
            continue
        gt.setdefault(a["image_id"], []).append((cls, xywh_to_xyxy(a["bbox"])))
    return gt, sizes, file_names


def select_image_ids(gt, n):
    """Deterministic subset: image ids that carry ≥1 annotation, sorted, first n."""
    ids = sorted(i for i, anns in gt.items() if anns)
    return ids[:n] if n else ids


def _iou_matrix(dets, gts):
    """dets (D,4), gts (G,4) xyxy → IoU (D,G)."""
    if len(dets) == 0 or len(gts) == 0:
        return np.zeros((len(dets), len(gts)))
    d = np.asarray(dets, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    x1 = np.maximum(d[:, None, 0], g[None, :, 0])
    y1 = np.maximum(d[:, None, 1], g[None, :, 1])
    x2 = np.minimum(d[:, None, 2], g[None, :, 2])
    y2 = np.minimum(d[:, None, 3], g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ad = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = ad[:, None] + ag[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _ap_101(scores, matched, n_gt):
    """COCO 101-point AP from per-detection (score, is-TP) and the GT count."""
    if n_gt == 0:
        return float("nan")                       # class excluded from the mean
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(matched, dtype=np.float64)[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1.0 - tp)
    rec = tp_cum / n_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]   # precision envelope
    rec_thr = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rec_thr, side="left")
    p = np.where(idx < len(prec), prec[np.clip(idx, 0, len(prec) - 1)], 0.0)
    return float(p.mean())


def compute_map(detections, gt, image_ids, num_classes=80,
                iou_thrs=tuple(np.round(np.arange(0.5, 1.0, 0.05), 2))):
    """detections[image_id] = [[x1,y1,x2,y2,score,class80], …] in ORIGINAL pixels.
    gt[image_id] = [(class80, [x1,y1,x2,y2]), …] in original pixels.
    Returns {map50, map5095, per_iou:{thr:mAP}, ap50_per_class:{cls:AP}}."""
    image_ids = list(image_ids)
    # Index GT and detections by class.
    gt_by_cls = {c: {} for c in range(num_classes)}      # cls -> {img: [boxes]}
    n_gt = {c: 0 for c in range(num_classes)}
    for img in image_ids:
        for cls, box in gt.get(img, []):
            gt_by_cls[cls].setdefault(img, []).append(box)
            n_gt[cls] += 1
    det_by_cls = {c: [] for c in range(num_classes)}     # cls -> [(score,img,box)]
    for img in image_ids:
        for d in detections.get(img, []):
            det_by_cls[int(d[5])].append((float(d[4]), img, d[:4]))

    # Pre-sort detections per class and precompute IoU to that image's GT once.
    pre = {}
    for c in range(num_classes):
        dets = sorted(det_by_cls[c], key=lambda t: -t[0])
        scores = np.array([s for s, _, _ in dets])
        # for each det, IoU vector to its image's GT boxes (+ a per-image gt index list)
        ious, gidx = [], []
        for _, img, box in dets:
            gts = gt_by_cls[c].get(img, [])
            row = _iou_matrix([box], gts)[0] if gts else np.zeros(0)
            ious.append(row)
            gidx.append(img)
        pre[c] = (scores, ious, gidx)

    per_iou = {}
    ap50_per_class = {}
    for thr in iou_thrs:
        aps = []
        for c in range(num_classes):
            scores, ious, gidx = pre[c]
            used = {}                                    # img -> set of claimed gt indices
            matched = np.zeros(len(scores), dtype=bool)
            for k in range(len(scores)):
                row = ious[k]
                if len(row) == 0:
                    continue
                u = used.setdefault(gidx[k], set())
                best_j, best_v = -1, thr
                for j in range(len(row)):
                    if j in u:
                        continue
                    if row[j] >= best_v:
                        best_v, best_j = row[j], j
                if best_j >= 0:
                    u.add(best_j)
                    matched[k] = True
            ap = _ap_101(scores, matched, n_gt[c])
            if not np.isnan(ap):
                aps.append(ap)
            if abs(thr - 0.5) < 1e-9:
                ap50_per_class[c] = ap
        per_iou[float(thr)] = float(np.mean(aps)) if aps else float("nan")

    return {
        "map50": per_iou[0.5],
        "map5095": float(np.nanmean(list(per_iou.values()))),
        "per_iou": per_iou,
        "ap50_per_class": ap50_per_class,
        "n_images": len(image_ids),
        "n_gt": int(sum(n_gt.values())),
    }
