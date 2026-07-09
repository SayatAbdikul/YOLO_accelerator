"""Known-answer tests for the self-implemented COCO mAP (sw/quant/coco_eval.py).

The mAP gate's credibility rests on this metric being correct, so pin its behaviour
on hand-checked cases. Pure numpy — no onnx/Pillow, runs in the default suite.
"""
import numpy as np

from quant import coco_eval as ce


def _b(x, y, w, h):
    return [x, y, x + w, y + h]


def test_coco80_91_mapping_is_bijective():
    assert len(ce.COCO80_TO_91) == 80
    assert len(set(ce.COCO80_TO_91)) == 80
    assert ce.COCO80_TO_91[0] == 1 and ce.COCO80_TO_91[-1] == 90
    for i, c in enumerate(ce.COCO80_TO_91):
        assert ce.COCO91_TO_80[c] == i


def test_perfect_detection_is_ap_1():
    gt = {1: [(0, _b(10, 10, 20, 20)), (3, _b(50, 50, 30, 30))], 2: [(0, _b(5, 5, 40, 40))]}
    det = {1: [[10, 10, 30, 30, 0.9, 0], [50, 50, 80, 80, 0.8, 3]],
           2: [[5, 5, 45, 45, 0.95, 0]]}
    r = ce.compute_map(det, gt, [1, 2])
    assert abs(r["map50"] - 1.0) < 1e-9
    assert abs(r["map5095"] - 1.0) < 1e-9          # IoU=1 ⇒ passes every threshold


def test_low_iou_is_miss():
    gt = {1: [(0, _b(0, 0, 10, 10))]}
    det = {1: [[6, 6, 16, 16, 0.9, 0]]}            # IoU ≈ 0.14 < 0.5
    r = ce.compute_map(det, gt, [1], iou_thrs=(0.5,))
    assert r["map50"] == 0.0


def test_half_recall_101pt():
    # 2 GT, 1 correct det ⇒ recall caps at 0.5; 101-pt AP = 51/101.
    gt = {1: [(0, _b(0, 0, 10, 10)), (0, _b(50, 50, 10, 10))]}
    det = {1: [[0, 0, 10, 10, 0.9, 0]]}
    r = ce.compute_map(det, gt, [1], iou_thrs=(0.5,))
    assert abs(r["map50"] - 51.0 / 101.0) < 1e-6


def test_double_detection_second_is_fp():
    # Two dets on one GT: only the first is a TP, recall still reaches 1.0 ⇒ AP=1.0.
    gt = {1: [(0, _b(0, 0, 10, 10))]}
    det = {1: [[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]]}
    r = ce.compute_map(det, gt, [1], iou_thrs=(0.5,))
    assert abs(r["map50"] - 1.0) < 1e-9


def test_classes_without_gt_excluded_from_mean():
    # Only class 0 has GT; a det on class 5 (no GT) must not drag the mean down.
    gt = {1: [(0, _b(0, 0, 10, 10))]}
    det = {1: [[0, 0, 10, 10, 0.9, 0], [100, 100, 110, 110, 0.9, 5]]}
    r = ce.compute_map(det, gt, [1], iou_thrs=(0.5,))
    assert abs(r["map50"] - 1.0) < 1e-9            # class 5 (AP nan) dropped from mean


def test_letterbox_inverse_round_trips_full_box():
    # 100×200 image → 416: full-frame box in letterbox space maps back to the image.
    bb = ce.letterbox_inverse([0, 0, 416, 416], 100, 200, 416)
    assert abs(bb[0] - 0) < 1 and abs(bb[2] - 200) < 1
    assert abs(bb[1] - 0) < 1 and abs(bb[3] - 100) < 1
