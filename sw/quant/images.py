"""Image loading + letterbox preprocessing for real-image calibration / eval.

YOLOv3/v4-tiny expect a letterboxed square input (aspect-preserving resize, pad the
short side) normalized to [0,1], RGB, NCHW. This reproduces that so PTQ calibration
sees realistic activation distributions (not white noise) and so the mAP session can
reuse the exact preprocessing. Needs Pillow + a reachable image source (no torch/cv2).
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np

# A handful of genuine COCO val2017 image IDs (12-digit). Unreachable/404 ones are
# skipped at fetch time, so the list only needs to be mostly-valid.
COCO_VAL_IDS = [
    39769, 139, 285, 632, 724, 776, 785, 802, 872, 885,
    1000, 1268, 1296, 1353, 1425, 1490, 1503, 1532, 1584, 1675,
    2149, 2153, 2157, 2261, 2299, 2431, 2473, 2532, 2587, 2685,
    3156, 3255, 3553, 3661, 3845, 4134, 4395, 4495, 4765, 5037,
]
COCO_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"


def letterbox(img_rgb: np.ndarray, size: int = 416, pad: int = 128) -> np.ndarray:
    """Aspect-preserving resize of an HxWx3 uint8 RGB image into size×size, padding the
    short side with `pad`. Returns float32 NCHW in [0,1]."""
    from PIL import Image
    h, w = img_rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR))
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    chw = canvas.astype(np.float32).transpose(2, 0, 1) / 255.0
    return chw[None]                                   # (1,3,size,size)


def load_image(path: str, size: int = 416) -> np.ndarray:
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"))
    return letterbox(img, size)


def fetch_coco_val(dest: str, n: int = 24, ids=None) -> list:
    """Download up to `n` COCO val2017 JPEGs into `dest`; return local paths. Skips
    images already cached and any that fail to download."""
    os.makedirs(dest, exist_ok=True)
    ids = ids or COCO_VAL_IDS
    paths = []
    for i in ids:
        if len(paths) >= n:
            break
        p = os.path.join(dest, f"{i:012d}.jpg")
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            try:
                urllib.request.urlretrieve(COCO_URL.format(i), p)
            except Exception:
                continue
        paths.append(p)
    return paths


def load_batch(paths, size: int = 416) -> list:
    """List of (1,3,size,size) float32 tensors for calibration/eval."""
    out = []
    for p in paths:
        try:
            out.append(load_image(p, size))
        except Exception:
            continue
    return out
