"""Content family: feature congestion, SAM object count, greenery, text."""

from __future__ import annotations

import cv2
import numpy as np

from hymt.constants import SAM_MIN_MASK_FRAC
from hymt.features.imageops import gray, to_lab
from hymt.features.segment import ADE20K_GREEN, SceneMasks, try_yolo_objects


def visual_clutter(bgr: np.ndarray) -> float:
    """Rosenholtz-style feature congestion (local contrast of colour and orientation)."""
    lab = to_lab(bgr)
    g = gray(bgr).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ori = np.sqrt(gx * gx + gy * gy)
    maps = [lab[..., 0], lab[..., 1], lab[..., 2], ori]
    scores = []
    for ch in maps:
        ch = ch.astype(np.float32)
        mu = cv2.GaussianBlur(ch, (0, 0), 6)
        var = cv2.GaussianBlur(ch * ch, (0, 0), 6) - mu * mu
        scores.append(np.sqrt(np.clip(var, 0, None)))
    cong = np.mean(scores, axis=0)
    return float(cong.mean() / (np.median(cong) + 1e-6))


def object_count(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    if scene is not None and scene.sam_masks:
        n = sum(1 for a in scene.sam_areas if a >= SAM_MIN_MASK_FRAC)
        return float(n)
    n_yolo, _, _ = try_yolo_objects(bgr)
    if n_yolo > 0:
        return float(n_yolo)
    # Contour fallback when neither SAM nor YOLO is available.
    edges = cv2.Canny(gray(bgr), 80, 160)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = bgr.shape[0] * bgr.shape[1]
    keep = [c for c in contours if cv2.contourArea(c) >= SAM_MIN_MASK_FRAC * area]
    return float(len(keep))


def greenery_fraction(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    if scene is not None:
        mask = scene.class_mask(ADE20K_GREEN)
        if mask is not None:
            return float(mask.mean())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 40) & (hsv[..., 2] > 30)
    return float(green.mean())


def text_signage(bgr: np.ndarray) -> float:
    """Off-the-shelf EAST / MSER stand-in: high-frequency high-contrast blobs."""
    try:
        import pytesseract
        from PIL import Image

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(Image.fromarray(rgb), output_type=pytesseract.Output.DICT)
        conf = [int(c) for c in data.get("conf", []) if str(c).isdigit() and int(c) > 60]
        return float(len(conf) > 0)
    except Exception:
        pass
    g = gray(bgr)
    mser = cv2.MSER_create(delta=5, min_area=30, max_area=max(200, g.size // 30))
    regions, _ = mser.detectRegions(g)
    if not regions:
        return 0.0
    # Text-like: many small, elongated, horizontally aligned boxes.
    boxes = [cv2.boundingRect(r) for r in regions]
    aspect = np.array([w / max(h, 1) for x, y, w, h in boxes], dtype=np.float32)
    textish = ((aspect > 1.2) & (aspect < 8.0)).mean()
    return float(np.clip(textish * min(len(boxes), 80) / 80.0, 0.0, 1.0))


def content_descriptors(bgr: np.ndarray, scene: SceneMasks | None = None) -> dict[str, float]:
    return {
        "visual_clutter": visual_clutter(bgr),
        "object_count": object_count(bgr, scene),
        "greenery_fraction": greenery_fraction(bgr, scene),
        "text_signage": text_signage(bgr),
    }
