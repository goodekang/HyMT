"""Shared colour-space helpers used by every descriptor family."""

from __future__ import annotations

import cv2
import numpy as np


def resize_long_side(bgr: np.ndarray, long_side: int = 512) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max(h, w) == long_side:
        return bgr
    scale = long_side / float(max(h, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(bgr, (nw, nh), interpolation=interp)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def luminance(bgr: np.ndarray) -> np.ndarray:
    return to_lab(bgr)[..., 0]


def to_hsv(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def canny_edges(bgr: np.ndarray, t1: int = 100, t2: int = 200) -> np.ndarray:
    return cv2.Canny(gray(bgr), t1, t2)
