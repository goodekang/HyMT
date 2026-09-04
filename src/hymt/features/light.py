"""Light family: natural-light fraction, mean L*, wall lightness, RMS contrast."""

from __future__ import annotations

import cv2
import numpy as np

from hymt.features.imageops import gray, luminance
from hymt.features.segment import ADE20K_WALL, ADE20K_WINDOW, SceneMasks


def mean_luminance(bgr: np.ndarray) -> float:
    return float(luminance(bgr).mean())


def rms_contrast(bgr: np.ndarray) -> float:
    g = gray(bgr).astype(np.float32) / 255.0
    return float(g.std())


def wall_lightness(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    L = luminance(bgr)
    if scene is not None:
        wall = scene.class_mask(ADE20K_WALL)
        if wall is not None and wall.sum() > 100:
            return float(np.median(L[wall]))
    # Fallback: mid-height, low-saturation, mid-value vertical bands.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = L.shape
    band = np.zeros_like(L, dtype=bool)
    band[h // 5 : 4 * h // 5, : w // 8] = True
    band[h // 5 : 4 * h // 5, 7 * w // 8 :] = True
    sat = hsv[..., 1] < 60
    cand = band & sat
    if cand.sum() < 80:
        cand = sat
    if cand.sum() < 40:
        return float(np.median(L))
    return float(np.median(L[cand]))


def natural_light_fraction(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    """SAM+CLIP glazing masks, else ADE windows, plus adjoining L* > 92 regions."""
    L = luminance(bgr)
    win = None
    if scene is not None and scene.window_mask is not None and scene.window_mask.any():
        win = scene.window_mask.astype(bool)
    elif scene is not None:
        win = scene.class_mask(ADE20K_WINDOW)
    if win is None or not win.any():
        # Bright, cool, high-position blobs as a geometric stand-in for glazing.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = L.shape
        top = np.zeros_like(L, dtype=bool)
        top[: h // 2] = True
        win = top & (L > 88) & (hsv[..., 1] < 70)
    bright = (L > 92).astype(np.uint8)
    if win.any() and bright.any():
        _, cc = cv2.connectedComponents(bright)
        touch = set(np.unique(cc[cv2.dilate(win.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0]))
        touch.discard(0)
        win = win | np.isin(cc, list(touch))
    return float(win.mean())


def light_descriptors(bgr: np.ndarray, scene: SceneMasks | None = None) -> dict[str, float]:
    return {
        "natural_light_fraction": natural_light_fraction(bgr, scene),
        "mean_luminance": mean_luminance(bgr),
        "wall_lightness": wall_lightness(bgr, scene),
        "rms_contrast": rms_contrast(bgr),
    }
