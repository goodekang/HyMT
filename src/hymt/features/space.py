"""Space family: ceiling / floor visibility and native aspect ratio."""

from __future__ import annotations

import numpy as np

from hymt.features.imageops import luminance
from hymt.features.segment import ADE20K_CEIL, ADE20K_FLOOR, SceneMasks


def _top_bottom_fallback(bgr: np.ndarray, top: bool) -> float:
    L = luminance(bgr)
    h, w = L.shape
    band = L[: h // 5] if top else L[4 * h // 5 :]
    # Ceilings tend to be brighter and more uniform than floors.
    if top:
        return float(((band > np.median(L)) & (band.std() < L.std() + 1e-6)).mean() * (band.size / L.size) * (h / 5) / h * 5)
    return float((band < np.percentile(L, 55)).mean() * 0.2)


def ceiling_visibility(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    if scene is not None:
        mask = scene.class_mask(ADE20K_CEIL)
        if mask is not None:
            return float(mask.mean())
    L = luminance(bgr)
    h, _ = L.shape
    top = L[: h // 5]
    return float((top > np.quantile(L, 0.65)).mean() * (top.size / L.size))


def floor_visibility(bgr: np.ndarray, scene: SceneMasks | None = None) -> float:
    if scene is not None:
        mask = scene.class_mask(ADE20K_FLOOR)
        if mask is not None:
            return float(mask.mean())
    L = luminance(bgr)
    h, _ = L.shape
    bot = L[4 * h // 5 :]
    return float((bot < np.quantile(L, 0.55)).mean() * (bot.size / L.size))


def aspect_ratio(bgr: np.ndarray, native_hw: tuple[int, int] | None = None) -> float:
    if native_hw is not None:
        h, w = native_hw
    else:
        h, w = bgr.shape[:2]
    return float(w / max(h, 1))


def space_descriptors(
    bgr: np.ndarray,
    scene: SceneMasks | None = None,
    native_hw: tuple[int, int] | None = None,
) -> dict[str, float]:
    return {
        "ceiling_visibility": ceiling_visibility(bgr, scene),
        "floor_visibility": floor_visibility(bgr, scene),
        "aspect_ratio": aspect_ratio(bgr, native_hw),
    }
