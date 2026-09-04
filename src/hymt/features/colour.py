"""Colour family: O'Donovan-style harmony, hue entropy, palette, warm–cool."""

from __future__ import annotations

import cv2
import numpy as np

from hymt.features.imageops import to_hsv


def _dominant_palette(bgr: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """k-means in CIELAB; returns (k, 3) Lab centres and pixel shares."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if lab.shape[0] > 20000:
        rng = np.random.default_rng(0)
        lab = lab[rng.choice(lab.shape[0], 20000, replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    shares = counts / counts.sum()
    order = np.argsort(-shares)
    return centers[order], shares[order]


def colour_harmony(bgr: np.ndarray) -> float:
    """Compatibility of the five-colour dominant palette.

    O'Donovan et al. (2011) score a theme by hue spacing, saturation range and
    value contrast. Without their LASSO weights we use the published geometric
    features that dominate that model: pairwise hue-template fit, chroma
    spread and a penalty for clashing high-chroma complements.
    """
    centers, shares = _dominant_palette(bgr, k=5)
    # OpenCV Lab: L in [0, 255], a/b in [0, 255] centred at 128.
    L = centers[:, 0] * (100.0 / 255.0)
    a = centers[:, 1] - 128.0
    b = centers[:, 2] - 128.0
    C = np.sqrt(a * a + b * b)
    hue = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0
    # Hue templates (analogous ±30, complementary 180, triad 120).
    diffs = []
    for i in range(len(hue)):
        for j in range(i + 1, len(hue)):
            d = min(abs(hue[i] - hue[j]), 360.0 - abs(hue[i] - hue[j]))
            diffs.append(d)
    diffs = np.asarray(diffs, dtype=np.float64)
    analog = np.exp(-0.5 * ((diffs - 30.0) / 18.0) ** 2).max()
    complement = np.exp(-0.5 * ((diffs - 180.0) / 22.0) ** 2).max()
    triad = np.exp(-0.5 * ((diffs - 120.0) / 20.0) ** 2).max()
    template = max(analog, 0.85 * complement, 0.75 * triad)
    chroma_pen = float(np.clip(C.std() / 25.0, 0.0, 1.5))
    value_spread = float(np.clip(L.std() / 18.0, 0.0, 1.2))
    clash = 0.0
    for i in range(len(hue)):
        for j in range(i + 1, len(hue)):
            d = min(abs(hue[i] - hue[j]), 360.0 - abs(hue[i] - hue[j]))
            if 70 < d < 110 and C[i] > 20 and C[j] > 20:
                clash += shares[i] * shares[j]
    score = 0.55 * template + 0.25 * (1.0 - 0.4 * chroma_pen) + 0.20 * np.tanh(value_spread)
    score -= 0.35 * clash
    return float(np.clip(score, 0.0, 1.0))


def hue_entropy(bgr: np.ndarray, n_bins: int = 36) -> float:
    hsv = to_hsv(bgr)
    sat_mask = hsv[..., 1] > 40
    if sat_mask.sum() < 50:
        return 0.0
    hist, _ = np.histogram(hsv[..., 0][sat_mask], bins=n_bins, range=(0, 180))
    p = hist.astype(np.float64)
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def distinct_dominant_colours(bgr: np.ndarray, cover: float = 0.90, max_k: int = 8) -> float:
    """Smallest k such that k-means colours cover ``cover`` of the pixels."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if lab.shape[0] > 15000:
        rng = np.random.default_rng(1)
        lab = lab[rng.choice(lab.shape[0], 15000, replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.6)
    _, labels, _ = cv2.kmeans(lab, max_k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.sort(np.bincount(labels.ravel(), minlength=max_k).astype(np.float64))[::-1]
    shares = shares / shares.sum()
    csum = np.cumsum(shares)
    k = int(np.searchsorted(csum, cover) + 1)
    return float(max(1, min(max_k, k)))


def warm_cool_balance(bgr: np.ndarray) -> float:
    """Signed share of warm hues (red–yellow) minus cool hues (cyan–blue)."""
    hsv = to_hsv(bgr)
    sat = hsv[..., 1] > 35
    hue = hsv[..., 0][sat].astype(np.float64)  # OpenCV: 0..180
    if hue.size < 40:
        return 0.0
    warm = ((hue < 30) | (hue > 150)).mean()
    cool = ((hue > 75) & (hue < 135)).mean()
    return float(warm - cool)


def mean_saturation(bgr: np.ndarray) -> float:
    hsv = to_hsv(bgr)
    return float(hsv[..., 1].astype(np.float32).mean() / 255.0)


def colourfulness(bgr: np.ndarray) -> float:
    """Hasler & Süsstrunk colourfulness index."""
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def colour_descriptors(bgr: np.ndarray) -> dict[str, float]:
    return {
        "colour_harmony": colour_harmony(bgr),
        "hue_entropy": hue_entropy(bgr),
        "distinct_dominant_colours": distinct_dominant_colours(bgr),
        "warm_cool_balance": warm_cool_balance(bgr),
        "mean_saturation": mean_saturation(bgr),
        "colourfulness": colourfulness(bgr),
    }
