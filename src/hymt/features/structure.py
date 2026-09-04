"""PHOG structure family (Redies et al., 2012) plus symmetry and perspective."""

from __future__ import annotations

import cv2
import numpy as np

from hymt.features.imageops import canny_edges, gray


def edge_density(bgr: np.ndarray) -> float:
    return float((canny_edges(bgr) > 0).mean())


def _hog_cells(g: np.ndarray, n_orient: int = 8, cell: int = 16) -> np.ndarray:
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    h, w = g.shape
    gh, gw = h // cell, w // cell
    if gh < 2 or gw < 2:
        return np.zeros((1, 1, n_orient), dtype=np.float32)
    hist = np.zeros((gh, gw, n_orient), dtype=np.float32)
    bin_w = 180.0 / n_orient
    for i in range(gh):
        for j in range(gw):
            m = mag[i * cell : (i + 1) * cell, j * cell : (j + 1) * cell].ravel()
            a = ang[i * cell : (i + 1) * cell, j * cell : (j + 1) * cell].ravel()
            b = np.clip((a / bin_w).astype(np.int32), 0, n_orient - 1)
            hist[i, j] = np.bincount(b, weights=m, minlength=n_orient)
    norms = np.linalg.norm(hist, axis=-1, keepdims=True) + 1e-6
    return hist / norms


def phog_self_similarity(bgr: np.ndarray) -> float:
    """Mean cosine similarity of HOG cells to the image-level orientation histogram."""
    g = gray(bgr)
    cells = _hog_cells(g)
    global_h = cells.mean(axis=(0, 1))
    global_h = global_h / (np.linalg.norm(global_h) + 1e-6)
    sims = (cells * global_h).sum(axis=-1)
    return float(sims.mean())


def anisotropy(bgr: np.ndarray) -> float:
    """1 - normalised entropy of the global edge-orientation histogram."""
    cells = _hog_cells(gray(bgr))
    hist = cells.sum(axis=(0, 1))
    p = hist / (hist.sum() + 1e-8)
    p = p[p > 0]
    ent = float(-(p * np.log(p)).sum() / np.log(len(hist)))
    return float(1.0 - ent)


def vertical_symmetry(bgr: np.ndarray) -> float:
    g = gray(bgr).astype(np.float32)
    mirrored = g[:, ::-1]
    g = (g - g.mean()) / (g.std() + 1e-6)
    mirrored = (mirrored - mirrored.mean()) / (mirrored.std() + 1e-6)
    return float(np.clip((g * mirrored).mean(), -1.0, 1.0))


def vanishing_line_regularity(bgr: np.ndarray) -> float:
    """Share of LSD segments consistent with the two dominant vanishing points."""
    g = gray(bgr)
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(g)[0]
    except cv2.error:
        lines = None
    if lines is None or len(lines) < 6:
        return 0.0
    segs = lines.reshape(-1, 4)
    angles = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0]))
    angles = (angles + 180.0) % 180.0
    # Two dominant orientation modes via a coarse histogram.
    hist, edges = np.histogram(angles, bins=18, range=(0, 180))
    top = np.argsort(hist)[-2:]
    centres = 0.5 * (edges[top] + edges[top + 1])
    d0 = np.minimum(np.abs(angles - centres[0]), 180 - np.abs(angles - centres[0]))
    d1 = np.minimum(np.abs(angles - centres[1]), 180 - np.abs(angles - centres[1]))
    consistent = (np.minimum(d0, d1) < 12.0).mean()
    return float(consistent)


def rule_of_thirds_saliency(bgr: np.ndarray) -> float:
    """Share of spectral-residual saliency mass inside a band around the thirds."""
    g = gray(bgr).astype(np.float32)
    h, w = g.shape
    logamp = np.log(np.abs(np.fft.fft2(g)) + 1e-6)
    kernel = np.ones((3, 3), np.float32) / 9.0
    spectral = logamp - cv2.filter2D(logamp, -1, kernel)
    sal = np.abs(np.fft.ifft2(np.exp(spectral + 1j * np.angle(np.fft.fft2(g))))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 3)
    sal = sal / (sal.sum() + 1e-8)
    band = np.zeros_like(sal, dtype=bool)
    for frac in (1 / 3, 2 / 3):
        y = int(round(frac * h))
        x = int(round(frac * w))
        band[max(0, y - h // 20) : min(h, y + h // 20), :] = True
        band[:, max(0, x - w // 20) : min(w, x + w // 20)] = True
    return float(sal[band].sum())


def fractal_dimension(bgr: np.ndarray) -> float:
    """Box-counting dimension of the Canny edge map."""
    edges = (canny_edges(bgr) > 0).astype(np.uint8)
    h, w = edges.shape
    n = 1 << int(np.floor(np.log2(min(h, w))))
    crop = edges[:n, :n]
    sizes = [2, 4, 8, 16, 32]
    counts = []
    logs = []
    for s in sizes:
        if s >= n:
            continue
        grid = crop.reshape(n // s, s, n // s, s).max(axis=(1, 3))
        c = float((grid > 0).sum())
        if c <= 0:
            continue
        counts.append(np.log(c))
        logs.append(np.log(1.0 / s))
    if len(counts) < 3:
        return 1.0
    slope, _ = np.polyfit(logs, counts, 1)
    return float(np.clip(slope, 1.0, 2.0))


def structure_descriptors(bgr: np.ndarray) -> dict[str, float]:
    return {
        "phog_self_similarity": phog_self_similarity(bgr),
        "edge_density": edge_density(bgr),
        "vertical_symmetry": vertical_symmetry(bgr),
        "anisotropy": anisotropy(bgr),
        "vanishing_line_regularity": vanishing_line_regularity(bgr),
        "rule_of_thirds_saliency": rule_of_thirds_saliency(bgr),
        "fractal_dimension": fractal_dimension(bgr),
    }
