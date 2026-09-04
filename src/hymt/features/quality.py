"""Quality family: Laplacian blur, compression / noise, native resolution."""

from __future__ import annotations

import cv2
import numpy as np

from hymt.features.imageops import gray


def blur_defocus(bgr: np.ndarray) -> float:
    """Variance of the Laplacian; inverted so larger values mean more blur."""
    g = gray(bgr)
    var = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return float(1.0 / (1.0 + var / 80.0))


def compression_noise(bgr: np.ndarray) -> float:
    """High-frequency residual after a mild JPEG round-trip, plus local noise."""
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
    if not ok:
        return 0.0
    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    residual = np.abs(bgr.astype(np.float32) - recompressed.astype(np.float32))
    jpeg = float(residual.mean() / 255.0)
    g = gray(bgr).astype(np.float32)
    noise = g - cv2.GaussianBlur(g, (0, 0), 1.2)
    return float(0.6 * jpeg + 0.4 * (noise.std() / 255.0))


def image_resolution(native_hw: tuple[int, int]) -> float:
    h, w = native_hw
    return float(np.sqrt(h * w) / 1024.0)


def quality_descriptors(bgr: np.ndarray, native_hw: tuple[int, int]) -> dict[str, float]:
    return {
        "blur_defocus": blur_defocus(bgr),
        "compression_noise": compression_noise(bgr),
        "image_resolution": image_resolution(native_hw),
    }
