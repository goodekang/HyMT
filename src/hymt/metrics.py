"""SRCC / PLCC / RMSE, ICC, split-half reliability, bootstrap, Wilson, kappa."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _finite_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def srcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = _finite_pair(y_true, y_pred)
    if a.size < 3:
        return float("nan")
    rho, _ = stats.spearmanr(a, b)
    return float(rho)


def plcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = _finite_pair(y_true, y_pred)
    if a.size < 3:
        return float("nan")
    r, _ = stats.pearsonr(a, b)
    return float(r)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = _finite_pair(y_true, y_pred)
    if a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = _finite_pair(y_true, y_pred)
    if a.size == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def fisher_ci(r: float, n: int, z: float = 1.96) -> tuple[float, float]:
    r = float(np.clip(r, -0.999999, 0.999999))
    if n <= 3:
        return float("nan"), float("nan")
    zr = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    return float(np.tanh(zr - z * se)), float(np.tanh(zr + z * se))


@dataclass
class ScoreSummary:
    srcc: float
    plcc: float
    rmse: float
    mae: float
    n: int
    srcc_lo: float
    srcc_hi: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "srcc": self.srcc,
            "plcc": self.plcc,
            "rmse": self.rmse,
            "mae": self.mae,
            "n": self.n,
            "srcc_lo": self.srcc_lo,
            "srcc_hi": self.srcc_hi,
        }


def summarise(y_true: np.ndarray, y_pred: np.ndarray) -> ScoreSummary:
    a, b = _finite_pair(y_true, y_pred)
    r = srcc(a, b)
    lo, hi = fisher_ci(r, a.size)
    return ScoreSummary(
        srcc=r,
        plcc=plcc(a, b),
        rmse=rmse(a, b),
        mae=mae(a, b),
        n=int(a.size),
        srcc_lo=lo,
        srcc_hi=hi,
    )


def paired_bootstrap_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    metric=srcc,
) -> dict[str, float]:
    """Paired bootstrap of metric(a) - metric(b) on the same images."""
    y_true, pred_a = _finite_pair(y_true, pred_a)
    _, pred_b = _finite_pair(y_true, pred_b)
    n = y_true.size
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
    deltas = deltas[np.isfinite(deltas)]
    p = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {
        "delta": float(metric(y_true, pred_a) - metric(y_true, pred_b)),
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "p": float(min(1.0, p)),
        "n_boot": float(n_boot),
    }


def spearman_brown(r_half: float, k: float = 2.0) -> float:
    return float((k * r_half) / (1.0 + (k - 1.0) * r_half))


def split_half_reliability(
    rating_matrix: np.ndarray,
    n_rep: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """rating_matrix: (n_images, n_raters) with NaN for missing ratings.

    Raters of each image are split at random; Spearman of the two half-means
    is averaged over ``n_rep`` draws and Spearman–Brown corrected.
    """
    rng = np.random.default_rng(seed)
    n_img, _ = rating_matrix.shape
    rhos = []
    for _ in range(n_rep):
        half_a = np.full(n_img, np.nan)
        half_b = np.full(n_img, np.nan)
        for i in range(n_img):
            vals = rating_matrix[i]
            vals = vals[np.isfinite(vals)]
            if vals.size < 4:
                continue
            rng.shuffle(vals)
            mid = vals.size // 2
            half_a[i] = vals[:mid].mean()
            half_b[i] = vals[mid : 2 * mid].mean()
        mask = np.isfinite(half_a) & np.isfinite(half_b)
        if mask.sum() < 10:
            continue
        rho, _ = stats.spearmanr(half_a[mask], half_b[mask])
        if np.isfinite(rho):
            rhos.append(rho)
    mean_half = float(np.mean(rhos)) if rhos else float("nan")
    return {"split_half": mean_half, "spearman_brown": spearman_brown(mean_half)}


def icc_2_1(design: np.ndarray) -> float:
    """Two-way random-effects ICC for a single rating (Koo & Li, 2016).

    ``design`` is a balanced (n_images, k) array.
    """
    x = np.asarray(design, dtype=np.float64)
    n, k = x.shape
    mean_img = x.mean(axis=1, keepdims=True)
    mean_rat = x.mean(axis=0, keepdims=True)
    grand = x.mean()
    msr = k * ((mean_img - grand) ** 2).sum() / (n - 1)
    msc = n * ((mean_rat - grand) ** 2).sum() / (k - 1)
    residual = x - mean_img - mean_rat + grand
    mse = (residual ** 2).sum() / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom)


def icc_2_k_from_single(icc21: float, k: float) -> float:
    return spearman_brown(icc21, k=k)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = (z / den) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(centre - half), float(centre + half)


def cohen_kappa_2x2(n: int, human_pos: int, model_pos: int, agree: int) -> float:
    po = agree / n
    pe = (human_pos / n) * (model_pos / n) + (1 - human_pos / n) * (1 - model_pos / n)
    if abs(1 - pe) < 1e-12:
        return float("nan")
    return float((po - pe) / (1 - pe))


def distribution_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    return -(p * np.log(p)).sum(axis=-1)
