"""Image-level MOS, rater screening and reliability from anonymised ratings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hymt.constants import (
    LAY_BALANCED_K,
    LAY_MEDIAN_RATERS,
    PROFESSIONAL_BALANCED_K,
    PROFESSIONAL_MEDIAN_RATERS,
    RATER_LOO_CORR_MIN,
)
from hymt.metrics import icc_2_1, icc_2_k_from_single, split_half_reliability, srcc


RATER_COLS = ("rater_id", "image_id", "appeal", "coherence", "fascination", "hominess")


def screen_raters(ratings: pd.DataFrame, min_corr: float = RATER_LOO_CORR_MIN) -> pd.DataFrame:
    """Drop raters whose correlation with the leave-one-out image mean is < 0.1."""
    keep = []
    for rater, sub in ratings.groupby("rater_id"):
        others = ratings[ratings["rater_id"] != rater]
        loo = others.groupby("image_id")["appeal"].mean()
        merged = sub.merge(loo.rename("loo"), on="image_id", how="inner")
        if len(merged) < 8:
            keep.append(rater)
            continue
        rho = srcc(merged["appeal"], merged["loo"])
        if np.isfinite(rho) and rho >= min_corr:
            keep.append(rater)
    return ratings[ratings["rater_id"].isin(keep)].copy()


def image_mos(ratings: pd.DataFrame) -> pd.DataFrame:
    def _hist(s: pd.Series) -> list[float]:
        counts = np.bincount(np.clip(np.round(s).astype(int), 1, 7), minlength=8)[1:8]
        return (counts / counts.sum()).tolist()

    rows = []
    for image_id, sub in ratings.groupby("image_id"):
        hist = _hist(sub["appeal"])
        rec = {
            "image_id": image_id,
            "appeal_mos": float(sub["appeal"].mean()),
            "appeal_sd": float(sub["appeal"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "appeal_n": int(len(sub)),
            "coherence_mos": float(sub["coherence"].mean()),
            "fascination_mos": float(sub["fascination"].mean()),
            "hominess_mos": float(sub["hominess"].mean()),
        }
        for i, v in enumerate(hist, start=1):
            rec[f"appeal_hist_{i}"] = v
        rows.append(rec)
    return pd.DataFrame(rows)


def balanced_icc(
    ratings: pd.DataFrame,
    k: int = LAY_BALANCED_K,
    k_mean: int = LAY_MEDIAN_RATERS,
    seed: int = 0,
) -> dict[str, float]:
    """ICC(2,1) on a balanced k-rating sub-design, then ICC(2,k) at the cohort median.

    Methods: k=15 (lay), k=12 (professional); Spearman–Brown to median raters
    (21 lay, 14 professional).
    """
    rng = np.random.default_rng(seed)
    images = []
    for _, sub in ratings.groupby("image_id"):
        vals = sub["appeal"].to_numpy(dtype=np.float64)
        if vals.size < k:
            continue
        rng.shuffle(vals)
        images.append(vals[:k])
    if len(images) < 20:
        return {"icc21": float("nan"), "icck": float("nan"), "n_images": float(len(images))}
    design = np.stack(images, axis=0)
    icc21 = icc_2_1(design)
    return {
        "icc21": icc21,
        "icck": icc_2_k_from_single(icc21, k_mean),
        "n_images": float(design.shape[0]),
        "k_balanced": float(k),
        "k_mean": float(k_mean),
    }


def reliability_report(ratings: pd.DataFrame, cohort: str = "lay") -> dict[str, float]:
    screened = screen_raters(ratings)
    tables = []
    for _, sub in screened.groupby("image_id"):
        tables.append(sub["appeal"].to_numpy(dtype=np.float64))
    width = max((t.size for t in tables), default=0)
    mat = np.full((len(tables), width), np.nan)
    for i, t in enumerate(tables):
        mat[i, : t.size] = t
    sh = split_half_reliability(mat)
    if cohort == "professional":
        icc = balanced_icc(screened, k=PROFESSIONAL_BALANCED_K, k_mean=PROFESSIONAL_MEDIAN_RATERS)
    else:
        icc = balanced_icc(screened, k=LAY_BALANCED_K, k_mean=LAY_MEDIAN_RATERS)
    return {**sh, **icc, "n_ratings": float(len(screened)), "n_images": float(mat.shape[0])}
