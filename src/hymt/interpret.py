"""Univariate ρ, LightGBM SHAP, partial dependence, and HyMT gate statistics."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from hymt.config import load_config
from hymt.constants import FEATURE_NAMES
from hymt.data import load_manifest
from hymt.models.baselines import GBMConfig, HandcraftedGBM

log = logging.getLogger("hymt.interpret")


def univariate_spearman(df: pd.DataFrame, target: str = "appeal_mos") -> pd.DataFrame:
    rows = []
    y = df[target].to_numpy(dtype=np.float64)
    n = np.isfinite(y).sum()
    for name in FEATURE_NAMES:
        x = df[name].to_numpy(dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        rho, p = stats.spearmanr(x[mask], y[mask])
        rows.append({"feature": name, "rho": float(rho), "p": float(p), "n": int(mask.sum())})
    return pd.DataFrame(rows).sort_values("rho", key=np.abs, ascending=False)


def fit_gbm_on_frame(df: pd.DataFrame, target: str = "appeal_mos") -> HandcraftedGBM:
    train = df[df["split"] == "train"] if "split" in df.columns else df
    x = train[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = train[target].to_numpy(dtype=np.float64)
    return HandcraftedGBM(GBMConfig()).fit(x, y)


def shap_table(model: HandcraftedGBM, df: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    import shap

    sub = df[df["split"] == split] if "split" in df.columns else df
    x = sub[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    explainer = shap.TreeExplainer(model.model)
    values = explainer.shap_values(x)
    mean_abs = np.abs(values).mean(axis=0)
    return pd.DataFrame({"feature": FEATURE_NAMES, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )


def partial_dependence(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature: str,
    grid: int = 45,
    n_bootstrap: int = 30,
    seed: int = 0,
) -> pd.DataFrame:
    """PDP on the test set; bands from 30 bootstrap refits on the training set."""
    rng = np.random.default_rng(seed)
    x_tr = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_tr = train_df["appeal_mos"].to_numpy(dtype=np.float64)
    x_te = test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    j = FEATURE_NAMES.index(feature)
    xs = np.linspace(np.nanpercentile(x_te[:, j], 2), np.nanpercentile(x_te[:, j], 98), grid)
    curves = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(x_tr), len(x_tr))
        booster = HandcraftedGBM(GBMConfig()).fit(x_tr[idx], y_tr[idx])
        vals = []
        for v in xs:
            base = x_te.copy()
            base[:, j] = v
            vals.append(float(booster.predict(base).mean()))
        curves.append(vals)
    arr = np.asarray(curves)
    return pd.DataFrame(
        {
            "feature": feature,
            "x": xs,
            "y": arr.mean(0),
            "lo": np.percentile(arr, 10, axis=0),
            "hi": np.percentile(arr, 90, axis=0),
        }
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Descriptor interpretation (ρ, SHAP, PDP)")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="runs/interpret")
    p.add_argument("--pdp-features", nargs="*", default=["edge_density", "visual_clutter", "natural_light_fraction", "phog_self_similarity"])
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    df = load_manifest(cfg["data"]["manifest"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    uni = univariate_spearman(df)
    uni.to_csv(out / "univariate_spearman.csv", index=False)
    gbm = fit_gbm_on_frame(df)
    shap_table(gbm, df, split="test").to_csv(out / "shap_meanabs.csv", index=False)
    train = df[df["split"] == "train"] if "split" in df.columns else df
    test = df[df["split"] == "test"] if "split" in df.columns else df
    frames = [partial_dependence(train, test, f) for f in args.pdp_features]
    pd.concat(frames, ignore_index=True).to_csv(out / "partial_dependence.csv", index=False)
    log.info("wrote interpretation tables to %s", out)


if __name__ == "__main__":
    main()
