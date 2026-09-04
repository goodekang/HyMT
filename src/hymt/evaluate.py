"""Hold-out and external evaluation: SRCC / PLCC / RMSE, rooms, dimensions."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from hymt.config import load_config
from hymt.constants import ROOM_TYPES
from hymt.data import (
    FeatureScaler,
    InteriorDataset,
    collate_batch,
    dataset_image_settings,
    fit_feature_scaler,
    load_manifest,
    resolve_device,
)
from hymt.engine import load_checkpoint, predict_loader
from hymt.metrics import distribution_entropy, paired_bootstrap_delta, summarise
from hymt.models.baselines import HandcraftedGBM
from hymt.models.build import build_model

log = logging.getLogger("hymt.evaluate")


def _scaler_from_cfg(cfg: dict, df: pd.DataFrame) -> FeatureScaler:
    path = Path(cfg.get("data", {}).get("scaler_path", "data/processed/feature_scaler.json"))
    if path.is_file():
        blob = json.loads(path.read_text(encoding="utf-8"))
        return FeatureScaler(np.asarray(blob["mean"], dtype=np.float32), np.asarray(blob["std"], dtype=np.float32))
    mean, std = fit_feature_scaler(df)
    return FeatureScaler(mean, std)


def _write_predictions(pred: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "image_id": pred["image_id"],
            "room_type": pred["room_type"],
            "y_true": pred["y_true"],
            "y_pred": pred["y_pred"],
            "coherence_true": pred["dims_true"][:, 0],
            "fascination_true": pred["dims_true"][:, 1],
            "hominess_true": pred["dims_true"][:, 2],
            "coherence_pred": pred["dims_pred"][:, 0],
            "fascination_pred": pred["dims_pred"][:, 1],
            "hominess_pred": pred["dims_pred"][:, 2],
            "appeal_sd": pred["appeal_sd"],
        }
    )
    if pred.get("appeal_prob") is not None:
        for k in range(pred["appeal_prob"].shape[1]):
            frame[f"p_bin_{k + 1}"] = pred["appeal_prob"][:, k]
        frame["pred_entropy"] = distribution_entropy(pred["appeal_prob"])
    frame.to_csv(path, index=False)


def _room_table(pred: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for room in ROOM_TYPES:
        mask = pred["room_type"] == room
        if mask.sum() < 8:
            continue
        s = summarise(pred["y_true"][mask], pred["y_pred"][mask])
        rec = s.as_dict()
        rec["room_type"] = room
        rows.append(rec)
    return pd.DataFrame(rows)


def _dimension_table(pred: dict[str, np.ndarray]) -> pd.DataFrame:
    names = ("coherence", "fascination", "hominess")
    rows = []
    for i, name in enumerate(names):
        s = summarise(pred["dims_true"][:, i], pred["dims_pred"][:, i])
        rec = s.as_dict()
        rec["dimension"] = name
        rows.append(rec)
    return pd.DataFrame(rows)


def eval_torch(cfg: dict, ckpt: Path, split: str, out_dir: Path) -> dict:
    df = load_manifest(cfg["data"]["manifest"])
    scaler = _scaler_from_cfg(cfg, df)
    ds = InteriorDataset(df, scaler, split=split, train=False, **dataset_image_settings(cfg))
    loader = DataLoader(
        ds,
        batch_size=int(cfg.get("train", {}).get("batch_size", 32)),
        shuffle=False,
        num_workers=int(cfg.get("train", {}).get("num_workers", 4)),
        collate_fn=collate_batch,
    )
    device = resolve_device(str(cfg.get("train", {}).get("device", "auto")))
    model = build_model(cfg).to(device)
    payload = load_checkpoint(ckpt, model, map_location=device)
    log.info("loaded %s epoch=%s device=%s n=%d", ckpt, payload.get("epoch"), device, len(ds))
    pred = predict_loader(model, loader, device)
    summary = summarise(pred["y_true"], pred["y_pred"]).as_dict()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(pred, out_dir / f"predictions_{split}.csv")
    rooms = _room_table(pred)
    dims = _dimension_table(pred)
    rooms.to_csv(out_dir / f"rooms_{split}.csv", index=False)
    dims.to_csv(out_dir / f"dimensions_{split}.csv", index=False)
    blob = {
        "split": split,
        "checkpoint": str(ckpt),
        "appeal": summary,
        "rooms": rooms.to_dict(orient="records"),
        "dimensions": dims.to_dict(orient="records"),
        "ckpt_epoch": payload.get("epoch"),
        "ckpt_metrics": payload.get("metrics"),
    }
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(blob, indent=2, default=str), encoding="utf-8")
    log.info("appeal SRCC=%.3f PLCC=%.3f RMSE=%.3f n=%d", summary["srcc"], summary["plcc"], summary["rmse"], summary["n"])
    return blob


def eval_gbm(cfg: dict, booster: Path, split: str, out_dir: Path) -> dict:
    df = load_manifest(cfg["data"]["manifest"])
    scaler = _scaler_from_cfg(cfg, df)
    ds = InteriorDataset(df, scaler, split=split, train=False, **dataset_image_settings(cfg))
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_batch)
    from hymt.models.baselines import matrix_from_loader

    x, y, ids = matrix_from_loader(loader)
    model = HandcraftedGBM().load(str(booster))
    yhat = model.predict(x)
    rooms = np.array([ds.df.iloc[i]["room_type"] for i in range(len(ds))])
    pred = {
        "image_id": np.array(ids),
        "room_type": rooms,
        "y_true": y,
        "y_pred": yhat,
        "dims_true": np.stack([ds.df["coherence_mos"], ds.df["fascination_mos"], ds.df["hominess_mos"]], axis=1),
        "dims_pred": np.zeros((len(ds), 3)),
        "appeal_sd": ds.df["appeal_sd"].to_numpy(dtype=np.float64),
        "appeal_prob": None,
    }
    summary = summarise(y, yhat).as_dict()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(pred, out_dir / f"predictions_{split}.csv")
    blob = {"split": split, "appeal": summary, "model": "gbm"}
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(blob, indent=2), encoding="utf-8")
    log.info("GBM SRCC=%.3f n=%d", summary["srcc"], summary["n"])
    return blob


def compare_predictions(path_a: Path, path_b: Path, n_boot: int = 2000) -> dict:
    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)
    merged = a.merge(b, on="image_id", suffixes=("_a", "_b"))
    return paired_bootstrap_delta(merged["y_true_a"], merged["y_pred_a"], merged["y_pred_b"], n_boot=n_boot)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained HyMT / baseline checkpoint")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test", choices=("train", "val", "test", "external"))
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    ckpt = Path(args.ckpt)
    out = Path(args.out) if args.out else ckpt.parent / "eval"
    if ckpt.suffix in {".txt", ".lgb"}:
        eval_gbm(cfg, ckpt, args.split, out)
    else:
        eval_torch(cfg, ckpt, args.split, out)


if __name__ == "__main__":
    main(sys.argv[1:])
