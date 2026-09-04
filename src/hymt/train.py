"""Train HyMT or a supervised baseline from a YAML config."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hymt.config import load_config
from hymt.constants import BATCH_SIZE, DEFAULT_SEEDS
from hymt.data import (
    FeatureScaler,
    InteriorDataset,
    assign_discovery_splits,
    collate_batch,
    dataset_image_settings,
    fit_feature_scaler,
    load_manifest,
    resolve_device,
    subsample_train,
)
from hymt.engine import Trainer, load_checkpoint
from hymt.models.baselines import GBMConfig, HandcraftedGBM, matrix_from_loader
from hymt.models.build import build_model
from hymt.seed import seed_everything

log = logging.getLogger("hymt.train")


def _run_dir(cfg: dict, seed: int) -> Path:
    root = Path(cfg.get("output", {}).get("dir", "runs"))
    name = cfg.get("output", {}).get("name", cfg.get("model", {}).get("name", "hymt"))
    return root / f"{name}_seed{seed}"


def _maybe_scratch(run_dir: Path, overwrite: bool) -> Path:
    if overwrite or not (run_dir / "best.pt").exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    alt = run_dir.parent / f"{run_dir.name}_scratch"
    alt.mkdir(parents=True, exist_ok=True)
    log.info("existing best.pt in %s; writing this run to %s", run_dir, alt)
    return alt


def _dataloaders(cfg: dict, seed: int):
    data_cfg = cfg.get("data", {})
    df = load_manifest(data_cfg["manifest"])
    if bool(data_cfg.get("assign_splits", True)) and set(df["split"].astype(str)) <= {"", "nan"}:
        df = assign_discovery_splits(df, seed=int(data_cfg.get("split_seed", 42)))
    frac = float(data_cfg.get("train_fraction", 1.0))
    if frac < 1.0:
        df = subsample_train(df, frac, seed)
    mean, std = fit_feature_scaler(df)
    scaler = FeatureScaler(mean, std)
    scaler_path = Path(data_cfg.get("scaler_path", "data/processed/feature_scaler.json"))
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    scaler_path.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(), "names": list(mean.shape)}), encoding="utf-8")
    img = dataset_image_settings(cfg)
    train_ds = InteriorDataset(df, scaler, split="train", train=True, **img)
    val_ds = InteriorDataset(df, scaler, split="val", train=False, **img)
    bs = int(cfg.get("train", {}).get("batch_size", BATCH_SIZE))
    nw = int(cfg.get("train", {}).get("num_workers", 4))
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True, collate_fn=collate_batch
    )
    return df, scaler, train_loader, val_loader


def train_gbm(cfg: dict, seed: int, overwrite: bool) -> Path:
    df, scaler, train_loader, val_loader = _dataloaders(cfg, seed)
    x_tr, y_tr, _ = matrix_from_loader(train_loader)
    x_va, y_va, _ = matrix_from_loader(val_loader)
    model = HandcraftedGBM(GBMConfig())
    model.fit(x_tr, y_tr, x_va, y_va)
    run_dir = _maybe_scratch(_run_dir(cfg, seed), overwrite)
    model.save(str(run_dir / "best.txt"))
    (run_dir / "metrics.json").write_text(
        json.dumps({"n_train": int(x_tr.shape[0]), "n_val": int(x_va.shape[0]), "seed": seed}, indent=2),
        encoding="utf-8",
    )
    log.info("wrote LightGBM booster to %s", run_dir / "best.txt")
    return run_dir


def train_one(cfg: dict, seed: int, overwrite: bool, resume: str | None) -> Path:
    seed_everything(seed)
    name = str(cfg.get("model", {}).get("name", "hymt")).lower()
    if name in {"gbm", "handcrafted", "handcrafted_gbm"}:
        return train_gbm(cfg, seed, overwrite)
    df, scaler, train_loader, val_loader = _dataloaders(cfg, seed)
    device = resolve_device(str(cfg.get("train", {}).get("device", "auto")))
    model = build_model(cfg)
    run_dir = _maybe_scratch(_run_dir(cfg, seed), overwrite)
    (run_dir / "config_resolved.json").write_text(
        json.dumps({k: v for k, v in cfg.items() if k != "meta"}, default=str, indent=2),
        encoding="utf-8",
    )
    trainer = Trainer(model, train_loader, val_loader, cfg, device, run_dir)
    if resume:
        payload = load_checkpoint(Path(resume), model, map_location=device)
        log.info("resumed from %s epoch=%s", resume, payload.get("epoch"))
    trainer.fit()
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HyMT / baselines")
    p.add_argument("--config", required=True, help="YAML experiment config")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--all-seeds", action="store_true", help="train DEFAULT_SEEDS in sequence")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    seeds = list(DEFAULT_SEEDS) if args.all_seeds else [int(args.seed or cfg.get("train", {}).get("seed", 42))]
    for seed in seeds:
        log.info("=== seed %s  config %s ===", seed, args.config)
        train_one(cfg, seed, overwrite=args.overwrite, resume=args.resume)


if __name__ == "__main__":
    main(sys.argv[1:])
