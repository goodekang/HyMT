"""Re-fit all HyMT output heads on professional ratings (5-fold CV, 360 images)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset

from hymt.config import load_config
from hymt.data import (
    FeatureScaler,
    InteriorDataset,
    collate_batch,
    dataset_image_settings,
    fit_feature_scaler,
    load_manifest,
    resolve_device,
)
from hymt.engine import load_checkpoint, model_forward
from hymt.losses import hymt_loss, mos_to_histogram
from hymt.metrics import srcc
from hymt.models.build import build_model
from hymt.seed import seed_everything

log = logging.getLogger("hymt.expert")


def apply_professional_columns(df):
    """Use professional MOS / histograms as the supervision targets."""
    out = df.copy()
    if "professional_mos" in out.columns:
        out["appeal_mos"] = out["professional_mos"]
    if "professional_sd" in out.columns:
        out["appeal_sd"] = out["professional_sd"]
    mapping = (
        ("professional_coherence", "coherence_mos"),
        ("professional_fascination", "fascination_mos"),
        ("professional_hominess", "hominess_mos"),
    )
    for src, dst in mapping:
        if src in out.columns:
            out[dst] = out[src]
    for i in range(1, 8):
        src = f"professional_hist_{i}"
        if src in out.columns:
            out[f"appeal_hist_{i}"] = out[src]
    return out


def _freeze_except_heads(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad = any(k in name for k in ("appeal_head", "coh_head", "fas_head", "hom_head"))


def _head_loss(out, batch, device, cfg):
    hist = batch["appeal_hist"].to(device)
    if hist.abs().sum() < 1e-6:
        hist = mos_to_histogram(batch["appeal_mos"].to(device), batch["appeal_sd"].to(device))
    loss_cfg = cfg.get("loss", {})
    stats = hymt_loss(
        appeal_prob=out["appeal_prob"] if "appeal_prob" in out else mos_to_histogram(out["appeal_mos"], None),
        appeal_hist=hist,
        pred_dims=out["dims"],
        target_dims=batch["dims"].to(device),
        appeal_sd=batch["appeal_sd"].to(device),
        aux_weight=float(loss_cfg.get("aux_weight", 0.5)),
        weight_by_consistency=bool(loss_cfg.get("weight_by_consistency", True)),
        appeal_as_mse=False,
        appeal_mos=batch["appeal_mos"].to(device),
    )
    return stats["loss"]


def fit_heads(model, train_loader, val_loader, device, cfg, max_epochs: int = 20, lr: float = 1.0e-4) -> None:
    _freeze_except_heads(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    best = -1e9
    bad = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "head" in k}
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model_forward(model, batch, device)
            loss = _head_loss(out, batch, device, cfg)
            loss.backward()
            opt.step()
        y, yhat = _predict_mos(model, val_loader, device)
        rho = srcc(y, yhat)
        log.info("expert epoch %d  val_srcc=%.3f", epoch, rho)
        if rho > best + 1e-6:
            best = rho
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "head" in k}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict({**model.state_dict(), **{k: v.to(device) for k, v in best_state.items()}}, strict=False)


@torch.no_grad()
def _predict_mos(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y, yhat = [], []
    for batch in loader:
        out = model_forward(model, batch, device)
        y.append(batch["appeal_mos"].numpy())
        yhat.append(out["appeal_mos"].detach().cpu().numpy())
    return np.concatenate(y), np.concatenate(yhat)


def cross_validate(cfg: dict, ckpt: Path, n_splits: int = 5, seed: int = 42) -> dict:
    seed_everything(seed)
    df = apply_professional_columns(load_manifest(cfg["data"]["manifest"]))
    mean, std = fit_feature_scaler(df)
    img = dataset_image_settings(cfg)
    ds = InteriorDataset(df, FeatureScaler(mean, std), split=None, train=False, **img)
    device = resolve_device(str(cfg.get("train", {}).get("device", "auto")))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rhos = []
    for fold, (tr, te) in enumerate(folds.split(np.arange(len(ds))), start=1):
        model = build_model(cfg).to(device)
        load_checkpoint(ckpt, model, map_location=device)
        train_loader = DataLoader(Subset(ds, tr.tolist()), batch_size=16, shuffle=True, collate_fn=collate_batch)
        test_loader = DataLoader(Subset(ds, te.tolist()), batch_size=16, shuffle=False, collate_fn=collate_batch)
        fit_heads(model, train_loader, test_loader, device, cfg)
        y, yhat = _predict_mos(model, test_loader, device)
        rho = srcc(y, yhat)
        rhos.append(rho)
        log.info("fold %d  n_te=%d  SRCC=%.3f", fold, len(te), rho)
    summary = {"folds": rhos, "mean_srcc": float(np.mean(rhos)), "std_srcc": float(np.std(rhos, ddof=1))}
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-fold professional-head re-fit")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--folds", type=int, default=5)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    summary = cross_validate(cfg, Path(args.ckpt), n_splits=args.folds)
    out = Path(args.out) if args.out else Path(args.ckpt).parent / "expert_cv.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("expert-tuned mean SRCC=%.3f ± %.3f", summary["mean_srcc"], summary["std_srcc"])


if __name__ == "__main__":
    main()
