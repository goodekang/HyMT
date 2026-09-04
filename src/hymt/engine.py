"""AdamW + cosine trainer with early stopping on validation SRCC."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from hymt.constants import ADAPTER_LR, HEAD_LR, MAX_EPOCHS, WEIGHT_DECAY
from hymt.losses import hymt_loss, mos_to_histogram
from hymt.metrics import srcc as srcc_metric

log = logging.getLogger("hymt.engine")


def model_forward(model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    has_image = batch.get("has_image")
    if has_image is not None and not bool(has_image.any()):
        images = None
    else:
        images = batch["image"].to(device, non_blocking=True)
    features = batch["features"].to(device, non_blocking=True)
    embeddings = batch["clip_embedding"].to(device, non_blocking=True)
    kwargs: dict[str, Any] = {}
    names = set(model.forward.__code__.co_varnames)
    if "features" in names:
        kwargs["features"] = features
    if "embeddings" in names:
        kwargs["embeddings"] = embeddings
    try:
        return model(images=images, **kwargs)
    except TypeError:
        try:
            return model(images)
        except TypeError:
            return model(embeddings=embeddings)


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


@dataclass
class EarlyStop:
    patience: int = 8
    best: float = -1e9
    bad: int = 0
    best_epoch: int = -1

    def step(self, epoch: int, value: float) -> bool:
        if value > self.best + 1e-6:
            self.best = value
            self.bad = 0
            self.best_epoch = epoch
            return False
        self.bad += 1
        return self.bad >= self.patience


@dataclass
class TrainState:
    epoch: int = 0
    best_val_srcc: float = -1.0
    best_epoch: int = -1
    history: list[dict[str, float]] = field(default_factory=list)


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> AdamW:
    opt = cfg.get("optim", {})
    adapter_lr = float(opt.get("adapter_lr", ADAPTER_LR))
    head_lr = float(opt.get("head_lr", HEAD_LR))
    wd = float(opt.get("weight_decay", WEIGHT_DECAY))
    adapters, others = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            adapters.append(param)
        else:
            others.append(param)
    groups = []
    if adapters:
        groups.append({"params": adapters, "lr": adapter_lr, "weight_decay": wd})
    if others:
        groups.append({"params": others, "lr": head_lr, "weight_decay": wd})
    if not groups:
        raise RuntimeError("no trainable parameters")
    return AdamW(groups, lr=head_lr, weight_decay=wd)


def _batch_loss(model, batch, device, cfg) -> tuple[torch.Tensor, dict[str, float]]:
    out = model_forward(model, batch, device)
    b = _move(batch, device)
    hist = b["appeal_hist"]
    if hist.abs().sum() < 1e-6:
        hist = mos_to_histogram(b["appeal_mos"], b["appeal_sd"])
    loss_cfg = cfg.get("loss", {})
    stats = hymt_loss(
        appeal_prob=out.get("appeal_prob", _mos_as_dirac(out["appeal_mos"])),
        appeal_hist=hist,
        pred_dims=out["dims"],
        target_dims=b["dims"],
        appeal_sd=b["appeal_sd"],
        aux_weight=float(loss_cfg.get("aux_weight", 0.5)),
        weight_by_consistency=bool(loss_cfg.get("weight_by_consistency", True)),
        appeal_as_mse=bool(loss_cfg.get("appeal_as_mse", False)),
        appeal_mos=b["appeal_mos"],
    )
    extras = {k: float(v.detach().cpu()) for k, v in stats.items() if k != "loss"}
    extras["pred_mos_mean"] = float(out["appeal_mos"].detach().mean().cpu())
    return stats["loss"], extras


def _mos_as_dirac(mos: torch.Tensor) -> torch.Tensor:
    from hymt.losses import mos_to_histogram

    return mos_to_histogram(mos, None)


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    ids, rooms, y, yhat, dims, dimhat, probs, sds = [], [], [], [], [], [], [], []
    for batch in loader:
        out = model_forward(model, batch, device)
        ids.extend(batch["image_id"])
        rooms.extend(batch["room_type"])
        y.append(batch["appeal_mos"].numpy())
        yhat.append(out["appeal_mos"].detach().cpu().numpy())
        dims.append(batch["dims"].numpy())
        dimhat.append(out["dims"].detach().cpu().numpy())
        sds.append(batch["appeal_sd"].numpy())
        if "appeal_prob" in out:
            probs.append(out["appeal_prob"].detach().cpu().numpy())
    return {
        "image_id": np.array(ids),
        "room_type": np.array(rooms),
        "y_true": np.concatenate(y),
        "y_pred": np.concatenate(yhat),
        "dims_true": np.concatenate(dims),
        "dims_pred": np.concatenate(dimhat),
        "appeal_sd": np.concatenate(sds),
        "appeal_prob": np.concatenate(probs) if probs else None,
    }


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer, epoch: int, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "state_dict": model.state_dict(),
        "trainable_state_dict": model.trainable_state_dict() if hasattr(model, "trainable_state_dict") else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, model: torch.nn.Module, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    state = payload.get("state_dict") or payload
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.info("missing keys: %s", missing[:12])
    if unexpected:
        log.info("unexpected keys: %s", unexpected[:12])
    return payload


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict[str, Any],
        device: torch.device,
        run_dir: Path,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = build_optimizer(model, cfg)
        max_epochs = int(cfg.get("train", {}).get("max_epochs", MAX_EPOCHS))
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max_epochs)
        self.scaler = GradScaler(enabled=self.device.type == "cuda" and bool(cfg.get("train", {}).get("amp", True)))
        self.stopper = EarlyStop(patience=int(cfg.get("train", {}).get("patience", 8)))
        self.state = TrainState()
        self.max_epochs = max_epochs

    def fit(self) -> TrainState:
        log.info(
            "device=%s  train_batches=%d  val_batches=%d  epochs=%d  %s",
            self.device,
            len(self.train_loader),
            len(self.val_loader),
            self.max_epochs,
            self.model.param_report() if hasattr(self.model, "param_report") else "",
        )
        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()
            train_stats = self._epoch()
            val = predict_loader(self.model, self.val_loader, self.device)
            val_srcc = srcc_metric(val["y_true"], val["y_pred"])
            self.scheduler.step()
            row = {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_emd": train_stats.get("emd", float("nan")),
                "val_srcc": val_srcc,
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "epoch_sec": time.time() - t0,
            }
            self.state.history.append(row)
            self.state.epoch = epoch
            log.info(
                "epoch %02d  loss=%.4f  emd=%.4f  val_srcc=%.4f  lr=%.2e  %.1fs",
                epoch, row["train_loss"], row["train_emd"], val_srcc, row["lr"], row["epoch_sec"],
            )
            save_checkpoint(self.run_dir / "last.pt", self.model, self.optimizer, epoch, row)
            _append_curve(self.run_dir / "train_curve.csv", row)
            if val_srcc > self.state.best_val_srcc:
                self.state.best_val_srcc = val_srcc
                self.state.best_epoch = epoch
                save_checkpoint(self.run_dir / "best.pt", self.model, self.optimizer, epoch, row)
                (self.run_dir / "metrics.json").write_text(
                    json.dumps(
                        {"best_epoch": epoch, "best_val_srcc": val_srcc, "history_tail": row},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if self.stopper.step(epoch, val_srcc):
                log.info("early stop at epoch %d (best %d, val_srcc=%.4f)", epoch, self.stopper.best_epoch, self.stopper.best)
                break
        return self.state

    def _epoch(self) -> dict[str, float]:
        self.model.train()
        meters: dict[str, float] = {}
        n = 0
        progress = tqdm(self.train_loader, desc=f"train {self.state.epoch + 1}", leave=False)
        for batch in progress:
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.scaler.is_enabled()):
                loss, extras = _batch_loss(self.model, batch, self.device, self.cfg)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            bs = batch["appeal_mos"].shape[0]
            meters["loss"] = meters.get("loss", 0.0) + float(loss.detach()) * bs
            for k, v in extras.items():
                meters[k] = meters.get(k, 0.0) + v * bs
            n += bs
            progress.set_postfix(loss=f"{float(loss.detach()):.3f}")
        return {k: v / max(n, 1) for k, v in meters.items()}


def _append_curve(path: Path, row: dict[str, float]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
