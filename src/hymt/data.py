"""Manifests, stratified Places365 splits, and the HyMT training dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from hymt.constants import (
    APPEAL_BINS,
    BIN_CENTERS,
    CROP_SCALE,
    FEATURE_NAMES,
    MODEL_INPUT_SIZE,
    N_FEATURES,
    N_ROOM_TEST,
    N_ROOM_VAL,
    ROOM_TYPES,
)

HIST_COLS = [f"appeal_hist_{k}" for k in range(1, APPEAL_BINS + 1)]
REQUIRED_COLS = (
    "image_id",
    "room_type",
    "split",
    "appeal_mos",
    "appeal_sd",
    "coherence_mos",
    "fascination_mos",
    "hominess_mos",
)


def _clip_score(value: float, lo: float = 1.0, hi: float = 7.0) -> float:
    return float(np.clip(value, lo, hi))


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if "path" not in df.columns:
        df["path"] = ""
    if "embedding_path" not in df.columns:
        df["embedding_path"] = ""
    for col in HIST_COLS:
        if col not in df.columns:
            df[col] = np.nan
    for name in FEATURE_NAMES:
        if name not in df.columns:
            df[name] = np.nan
    return df


def assign_discovery_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Stratified train/val/test assignment with the paper's per-room counts.

    The test set is drawn once and reused across training seeds. ``seed`` only
    shuffles within a room type.
    """
    out = df.copy()
    out["split"] = ""
    rng = np.random.default_rng(seed)
    for room in ROOM_TYPES:
        idx = out.index[out["room_type"] == room].to_numpy().copy()
        rng.shuffle(idx)
        n_test = N_ROOM_TEST[room]
        n_val = N_ROOM_VAL[room]
        if idx.size < n_test + n_val:
            raise ValueError(
                f"{room}: need {n_test + n_val} images for val+test, found {idx.size}"
            )
        out.loc[idx[:n_test], "split"] = "test"
        out.loc[idx[n_test : n_test + n_val], "split"] = "val"
        out.loc[idx[n_test + n_val :], "split"] = "train"
    return out


def subsample_train(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Stratified subset of the training split (data-efficiency curves)."""
    if fraction >= 1.0:
        return df
    rng = np.random.default_rng(seed)
    keep = []
    for room in ROOM_TYPES:
        idx = df.index[(df["room_type"] == room) & (df["split"] == "train")].to_numpy().copy()
        rng.shuffle(idx)
        n = max(1, int(round(idx.size * fraction)))
        keep.append(idx[:n])
    keep_idx = np.concatenate(keep) if keep else np.array([], dtype=int)
    mask = df["split"] != "train"
    return pd.concat([df.loc[mask], df.loc[keep_idx]], axis=0).sort_index()


def _histogram_row(row: pd.Series) -> np.ndarray:
    vals = np.array([row.get(c, np.nan) for c in HIST_COLS], dtype=np.float64)
    if np.isfinite(vals).all() and vals.sum() > 0:
        return vals / vals.sum()
    mos = float(row["appeal_mos"])
    sd = float(row["appeal_sd"]) if np.isfinite(row.get("appeal_sd", np.nan)) else 0.85
    sd = max(sd, 0.35)
    centers = np.asarray(BIN_CENTERS, dtype=np.float64)
    hist = np.exp(-0.5 * ((centers - mos) / sd) ** 2)
    return hist / hist.sum()


def _feature_row(row: pd.Series, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    raw = np.array([row.get(name, np.nan) for name in FEATURE_NAMES], dtype=np.float64)
    raw = np.where(np.isfinite(raw), raw, mean)
    return ((raw - mean) / std).astype(np.float32)


def fit_feature_scaler(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train = df[df["split"] == "train"] if "split" in df.columns else df
    mat = train[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0, ddof=0)
    std = np.where(std < 1e-6, 1.0, std)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return mean.astype(np.float32), std.astype(np.float32)


NORMALIZE = {
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def _norm_stats(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    key = (name or "clip").lower()
    if key not in NORMALIZE:
        raise ValueError(f"unknown normalize={name!r}; expected clip|imagenet")
    return NORMALIZE[key]


def dataset_image_settings(cfg: dict) -> dict[str, Any]:
    data = cfg.get("data", {})
    return {
        "image_size": int(data.get("image_size", MODEL_INPUT_SIZE)),
        "normalize": str(data.get("normalize", "clip")),
    }


def build_train_transforms(image_size: int = MODEL_INPUT_SIZE, normalize: str = "clip") -> T.Compose:
    mean, std = _norm_stats(normalize)
    return T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=CROP_SCALE, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transforms(image_size: int = MODEL_INPUT_SIZE, normalize: str = "clip") -> T.Compose:
    mean, std = _norm_stats(normalize)
    return T.Compose(
        [
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


@dataclass
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, row: pd.Series) -> np.ndarray:
        return _feature_row(row, self.mean, self.std)


class InteriorDataset(Dataset):
    """One discovery / ADE20K / SA-BENCH image with ratings and 27 descriptors.

    If ``path`` is missing the loader falls back to a cached CLIP embedding
    (``embedding_path``, shape (768,)). Descriptors are always taken from the
    manifest columns and standardised with the training-set scaler.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        scaler: FeatureScaler,
        split: str | None = None,
        train: bool = False,
        image_size: int = MODEL_INPUT_SIZE,
        normalize: str = "clip",
    ) -> None:
        df = frame.copy()
        if split is not None and "split" in df.columns:
            df = df[df["split"] == split].reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no rows for split={split}")
        self.df = df
        self.scaler = scaler
        self.train = train
        self.image_size = image_size
        self.tf = (
            build_train_transforms(image_size, normalize)
            if train
            else build_eval_transforms(image_size, normalize)
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, path: str) -> torch.Tensor | None:
        if not path:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return self.tf(rgb)

    def _load_embedding(self, path: str) -> torch.Tensor | None:
        if not path:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        arr = np.load(p)
        return torch.from_numpy(np.asarray(arr, dtype=np.float32).reshape(-1))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        image = self._load_image(str(row.get("path", "") or ""))
        embedding = self._load_embedding(str(row.get("embedding_path", "") or ""))
        if image is None and embedding is None:
            raise FileNotFoundError(
                f"{row['image_id']}: neither image nor CLIP cache is available"
            )
        if image is None:
            image = torch.zeros(3, self.image_size, self.image_size)
        if embedding is None:
            embedding = torch.zeros(768)

        hist = torch.from_numpy(_histogram_row(row).astype(np.float32))
        feats = torch.from_numpy(self.scaler.transform(row))
        dims = torch.tensor(
            [
                _clip_score(row["coherence_mos"]),
                _clip_score(row["fascination_mos"]),
                _clip_score(row["hominess_mos"]),
            ],
            dtype=torch.float32,
        )
        return {
            "image_id": str(row["image_id"]),
            "room_type": str(row["room_type"]),
            "image": image,
            "clip_embedding": embedding,
            "features": feats,
            "appeal_mos": torch.tensor(float(row["appeal_mos"]), dtype=torch.float32),
            "appeal_sd": torch.tensor(float(row["appeal_sd"]), dtype=torch.float32),
            "appeal_hist": hist,
            "dims": dims,
            "has_image": torch.tensor(Path(str(row.get("path", "") or "")).is_file()),
            "has_embedding": torch.tensor(Path(str(row.get("embedding_path", "") or "")).is_file()),
        }


def collate_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image_id": [r["image_id"] for r in rows],
        "room_type": [r["room_type"] for r in rows],
        "image": torch.stack([r["image"] for r in rows], dim=0),
        "clip_embedding": torch.stack([r["clip_embedding"] for r in rows], dim=0),
        "features": torch.stack([r["features"] for r in rows], dim=0),
        "appeal_mos": torch.stack([r["appeal_mos"] for r in rows], dim=0),
        "appeal_sd": torch.stack([r["appeal_sd"] for r in rows], dim=0),
        "appeal_hist": torch.stack([r["appeal_hist"] for r in rows], dim=0),
        "dims": torch.stack([r["dims"] for r in rows], dim=0),
        "has_image": torch.stack([r["has_image"] for r in rows], dim=0),
        "has_embedding": torch.stack([r["has_embedding"] for r in rows], dim=0),
    }


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


assert N_FEATURES == len(FEATURE_NAMES)
