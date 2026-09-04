"""Supervised comparison models from Table 2 / Methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hymt.constants import APPEAL_BINS, FEAT_DROPOUT, FUSION_DIM, GBM_BAGGING_FRACTION, GBM_FEATURE_FRACTION, GBM_LR, GBM_MAX_DEPTH, GBM_TREES, N_FEATURES
from hymt.losses import expected_score


class TwoLayerMLP(nn.Module):
    """Two-layer 256-unit MLP used on frozen CLIP / DINOv2 embeddings.

    Matches the HyMT visual projection (linear  → 256, GELU) plus a linear MOS
    head. No colour-jitter-style dropout on this branch.
    """

    def __init__(self, in_dim: int = 768, hidden: int = FUSION_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings).squeeze(-1)


class FrozenEncoderMLP(nn.Module):
    """Frozen CLIP or DINOv2 encoder + the two-layer 256-unit MLP."""

    def __init__(self, encoder: nn.Module, in_dim: int = 768) -> None:
        super().__init__()
        self.encoder = encoder
        self.mlp = TwoLayerMLP(in_dim=in_dim, hidden=FUSION_DIM)

    def forward(
        self,
        images: torch.Tensor | None = None,
        embeddings: torch.Tensor | None = None,
        **_unused,
    ) -> dict[str, torch.Tensor]:
        if hasattr(self.encoder, "forward"):
            feat = self.encoder(images=images, embeddings=embeddings)
        elif embeddings is not None:
            feat = embeddings
        else:
            raise ValueError("FrozenEncoderMLP needs images or embeddings")
        mos = self.mlp(feat)
        return {"appeal_mos": mos, "dims": mos.new_zeros(mos.shape[0], 3)}


class MLPRegressor(FrozenEncoderMLP):
    """Backward-compatible alias used by older call sites."""

    def __init__(self, in_dim: int = 768, hidden: int = FUSION_DIM, dropout: float = FEAT_DROPOUT) -> None:
        from hymt.models.clip_backbone import CachedCLIPEncoder

        del hidden, dropout
        super().__init__(CachedCLIPEncoder(in_dim), in_dim=in_dim)


class LinearMOSHead(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, 1)

    def forward(self, images: torch.Tensor, **_unused) -> dict[str, torch.Tensor]:
        feats = self.backbone(images)
        mos = self.head(feats).squeeze(-1)
        return {"appeal_mos": mos, "dims": mos.new_zeros(mos.shape[0], 3)}


def _tv_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    from torchvision import models

    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet50(weights=weights)
        dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, dim
    if name == "vit_b16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vit_b_16(weights=weights)
        dim = net.hidden_dim
        net.heads = nn.Identity()
        return net, dim
    raise ValueError(name)


def build_resnet50(pretrained: bool = True) -> LinearMOSHead:
    body, dim = _tv_backbone("resnet50", pretrained=pretrained)
    return LinearMOSHead(body, dim)


def build_vit_b16(pretrained: bool = True) -> LinearMOSHead:
    body, dim = _tv_backbone("vit_b16", pretrained=pretrained)
    return LinearMOSHead(body, dim)


class NIMA(nn.Module):
    """NIMA 7-bin aesthetic head (Talebi & Milanfar), EMD-trained on 1–7 histograms.

    Methods specify an Inception-v2 backbone pre-trained on AVA. A local AVA
    dump (``ava_checkpoint``) is loaded when present. torchvision does not
    ship Inception-v2; ImageNet Inception-v3 is the fallback initialisation.
    Inputs are native 299×299 ImageNet-normalised crops (see configs).
    """

    def __init__(self, pretrained: bool = True, ava_checkpoint: str | None = None) -> None:
        super().__init__()
        from pathlib import Path

        from torchvision import models

        weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.inception_v3(weights=weights, aux_logits=False)
        dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(nn.Dropout(0.75), nn.Linear(dim, APPEAL_BINS))
        if ava_checkpoint and Path(ava_checkpoint).is_file():
            payload = torch.load(ava_checkpoint, map_location="cpu")
            state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
            missing, unexpected = self.load_state_dict(state, strict=False)
            if missing:
                pass

    def forward(self, images: torch.Tensor, **_unused) -> dict[str, torch.Tensor]:
        feats = self.backbone(images)
        if isinstance(feats, tuple):
            feats = feats[0]
        logits = self.head(feats)
        prob = F.softmax(logits, dim=-1)
        return {
            "appeal_logits": logits,
            "appeal_prob": prob,
            "appeal_mos": expected_score(prob),
            "dims": logits.new_zeros(logits.shape[0], 3),
        }


@dataclass
class GBMConfig:
    n_estimators: int = GBM_TREES
    learning_rate: float = GBM_LR
    max_depth: int = GBM_MAX_DEPTH
    feature_fraction: float = GBM_FEATURE_FRACTION
    bagging_fraction: float = GBM_BAGGING_FRACTION
    n_features: int = N_FEATURES


class HandcraftedGBM:
    def __init__(self, cfg: GBMConfig | None = None) -> None:
        self.cfg = cfg or GBMConfig()
        self.model = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> "HandcraftedGBM":
        import lightgbm as lgb

        params = dict(
            objective="regression",
            learning_rate=self.cfg.learning_rate,
            max_depth=self.cfg.max_depth,
            num_leaves=min(31, 2 ** self.cfg.max_depth),
            feature_fraction=self.cfg.feature_fraction,
            bagging_fraction=self.cfg.bagging_fraction,
            bagging_freq=1,
            verbose=-1,
        )
        dtrain = lgb.Dataset(x, label=y)
        valid = [lgb.Dataset(x_val, label=y_val)] if x_val is not None else None
        self.model = lgb.train(
            params,
            dtrain,
            num_boost_round=self.cfg.n_estimators,
            valid_sets=valid,
            callbacks=[lgb.early_stopping(40, verbose=False)] if valid else None,
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("HandcraftedGBM.fit has not been called")
        return np.asarray(self.model.predict(x), dtype=np.float64)

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("nothing to save")
        self.model.save_model(path)

    def load(self, path: str) -> "HandcraftedGBM":
        import lightgbm as lgb

        self.model = lgb.Booster(model_file=path)
        return self


def matrix_from_loader(loader: DataLoader, feature_key: str = "features", target_key: str = "appeal_mos") -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, ids = [], [], []
    for batch in loader:
        xs.append(batch[feature_key].numpy())
        ys.append(batch[target_key].numpy())
        ids.extend(batch["image_id"])
    return np.concatenate(xs, 0), np.concatenate(ys, 0), ids
