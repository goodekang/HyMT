"""HyMT: CLIP LoRA branch + 27-D MLP + gated fusion + four heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hymt.constants import (
    APPEAL_BINS,
    CLIP_EMBED_DIM,
    FEAT_DROPOUT,
    FEAT_HIDDEN,
    FUSION_DIM,
    LORA_LAST_BLOCKS,
    LORA_RANK,
    N_FEATURES,
)
from hymt.losses import expected_score
from hymt.models.clip_backbone import CLIPVisualBackbone, CachedCLIPEncoder
from hymt.models.dinov2_backbone import DINOv2VisualBackbone
from hymt.models.lora import trainable_parameter_count


@dataclass
class HyMTConfig:
    n_features: int = N_FEATURES
    clip_dim: int = CLIP_EMBED_DIM
    fusion_dim: int = FUSION_DIM
    feat_hidden: int = FEAT_HIDDEN
    dropout: float = FEAT_DROPOUT
    lora_rank: int = LORA_RANK
    lora_last_blocks: int = LORA_LAST_BLOCKS
    use_handcrafted: bool = True
    use_aux_heads: bool = True
    gated_fusion: bool = True
    adapt_clip: bool = True
    backbone: str = "clip"  # clip | dinov2 | cached
    clip_id: str = "openai/clip-vit-large-patch14"
    local_files_only: bool = True


class DescriptorMLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, out: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusion(nn.Module):
    """z = g ⊙ h_v + (1-g) ⊙ h_f,  g = σ(W[h_v; h_f] + b)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(2 * dim, dim)

    def forward(self, h_v: torch.Tensor, h_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate(torch.cat([h_v, h_f], dim=-1)))
        z = g * h_v + (1.0 - g) * h_f
        return z, g


class ConcatFusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())

    def forward(self, h_v: torch.Tensor, h_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj(torch.cat([h_v, h_f], dim=-1))
        g = torch.ones_like(z)
        return z, g


class HyMT(nn.Module):
    def __init__(self, cfg: HyMTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HyMTConfig()
        c = self.cfg
        if c.backbone == "cached":
            self.visual = CachedCLIPEncoder(c.clip_dim)
        elif c.backbone == "dinov2":
            self.visual = DINOv2VisualBackbone(
                lora_rank=c.lora_rank,
                last_blocks=c.lora_last_blocks,
                adapt=c.adapt_clip,
                local_files_only=c.local_files_only,
            )
            if not self.visual.available:
                self.visual = CachedCLIPEncoder(c.clip_dim)
        else:
            self.visual = CLIPVisualBackbone(
                model_id=c.clip_id,
                lora_rank=c.lora_rank if c.adapt_clip else 0,
                last_blocks=c.lora_last_blocks if c.adapt_clip else 0,
                freeze_except_lora=True,
                local_files_only=c.local_files_only,
            )
            if not getattr(self.visual, "available", True):
                self.visual = CachedCLIPEncoder(c.clip_dim)

        self.visual_proj = nn.Sequential(nn.Linear(c.clip_dim, c.fusion_dim), nn.GELU())
        self.use_handcrafted = c.use_handcrafted
        if c.use_handcrafted:
            self.feat_mlp = DescriptorMLP(c.n_features, c.feat_hidden, c.fusion_dim, c.dropout)
            self.fusion = GatedFusion(c.fusion_dim) if c.gated_fusion else ConcatFusion(c.fusion_dim)
        else:
            self.feat_mlp = None
            self.fusion = None
        self.appeal_head = nn.Linear(c.fusion_dim, APPEAL_BINS)
        self.use_aux_heads = c.use_aux_heads
        if c.use_aux_heads:
            self.coh_head = nn.Linear(c.fusion_dim, 1)
            self.fas_head = nn.Linear(c.fusion_dim, 1)
            self.hom_head = nn.Linear(c.fusion_dim, 1)
        else:
            self.coh_head = self.fas_head = self.hom_head = None

    def encode_visual(self, images: torch.Tensor | None, embeddings: torch.Tensor | None) -> torch.Tensor:
        if isinstance(self.visual, CachedCLIPEncoder):
            return self.visual(embeddings=embeddings)
        return self.visual(images=images, embeddings=embeddings)

    def forward(
        self,
        images: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
        embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_v = self.visual_proj(self.encode_visual(images, embeddings))
        gate = None
        if self.use_handcrafted:
            if features is None:
                raise ValueError("HyMT with the handcrafted branch needs a (B, 27) feature tensor")
            h_f = self.feat_mlp(features)
            z, gate = self.fusion(h_v, h_f)
        else:
            z = h_v
        logits = self.appeal_head(z)
        prob = F.softmax(logits, dim=-1)
        dims = []
        if self.use_aux_heads:
            dims = [
                self.coh_head(z).squeeze(-1),
                self.fas_head(z).squeeze(-1),
                self.hom_head(z).squeeze(-1),
            ]
            dim_tensor = torch.stack(dims, dim=-1)
        else:
            dim_tensor = z.new_zeros(z.shape[0], 3)
        out = {
            "appeal_logits": logits,
            "appeal_prob": prob,
            "appeal_mos": expected_score(prob),
            "dims": dim_tensor,
            "z": z,
        }
        if gate is not None:
            # Mean of (1-g) is the share assigned to the descriptor branch.
            out["gate"] = gate
            out["gate_handcrafted"] = (1.0 - gate).mean(dim=-1)
        return out

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if _is_trainable_key(k, self)}

    def param_report(self) -> dict[str, int]:
        trainable, total = trainable_parameter_count(self)
        lora = sum(p.numel() for n, p in self.named_parameters() if "lora_" in n)
        return {
            "trainable": trainable,
            "lora_adapters": lora,
            "total_loaded": total,
        }


def _is_trainable_key(key: str, model: nn.Module) -> bool:
    # Persist adapters, projection, MLP, fusion and heads — not frozen CLIP.
    if "lora_" in key:
        return True
        if key.startswith("visual.clip.") or key.startswith("visual.dino."):
            return False
        return True


