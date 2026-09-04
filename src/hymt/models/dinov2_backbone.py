"""DINOv2 ViT-B/14, optionally with rank-8 LoRA on the last six blocks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from hymt.constants import CLIP_EMBED_DIM, LORA_LAST_BLOCKS, LORA_RANK
from hymt.models.lora import freeze_module, inject_lora_qv, lora_parameter_count

DINOV2_ID = "facebook/dinov2-base"
DINOV2_DEPTH = 12


@dataclass
class DinoInfo:
    embed_dim: int
    n_lora: int
    lora_params: int
    source: str


class DINOv2VisualBackbone(nn.Module):
    """Frozen DINOv2-B/14 encoder; LoRA on the last six blocks when adapting.

    Hidden size is 768, so the HyMT visual projection stays 768 → 256.
    """

    def __init__(
        self,
        model_id: str = DINOV2_ID,
        lora_rank: int = LORA_RANK,
        last_blocks: int = LORA_LAST_BLOCKS,
        adapt: bool = True,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = CLIP_EMBED_DIM
        self.dino = None
        self.info = DinoInfo(CLIP_EMBED_DIM, 0, 0, "missing")
        self._load(model_id, lora_rank if adapt else 0, last_blocks if adapt else 0, local_files_only)

    def _load(self, model_id: str, lora_rank: int, last_blocks: int, local_files_only: bool) -> None:
        try:
            from transformers import Dinov2Model
        except ImportError:
            return
        try:
            model = Dinov2Model.from_pretrained(model_id, local_files_only=local_files_only)
        except Exception:
            return
        freeze_module(model)
        layers = list(model.encoder.layer)
        tail = layers[-last_blocks:] if last_blocks > 0 else []
        n_replaced = 0
        for block in tail:
            n_replaced += inject_lora_qv(block.attention, rank=lora_rank, alpha=float(lora_rank))
        self.dino = model
        self.info = DinoInfo(
            embed_dim=int(model.config.hidden_size),
            n_lora=n_replaced,
            lora_params=lora_parameter_count(model),
            source=model_id,
        )
        self.embed_dim = int(model.config.hidden_size)

    @property
    def available(self) -> bool:
        return self.dino is not None

    def forward(self, images: torch.Tensor | None = None, embeddings: torch.Tensor | None = None) -> torch.Tensor:
        if self.dino is None:
            if embeddings is None:
                raise RuntimeError("DINOv2 weights are not available; pass cached embeddings")
            return embeddings
        if images is None:
            if embeddings is not None:
                return embeddings
            raise ValueError("DINOv2VisualBackbone needs images or embeddings")
        out = self.dino(pixel_values=images)
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        return out.last_hidden_state[:, 0]
