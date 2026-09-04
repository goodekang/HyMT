"""CLIP ViT-L/14 image encoder with optional rank-8 LoRA on the last six blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from hymt.constants import CLIP_DEPTH, CLIP_EMBED_DIM, LORA_LAST_BLOCKS, LORA_RANK
from hymt.models.lora import freeze_module, inject_lora_qv, lora_parameter_count


CLIP_ID = "openai/clip-vit-large-patch14"


@dataclass
class BackboneInfo:
    embed_dim: int
    n_lora: int
    lora_params: int
    source: str


class CachedCLIPEncoder(nn.Module):
    """Pass-through for precomputed 768-d CLIP image features.

    Used when the Hugging Face weights are not on disk. The study still trains
    the projection / fusion / heads on these features; LoRA is inactive.
    """

    def __init__(self, embed_dim: int = CLIP_EMBED_DIM) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, images: torch.Tensor | None = None, embeddings: torch.Tensor | None = None) -> torch.Tensor:
        if embeddings is None:
            raise ValueError("CachedCLIPEncoder requires embeddings of shape (B, 768)")
        if embeddings.shape[-1] != self.embed_dim:
            raise ValueError(f"expected {self.embed_dim}-d CLIP features, got {tuple(embeddings.shape)}")
        return embeddings


class CLIPVisualBackbone(nn.Module):
    def __init__(
        self,
        model_id: str = CLIP_ID,
        lora_rank: int = LORA_RANK,
        last_blocks: int = LORA_LAST_BLOCKS,
        freeze_except_lora: bool = True,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = CLIP_EMBED_DIM
        self.model_id = model_id
        self.info = BackboneInfo(CLIP_EMBED_DIM, 0, 0, "missing")
        self.clip = None
        self._load(model_id, lora_rank, last_blocks, freeze_except_lora, local_files_only)

    def _load(
        self,
        model_id: str,
        lora_rank: int,
        last_blocks: int,
        freeze_except_lora: bool,
        local_files_only: bool,
    ) -> None:
        try:
            from transformers import CLIPModel
        except ImportError:
            return
        kwargs = {"local_files_only": local_files_only}
        local_dir = Path.home() / ".cache" / "huggingface" / "hub"
        try:
            model = CLIPModel.from_pretrained(model_id, **kwargs)
        except Exception:
            # Second attempt: allow a previously downloaded snapshot, still no hub pull.
            try:
                model = CLIPModel.from_pretrained(model_id, local_files_only=True)
            except Exception:
                return
        vision = model.vision_model
        if freeze_except_lora:
            freeze_module(vision)
            freeze_module(model.visual_projection)
        layers = list(vision.encoder.layers)
        if len(layers) != CLIP_DEPTH:
            # Still accept other CLIP vision depths; LoRA goes on the tail.
            pass
        tail = layers[-last_blocks:] if last_blocks > 0 else []
        n_replaced = 0
        for block in tail:
            n_replaced += inject_lora_qv(block.self_attn, rank=lora_rank, alpha=float(lora_rank))
        for param in model.visual_projection.parameters():
            param.requires_grad = False
        self.clip = model
        self.info = BackboneInfo(
            embed_dim=CLIP_EMBED_DIM,
            n_lora=n_replaced,
            lora_params=lora_parameter_count(model),
            source=model_id,
        )

    @property
    def available(self) -> bool:
        return self.clip is not None

    def forward(self, images: torch.Tensor | None = None, embeddings: torch.Tensor | None = None) -> torch.Tensor:
        if self.clip is None:
            if embeddings is None:
                raise RuntimeError(
                    "CLIP ViT-L/14 weights are not available; pass cached embeddings"
                )
            return embeddings
        if images is None:
            if embeddings is not None:
                return embeddings
            raise ValueError("CLIPVisualBackbone needs images or embeddings")
        # pixel_values already normalised by the dataset
        features = self.clip.get_image_features(pixel_values=images)
        return features
