from __future__ import annotations

from typing import Any

import torch.nn as nn

from hymt.models.baselines import FrozenEncoderMLP, NIMA, build_resnet50, build_vit_b16
from hymt.models.clip_backbone import CLIPVisualBackbone, CachedCLIPEncoder
from hymt.models.dinov2_backbone import DINOv2VisualBackbone
from hymt.models.hymt import HyMT, HyMTConfig
from hymt.models.zeroshot import CLIPIQA, LAIONAestheticV2, QAlignAesthetic


def hymt_config_from_dict(cfg: dict[str, Any]) -> HyMTConfig:
    m = cfg.get("model", {})
    return HyMTConfig(
        use_handcrafted=bool(m.get("use_handcrafted", True)),
        use_aux_heads=bool(m.get("use_aux_heads", True)),
        gated_fusion=bool(m.get("gated_fusion", True)),
        adapt_clip=bool(m.get("adapt_clip", True)),
        backbone=str(m.get("backbone", "clip")),
        lora_rank=int(m.get("lora_rank", 8)),
        lora_last_blocks=int(m.get("lora_last_blocks", 6)),
        clip_id=str(m.get("clip_id", "openai/clip-vit-large-patch14")),
        local_files_only=bool(m.get("local_files_only", True)),
    )


def _frozen_clip(cfg: dict[str, Any]) -> nn.Module:
    local = bool(cfg.get("model", {}).get("local_files_only", True))
    enc = CLIPVisualBackbone(
        model_id=str(cfg.get("model", {}).get("clip_id", "openai/clip-vit-large-patch14")),
        lora_rank=0,
        last_blocks=0,
        freeze_except_lora=True,
        local_files_only=local,
    )
    return enc if enc.available else CachedCLIPEncoder(768)


def _frozen_dinov2(cfg: dict[str, Any]) -> nn.Module:
    enc = DINOv2VisualBackbone(
        adapt=False,
        local_files_only=bool(cfg.get("model", {}).get("local_files_only", True)),
    )
    return enc if enc.available else CachedCLIPEncoder(768)


def build_model(cfg: dict[str, Any]) -> nn.Module:
    name = str(cfg.get("model", {}).get("name", "hymt")).lower()
    if name in {"hymt", "hymt_full"}:
        return HyMT(hymt_config_from_dict(cfg))
    if name in {"clip_mlp", "clip-l/14+mlp"}:
        return FrozenEncoderMLP(_frozen_clip(cfg), in_dim=768)
    if name in {"dinov2_mlp", "dinov2"}:
        return FrozenEncoderMLP(_frozen_dinov2(cfg), in_dim=768)
    if name in {"resnet50", "resnet-50"}:
        return build_resnet50(pretrained=bool(cfg.get("model", {}).get("pretrained", True)))
    if name in {"vit_b16", "vit-b/16"}:
        return build_vit_b16(pretrained=bool(cfg.get("model", {}).get("pretrained", True)))
    if name == "nima":
        return NIMA(
            pretrained=bool(cfg.get("model", {}).get("pretrained", True)),
            ava_checkpoint=cfg.get("model", {}).get("ava_checkpoint"),
        )
    if name in {"clip_iqa", "clip-iqa"}:
        return CLIPIQA(local_files_only=bool(cfg.get("model", {}).get("local_files_only", True)))
    if name in {"laion_aes", "laion"}:
        return LAIONAestheticV2(
            head_path=cfg.get("model", {}).get("head_path"),
            local_files_only=bool(cfg.get("model", {}).get("local_files_only", True)),
        )
    if name in {"qalign", "q-align"}:
        return QAlignAesthetic(local_files_only=bool(cfg.get("model", {}).get("local_files_only", True)))
    raise ValueError(f"unknown model.name: {name}")
