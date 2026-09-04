"""Zero-shot scorers: CLIP-IQA, LAION aesthetic v2, Q-Align aesthetic head."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPIQA(nn.Module):
    """Wang et al. (2023): cosine to ``good photo`` vs ``bad photo``."""

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", local_files_only: bool = True) -> None:
        super().__init__()
        self.available = False
        self.pos = "good photo"
        self.neg = "bad photo"
        self.model = None
        self.processor = None
        try:
            from transformers import CLIPModel, CLIPProcessor

            self.model = CLIPModel.from_pretrained(model_id, local_files_only=local_files_only)
            self.processor = CLIPProcessor.from_pretrained(model_id, local_files_only=local_files_only)
            self.model.eval()
            self.available = True
        except Exception:
            self.model = None

    @torch.no_grad()
    def forward(self, images: torch.Tensor, **_unused) -> dict[str, torch.Tensor]:
        if not self.available:
            raise RuntimeError("CLIP-IQA needs local CLIP weights")
        device = images.device
        text = self.processor(text=[self.pos, self.neg], return_tensors="pt", padding=True)
        text = {k: v.to(device) for k, v in text.items()}
        image_feat = self.model.get_image_features(pixel_values=images)
        text_feat = self.model.get_text_features(**text)
        image_feat = F.normalize(image_feat, dim=-1)
        text_feat = F.normalize(text_feat, dim=-1)
        logits = image_feat @ text_feat.T
        score = torch.softmax(logits, dim=-1)[:, 0]
        mos = 1.0 + 6.0 * score
        return {"appeal_mos": mos, "dims": mos.new_zeros(mos.shape[0], 3)}


class LAIONAestheticV2(nn.Module):
    """Linear head on CLIP ViT-L/14 trained on AVA-style ratings (Schuhmann et al.)."""

    def __init__(
        self,
        clip_id: str = "openai/clip-vit-large-patch14",
        head_path: str | None = None,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.available = False
        self.clip = None
        # Methods: "a linear head on CLIP ViT-L/14".
        self.head = nn.Linear(768, 1)
        try:
            from transformers import CLIPModel

            self.clip = CLIPModel.from_pretrained(clip_id, local_files_only=local_files_only)
            self.clip.eval()
            self.available = True
        except Exception:
            self.clip = None
        path = head_path or str(Path("checkpoints") / "laion_aes_v2.pth")
        if Path(path).is_file():
            state = torch.load(path, map_location="cpu")
            self.head.load_state_dict(state, strict=False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor | None = None, embeddings: torch.Tensor | None = None, **_unused) -> dict[str, torch.Tensor]:
        if embeddings is None:
            if self.clip is None or images is None:
                raise RuntimeError("LAION aesthetic v2 needs CLIP weights or cached embeddings")
            embeddings = self.clip.get_image_features(pixel_values=images)
        embeddings = F.normalize(embeddings, dim=-1)
        score = self.head(embeddings).squeeze(-1)
        return {"appeal_mos": score, "dims": score.new_zeros(score.shape[0], 3)}


class QAlignAesthetic(nn.Module):
    """Wu et al. (2024) five-level aesthetic head, converted to an expected score."""

    LEVELS = (1.0, 2.0, 3.0, 4.0, 5.0)

    def __init__(self, model_id: str = "q-future/one-align", local_files_only: bool = True) -> None:
        super().__init__()
        self.available = False
        self.model = None
        try:
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=local_files_only
            )
            self.model.eval()
            self.available = True
        except Exception:
            self.model = None

    @torch.no_grad()
    def forward(self, images: torch.Tensor, **_unused) -> dict[str, torch.Tensor]:
        if not self.available:
            raise RuntimeError("Q-Align weights are not available locally")
        # The public one-align checkpoint exposes ``score`` for aesthetic prompts.
        if hasattr(self.model, "score"):
            raw = self.model.score(images, task_="aesthetic")
            score = raw if torch.is_tensor(raw) else torch.as_tensor(raw, device=images.device)
        else:
            raise RuntimeError("loaded Q-Align checkpoint has no score() API")
        if score.ndim > 1 and score.shape[-1] == 5:
            prob = torch.softmax(score, dim=-1)
            centers = score.new_tensor(self.LEVELS)
            score = (prob * centers).sum(dim=-1)
        return {"appeal_mos": score.float().reshape(-1), "dims": images.new_zeros(images.shape[0], 3)}
