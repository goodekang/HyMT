"""Optional ADE20K SegFormer and SAM / YOLO mask helpers.

The Methods compute natural-light fraction, wall lightness, ceiling / floor
visibility, greenery and object counts from Segment Anything masks classified
by CLIP prompts, plus an ADE20K-trained scene parser for walls, ceiling and
floor. Both backends are optional: if the weights are not on disk the
geometric fallbacks in ``space.py`` / ``content.py`` are used instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

ADE20K_WINDOW = ("windowpane", "skylight")
ADE20K_WALL = ("wall",)
ADE20K_CEIL = ("ceiling",)
ADE20K_FLOOR = ("floor", "rug")
ADE20K_GREEN = ("plant", "flower")

CLIP_WINDOW_PROMPTS = (
    "a photo of a window",
    "a photo of a skylight",
    "a photo of a glazed door",
)
CLIP_LOOSE_PROMPTS = (
    "books on a surface",
    "a decorative object",
    "a small appliance",
    "folded textiles",
    "tableware",
    "cables",
)

# Loose objects removed in the decluttering experiment (Methods).
LOOSE_COCO = {
    "book", "vase", "bottle", "cup", "bowl", "wine glass", "fork", "knife",
    "spoon", "potted plant", "clock", "remote", "cell phone", "teddy bear",
    "scissors", "hair drier", "toothbrush", "handbag", "backpack", "umbrella",
    "tie", "suitcase", "banana", "apple", "orange", "sandwich", "pizza",
    "donut", "cake", "toaster",
}


@dataclass
class SceneMasks:
    labels: np.ndarray | None = None
    id2label: dict[int, str] = field(default_factory=dict)
    sam_masks: list[np.ndarray] = field(default_factory=list)
    sam_areas: list[float] = field(default_factory=list)
    window_mask: np.ndarray | None = None
    loose_mask: np.ndarray | None = None
    loose_names: list[str] = field(default_factory=list)

    @property
    def h(self) -> int:
        if self.labels is not None:
            return int(self.labels.shape[0])
        if self.sam_masks:
            return int(self.sam_masks[0].shape[0])
        return 0

    @property
    def w(self) -> int:
        if self.labels is not None:
            return int(self.labels.shape[1])
        if self.sam_masks:
            return int(self.sam_masks[0].shape[1])
        return 0

    def class_mask(self, names: Iterable[str]) -> np.ndarray | None:
        if self.labels is None:
            return None
        wanted = {k for k, v in self.id2label.items() if v in set(names)}
        if not wanted:
            return None
        return np.isin(self.labels, list(wanted))


def _pick_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@lru_cache(maxsize=1)
def _load_segformer(model_id: str = "nvidia/segformer-b5-finetuned-ade-640-640"):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    device = _pick_device()
    processor = SegformerImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id, local_files_only=True)
    model.to(device).eval()
    return processor, model, device


def try_segformer(bgr: np.ndarray) -> SceneMasks:
    """ADE20K SegFormer-B5. Never downloads; missing cache returns empty masks."""
    try:
        processor, model, device = _load_segformer()
    except Exception:
        return SceneMasks()
    import torch

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    inputs = processor(images=rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        up = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )[0]
        labels = up.argmax(0).cpu().numpy().astype(np.int32)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return SceneMasks(labels=labels, id2label=id2label)


def try_sam_masks(bgr: np.ndarray, checkpoint: str | None = None) -> SceneMasks:
    """Segment Anything automatic mask generation if a local checkpoint exists."""
    ckpt = checkpoint or str(Path.home() / ".cache" / "sam" / "sam_vit_h.pth")
    if not Path(ckpt).is_file():
        return SceneMasks()
    try:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    except ImportError:
        return SceneMasks()
    import torch

    device = _pick_device()
    sam = sam_model_registry["vit_h"](checkpoint=ckpt)
    sam.to(device)
    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=16,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=int(0.005 * bgr.shape[0] * bgr.shape[1]),
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raw = generator.generate(rgb)
    masks = [m["segmentation"].astype(bool) for m in raw]
    areas = [float(m["area"]) / (bgr.shape[0] * bgr.shape[1]) for m in raw]
    del sam
    if device == "cuda":
        torch.cuda.empty_cache()
    return SceneMasks(sam_masks=masks, sam_areas=areas)


def try_yolo_objects(bgr: np.ndarray) -> tuple[int, np.ndarray | None, list[str]]:
    """Optional YOLO11-seg fallback for object count and loose-object union."""
    try:
        from ultralytics import YOLO
    except ImportError:
        return 0, None, []
    try:
        model = YOLO("yolo11x-seg.pt")
    except Exception:
        return 0, None, []
    result = model.predict(bgr, imgsz=640, conf=0.25, verbose=False, retina_masks=True)[0]
    names = [model.names[int(c)] for c in result.boxes.cls] if result.boxes is not None else []
    h, w = result.orig_shape
    union = np.zeros((h, w), np.uint8)
    loose = []
    if result.masks is not None:
        for k, name in enumerate(names):
            if name not in LOOSE_COCO:
                continue
            m = cv2.resize(result.masks.data[k].cpu().numpy(), (w, h)) > 0.5
            union[m] = 255
            loose.append(name)
    return len(names), union, sorted(set(loose))


@lru_cache(maxsize=1)
def _load_clip_for_prompts(model_id: str = "openai/clip-vit-large-patch14"):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = _pick_device()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    model = CLIPModel.from_pretrained(model_id, local_files_only=True)
    model.to(device).eval()
    return processor, model, device


def _mask_crop(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if ys.size < 20:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def classify_sam_masks(
    bgr: np.ndarray,
    masks: list[np.ndarray],
    positive: tuple[str, ...],
    negative: tuple[str, ...] = (),
) -> list[bool]:
    """CLIP-prompt classification of SAM regions (Methods: window / loose objects)."""
    if not masks:
        return []
    try:
        processor, model, device = _load_clip_for_prompts()
    except Exception:
        return [False] * len(masks)
    import torch

    texts = list(positive) + list(negative)
    text = processor(text=texts, return_tensors="pt", padding=True)
    text = {k: v.to(device) for k, v in text.items()}
    with torch.no_grad():
        text_feat = torch.nn.functional.normalize(model.get_text_features(**text), dim=-1)
    hits = []
    n_pos = len(positive)
    for mask in masks:
        rgb = _mask_crop(bgr, mask)
        if rgb is None:
            hits.append(False)
            continue
        from PIL import Image

        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            img_feat = torch.nn.functional.normalize(model.get_image_features(**inputs), dim=-1)
            sim = (img_feat @ text_feat.T).squeeze(0)
        best = int(sim.argmax().item())
        hits.append(best < n_pos and float(sim[best]) > 0.18)
    return hits


def union_masks(masks: list[np.ndarray], keep: list[bool]) -> np.ndarray | None:
    chosen = [m for m, k in zip(masks, keep) if k]
    if not chosen:
        return None
    out = np.zeros_like(chosen[0], dtype=bool)
    for m in chosen:
        out |= m.astype(bool)
    return out


def annotate_sam_prompts(bgr: np.ndarray, scene: SceneMasks) -> SceneMasks:
    """Label SAM masks as glazing or loose objects with CLIP prompts."""
    if not scene.sam_masks:
        return scene
    window_hits = classify_sam_masks(
        bgr,
        scene.sam_masks,
        positive=CLIP_WINDOW_PROMPTS,
        negative=("a photo of a wall", "a photo of furniture", "a photo of a floor"),
    )
    loose_hits = classify_sam_masks(
        bgr,
        scene.sam_masks,
        positive=CLIP_LOOSE_PROMPTS,
        negative=("a photo of built-in furniture", "a photo of architecture", "a photo of a light fixture"),
    )
    scene.window_mask = union_masks(scene.sam_masks, window_hits)
    scene.loose_mask = union_masks(scene.sam_masks, loose_hits)
    scene.loose_names = [CLIP_LOOSE_PROMPTS[0]] if scene.loose_mask is not None and scene.loose_mask.any() else []
    return scene
