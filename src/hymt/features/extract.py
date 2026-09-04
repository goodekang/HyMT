"""Orchestrate the 27 computational-aesthetic descriptors at 512 px."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hymt.constants import DESCRIPTOR_LONG_SIDE, FEATURE_NAMES
from hymt.features.colour import colour_descriptors
from hymt.features.content import content_descriptors
from hymt.features.imageops import resize_long_side
from hymt.features.light import light_descriptors
from hymt.features.quality import quality_descriptors
from hymt.features.segment import SceneMasks, annotate_sam_prompts, try_sam_masks, try_segformer
from hymt.features.space import space_descriptors
from hymt.features.structure import structure_descriptors


def _read_bgr(path: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr, (int(bgr.shape[0]), int(bgr.shape[1]))


def extract_descriptors(
    path: str | Path,
    use_segformer: bool = True,
    use_sam: bool = True,
    sam_checkpoint: str | None = None,
) -> dict[str, float]:
    native, native_hw = _read_bgr(path)
    bgr = resize_long_side(native, DESCRIPTOR_LONG_SIDE)
    scene = SceneMasks()
    if use_segformer:
        scene = try_segformer(bgr)
    if use_sam:
        sam = try_sam_masks(bgr, checkpoint=sam_checkpoint)
        scene.sam_masks = sam.sam_masks
        scene.sam_areas = sam.sam_areas
        scene = annotate_sam_prompts(bgr, scene)
    out: dict[str, float] = {}
    out.update(light_descriptors(bgr, scene))
    out.update(colour_descriptors(bgr))
    out.update(space_descriptors(bgr, scene, native_hw=native_hw))
    out.update(structure_descriptors(bgr))
    out.update(content_descriptors(bgr, scene))
    out.update(quality_descriptors(bgr, native_hw))
    missing = [k for k in FEATURE_NAMES if k not in out]
    if missing:
        raise RuntimeError(f"descriptor extract missed {missing}")
    return {k: float(out[k]) for k in FEATURE_NAMES}


class DescriptorExtractor:
    def __init__(
        self,
        use_segformer: bool = True,
        use_sam: bool = True,
        sam_checkpoint: str | None = None,
    ) -> None:
        self.use_segformer = use_segformer
        self.use_sam = use_sam
        self.sam_checkpoint = sam_checkpoint

    def __call__(self, path: str | Path) -> dict[str, float]:
        return extract_descriptors(
            path,
            use_segformer=self.use_segformer,
            use_sam=self.use_sam,
            sam_checkpoint=self.sam_checkpoint,
        )

    def extract_table(self, paths: list[str], image_ids: list[str] | None = None) -> pd.DataFrame:
        rows = []
        ids = image_ids or [Path(p).name for p in paths]
        for image_id, path in zip(ids, paths):
            rec = self(path)
            rec["image_id"] = image_id
            rec["path"] = path
            rows.append(rec)
        return pd.DataFrame(rows)
