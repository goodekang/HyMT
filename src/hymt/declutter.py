"""Controlled decluttering: SAM / YOLO loose-object masks + SD inpainting."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from hymt.constants import DECLUTTER_PROMPT, N_DECLUTTER_PAIRS
from hymt.config import load_config
from hymt.data import resolve_device
from hymt.engine import load_checkpoint, model_forward
from hymt.features.segment import annotate_sam_prompts, try_sam_masks, try_yolo_objects
from hymt.metrics import cohen_kappa_2x2, wilson_interval
from hymt.models.build import build_model

log = logging.getLogger("hymt.declutter")
NEGATIVE = "object, clutter, text, watermark, logo, letters, signature, people, distortion, blur"


def loose_object_mask(path: str) -> tuple[np.ndarray, list[str]]:
    """SAM masks classified by CLIP as books / decor / appliances / textiles / tableware / cables."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    scene = try_sam_masks(bgr)
    scene = annotate_sam_prompts(bgr, scene)
    if scene.loose_mask is not None and scene.loose_mask.any():
        return (scene.loose_mask.astype(np.uint8) * 255), scene.loose_names
    _, union, names = try_yolo_objects(bgr)
    if union is None:
        union = np.zeros(bgr.shape[:2], np.uint8)
    return union, names


def inpaint_pair(
    path: str,
    out_dir: Path,
    prompt: str = DECLUTTER_PROMPT,
    seed: int = 2026,
    steps: int = 40,
) -> dict[str, str]:
    bgr = cv2.imread(path)
    mask, names = loose_object_mask(path)
    if mask.max() == 0:
        raise RuntimeError(f"no loose-object mask for {path}")
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
    img512 = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    mask512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
    stem = Path(path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_p = out_dir / f"{stem}_orig.jpg"
    mask_p = out_dir / f"{stem}_mask.png"
    decl_p = out_dir / f"{stem}_declut.jpg"
    cv2.imwrite(str(orig_p), img512, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(mask_p), mask512)

    from diffusers import StableDiffusionInpaintPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        torch_dtype=dtype,
        safety_checker=None,
        local_files_only=True,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    gen = torch.Generator(device).manual_seed(seed)
    pil_img = Image.fromarray(cv2.cvtColor(img512, cv2.COLOR_BGR2RGB))
    pil_mask = Image.fromarray(mask512)
    out = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE,
        image=pil_img,
        mask_image=pil_mask,
        num_inference_steps=steps,
        guidance_scale=7.5,
        generator=gen,
    ).images[0]
    painted = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    soft = cv2.GaussianBlur(mask512, (7, 7), 0)[..., None] / 255.0
    blended = (soft * painted + (1.0 - soft) * img512).astype(np.uint8)
    cv2.imwrite(str(decl_p), blended, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {
        "orig": str(orig_p),
        "mask": str(mask_p),
        "declut": str(decl_p),
        "loose_names": ";".join(names),
    }


@torch.no_grad()
def score_image(model, cfg, path: str, scaler, device) -> float:
    from hymt.infer import infer_image

    out = infer_image(Path(path), Path(cfg["_ckpt"]), cfg, scaler_path=scaler)
    return float(out["appeal"])


def pair_agreement(pairs: pd.DataFrame) -> dict[str, float]:
    """``pairs`` columns: human_pref_declutter (0-1), model_delta."""
    n = len(pairs)
    human_pos = int((pairs["human_pref_declutter"] > 0.5).sum())
    model_pos = int((pairs["model_delta"] > 0).sum())
    agree = int(((pairs["model_delta"] > 0) == (pairs["human_pref_declutter"] > 0.5)).sum())
    lo, hi = wilson_interval(agree, n)
    return {
        "n": n,
        "human_majority_declutter": human_pos,
        "model_higher_declutter": model_pos,
        "agree": agree,
        "agree_rate": agree / n,
        "agree_lo": lo,
        "agree_hi": hi,
        "kappa": cohen_kappa_2x2(n, human_pos, model_pos, agree),
        "mean_human_pref": float(pairs["human_pref_declutter"].mean()),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Declutter interiors or score existing pairs")
    p.add_argument("--config", required=True)
    p.add_argument("--images", nargs="*", default=None)
    p.add_argument("--pairs", default=None, help="CSV with orig/declut paths and human pref")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default="data/processed/declutter")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.out)
    if args.images:
        rows = []
        for path in args.images:
            rec = inpaint_pair(path, out_dir)
            rec["source"] = path
            rows.append(rec)
            log.info("decluttered %s", path)
        pd.DataFrame(rows).to_csv(out_dir / "generated_pairs.csv", index=False)
    if args.pairs and args.ckpt:
        cfg["_ckpt"] = args.ckpt
        pairs = pd.read_csv(args.pairs)
        device = resolve_device("auto")
        model = build_model(cfg).to(device)
        load_checkpoint(Path(args.ckpt), model, map_location=device)
        deltas = []
        for _, row in pairs.iterrows():
            from hymt.data import build_eval_transforms, FeatureScaler
            from hymt.features.extract import extract_descriptors
            from hymt.constants import FEATURE_NAMES
            import json

            scaler_p = Path(cfg.get("data", {}).get("scaler_path", "data/processed/feature_scaler.json"))
            mean, std = (
                (np.zeros(27, np.float32), np.ones(27, np.float32))
                if not scaler_p.is_file()
                else (
                    np.asarray(json.loads(scaler_p.read_text())["mean"], np.float32),
                    np.asarray(json.loads(scaler_p.read_text())["std"], np.float32),
                )
            )
            tf = build_eval_transforms()

            def _score(p):
                from PIL import Image as _Im

                im = tf(_Im.open(p).convert("RGB")).unsqueeze(0).to(device)
                raw = extract_descriptors(p)
                z = torch.from_numpy((np.array([raw[k] for k in FEATURE_NAMES], np.float32) - mean) / std).unsqueeze(0).to(device)
                out = model(images=im, features=z)
                return float(out["appeal_mos"].cpu())

            d = _score(row["declut"]) - _score(row["orig"])
            deltas.append(d)
        pairs = pairs.copy()
        pairs["model_delta"] = deltas
        stats = pair_agreement(pairs)
        pairs.to_csv(out_dir / "scored_pairs.csv", index=False)
        log.info("declutter agreement %.3f (%d/%d) kappa=%.2f", stats["agree_rate"], stats["agree"], stats["n"], stats["kappa"])


if __name__ == "__main__":
    main()
