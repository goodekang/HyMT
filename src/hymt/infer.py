"""Forward a single interior photograph through a trained HyMT checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hymt.config import load_config
from hymt.constants import FEATURE_NAMES
from hymt.data import build_eval_transforms, dataset_image_settings
from hymt.engine import load_checkpoint
from hymt.features.extract import extract_descriptors
from hymt.metrics import distribution_entropy
from hymt.models.build import build_model

log = logging.getLogger("hymt.infer")


def _load_scaler(path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    if path is not None and path.is_file():
        blob = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(blob["mean"], dtype=np.float32), np.asarray(blob["std"], dtype=np.float32)
    return np.zeros(len(FEATURE_NAMES), dtype=np.float32), np.ones(len(FEATURE_NAMES), dtype=np.float32)


def infer_image(
    image_path: Path,
    ckpt: Path,
    cfg: dict,
    scaler_path: Path | None = None,
    embedding_path: Path | None = None,
    labels: dict | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    load_checkpoint(ckpt, model, map_location=device)
    model.eval()

    img = dataset_image_settings(cfg)
    tf = build_eval_transforms(img["image_size"], img["normalize"])
    with Image.open(image_path) as im:
        image = tf(im.convert("RGB")).unsqueeze(0).to(device)

    feats_raw = extract_descriptors(image_path, use_segformer=True, use_sam=True)
    mean, std = _load_scaler(scaler_path)
    feat_vec = np.array([feats_raw[k] for k in FEATURE_NAMES], dtype=np.float32)
    feat_z = torch.from_numpy((feat_vec - mean) / std).unsqueeze(0).to(device)

    embeddings = None
    if embedding_path is not None and embedding_path.is_file():
        embeddings = torch.from_numpy(np.load(embedding_path).astype(np.float32).reshape(1, -1)).to(device)

    with torch.no_grad():
        out = model(images=image, features=feat_z, embeddings=embeddings)

    result = {
        "image_id": image_path.name,
        "appeal": float(out["appeal_mos"].cpu()),
        "coherence": float(out["dims"][0, 0].cpu()),
        "fascination": float(out["dims"][0, 1].cpu()),
        "hominess": float(out["dims"][0, 2].cpu()),
        "gate_handcrafted": float(out["gate_handcrafted"][0].cpu()) if "gate_handcrafted" in out else None,
        "descriptors": feats_raw,
    }
    if "appeal_prob" in out:
        prob = out["appeal_prob"].cpu().numpy()
        result["appeal_prob"] = [float(x) for x in prob[0]]
        result["pred_entropy"] = float(distribution_entropy(prob)[0])
    if labels:
        if "appeal_mos" in labels:
            result["appeal_mos"] = float(labels["appeal_mos"])
            result["appeal_abs_err"] = abs(result["appeal"] - result["appeal_mos"])
        for key in ("coherence_mos", "fascination_mos", "hominess_mos"):
            if key in labels:
                result[key] = float(labels[key])
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HyMT single-image inference")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--scaler", default="data/processed/feature_scaler.json")
    p.add_argument("--embedding", default=None)
    p.add_argument("--mos", type=float, default=None, help="optional human appeal MOS to print a residual")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    labels = {"appeal_mos": args.mos} if args.mos is not None else None
    result = infer_image(
        Path(args.image),
        Path(args.ckpt),
        cfg,
        scaler_path=Path(args.scaler),
        embedding_path=Path(args.embedding) if args.embedding else None,
        labels=labels,
    )
    printable = {k: v for k, v in result.items() if k != "descriptors"}
    print(json.dumps(printable, indent=2))
    log.info(
        "%s  appeal=%.3f  coh=%.3f  fas=%.3f  hom=%.3f",
        result["image_id"],
        result["appeal"],
        result["coherence"],
        result["fascination"],
        result["hominess"],
    )


if __name__ == "__main__":
    main(sys.argv[1:])
