"""Compute the 27 handcrafted descriptors for a directory of interiors."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from hymt.config import load_config
from hymt.features.extract import DescriptorExtractor

log = logging.getLogger("hymt.extract")


def collect_images(root: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = [p for p in root.rglob("*") if p.suffix.lower() in exts]
    return sorted(files)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract 27 computational-aesthetic descriptors")
    p.add_argument("--config", default=None)
    p.add_argument("--images", required=True, help="directory of interior photographs")
    p.add_argument("--out", required=True, help="output CSV")
    p.add_argument("--no-segformer", action="store_true")
    p.add_argument("--no-sam", action="store_true")
    p.add_argument("--sam-checkpoint", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config) if args.config else {}
    feat_cfg = cfg.get("features", {})
    extractor = DescriptorExtractor(
        use_segformer=not args.no_segformer and bool(feat_cfg.get("segformer", True)),
        use_sam=False if args.no_sam else bool(feat_cfg.get("sam", True)),
        sam_checkpoint=args.sam_checkpoint or feat_cfg.get("sam_checkpoint"),
    )
    files = collect_images(Path(args.images))
    log.info("extracting descriptors for %d images", len(files))
    table = extractor.extract_table([str(p) for p in files])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main(sys.argv[1:])
