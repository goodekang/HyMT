"""Places365 / ADE20K interior curation used to build the rating corpus."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hymt.constants import CANDIDATES_PER_ROOM, MIN_SHORT_SIDE, PHASH_HAMMING_MAX, ROOM_TYPES

log = logging.getLogger("hymt.curate")


def perceptual_hash(bgr: np.ndarray, hash_size: int = 16) -> int:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    bits = small > small.mean()
    acc = 0
    for bit in bits.ravel():
        acc = (acc << 1) | int(bit)
    return acc


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def looks_like_photograph(bgr: np.ndarray) -> bool:
    """Reject obvious renders / drawings / collages via simple statistics."""
    h, w = bgr.shape[:2]
    if min(h, w) < MIN_SHORT_SIDE:
        return False
    # Palette-quantised drawings have very few unique colours.
    q = (bgr.astype(np.uint16) // 32).reshape(-1, 3)
    n_col = len({(int(r), int(g), int(b)) for r, g, b in q[::17]})
    if n_col < 40:
        return False
    return True


def text_dominated(bgr: np.ndarray) -> bool:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(g, 80, 160)
    return float((edges > 0).mean()) > 0.28 and g.std() > 70


def people_present(bgr: np.ndarray) -> bool:
    try:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, w = hog.detectMultiScale(bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
        return len(rects) > 0
    except cv2.error:
        return False


def curate_directory(root: Path, room_type: str, limit: int = CANDIDATES_PER_ROOM) -> pd.DataFrame:
    files = sorted(p for p in root.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    hashes: list[int] = []
    for path in files:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        flags = {
            "short_side_ok": min(bgr.shape[:2]) >= MIN_SHORT_SIDE,
            "is_photo": looks_like_photograph(bgr),
            "not_text": not text_dominated(bgr),
            "no_people": not people_present(bgr),
        }
        ph = perceptual_hash(bgr)
        near_dup = any(hamming(ph, h) <= PHASH_HAMMING_MAX for h in hashes)
        keep = all(flags.values()) and not near_dup
        if keep:
            hashes.append(ph)
        rows.append(
            {
                "image_id": path.name,
                "path": str(path),
                "room_type": room_type,
                "keep": keep,
                "near_duplicate": near_dup,
                **flags,
            }
        )
        if sum(r["keep"] for r in rows) >= limit:
            break
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter Places365 / ADE20K interior candidates")
    p.add_argument("--images", required=True, help="directory that contains one folder per room type")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    root = Path(args.images)
    frames = []
    for room in ROOM_TYPES:
        folder = root / room
        if not folder.is_dir():
            log.warning("missing room folder %s", folder)
            continue
        frames.append(curate_directory(folder, room))
        log.info("%s kept %d", room, int(frames[-1]["keep"].sum()))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    log.info("wrote %s (%d kept)", out, int(table["keep"].sum()) if len(table) else 0)


if __name__ == "__main__":
    main()
