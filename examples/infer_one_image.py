"""Score one interior photograph with a trained HyMT checkpoint.

Default image is the high-appeal living-room example used in the manuscript
figure of representative photographs (Places365_val_00017892.jpg).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hymt.config import load_config
from hymt.infer import infer_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HyMT one-image demo")
    p.add_argument("--config", default=str(ROOT / "configs" / "hymt" / "main.yaml"))
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "hymt_seed42" / "best.pt"))
    p.add_argument(
        "--image",
        default=str(ROOT.parent / "data" / "places365_val" / "living_room" / "Places365_val_00017892.jpg"),
    )
    p.add_argument("--scaler", default=str(ROOT / "data" / "processed" / "feature_scaler.json"))
    p.add_argument("--mos", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    result = infer_image(
        Path(args.image),
        Path(args.ckpt),
        cfg,
        scaler_path=Path(args.scaler),
        labels={"appeal_mos": args.mos} if args.mos is not None else None,
    )
    print(f"{result['image_id']}")
    print(f"  appeal      {result['appeal']:.3f}")
    print(f"  coherence   {result['coherence']:.3f}")
    print(f"  fascination {result['fascination']:.3f}")
    print(f"  hominess    {result['hominess']:.3f}")
    if result.get("gate_handcrafted") is not None:
        print(f"  gate (handcrafted share) {result['gate_handcrafted']:.3f}")
    if "appeal_mos" in result:
        print(f"  |error|     {result['appeal_abs_err']:.3f}")


if __name__ == "__main__":
    main()
