"""scripts/calibration/quad_preview.py —— 用四边形把三家手牌区"拍平"成标准横排，出图核对

用途：确认 `layout.py` 里的三个 `*_HAND_AREA` 四边形量得对不对，
以及校正以后牌列是不是真的变成"等距横排"。这一步必须人眼过一遍——
四边形只要偏一点，拍平后牌是歪的，后面的牌距/缝隙全都不准。

    python scripts/calibration/quad_preview.py --img probe/quad/top.webp
    python scripts/calibration/quad_preview.py --img probe/quad/left.webp --seat left --scale 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from majsoul_eye.state import opp_motion as OM  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--seats", nargs="+", default=["top", "left", "right"])
    ap.add_argument("--scale", type=float, default=0.5, help="采样分辨率（0.5 = 半分辨率）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--zoom", type=int, default=3)
    args = ap.parse_args()

    im = Image.open(args.img).convert("RGB")
    rgb = np.asarray(im)
    W, H = im.size
    rows = {}
    for seat in args.seats:
        qr = OM.QuadRow(seat, W, H, scale=args.scale)
        warped = qr.warp(rgb, bgra=False)
        rows[seat] = warped

        geom = OM.calibrate([rows[seat]] * 40, seat, vertical=False,
                            tail_hint=(-1.0, 0.0))
        st = OM.read(rows[seat], geom)
        print(f"{seat:5s} 校正后 {qr.w}×{qr.h}  bbox={qr.bbox}")
        print(f"      {geom}")
        print(f"      {st}")

    gap = 10
    w = max(r.shape[1] for r in rows.values())
    h = sum(r.shape[0] + gap for r in rows.values())
    canvas = np.zeros((h, w), np.uint8)
    y = 0
    for seat in args.seats:
        r = rows[seat]
        canvas[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0] + gap
    out = Path(args.out) if args.out else ROOT / "probe" / "quad" / "_rows.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pic = Image.fromarray(canvas).resize((w * args.zoom, h * args.zoom), Image.NEAREST)
    pic.save(out)
    print(f"出图 -> {out}  ({pic.width}×{pic.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
