"""tools/crop_frames.py —— 从 out/vid 帧里裁一块、按 2 倍放大、竖着拼起来，带帧号。

临时观察工具（和 vid_strip.py 同类，只是输出到 probe/ 且带像素刻度）。

    python tools/crop_frames.py --box 650 0 1400 140 --frames 1 100 200 338
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--frames", nargs="+", type=int, required=True)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--ruler", type=int, default=50, help="每多少源像素画一条刻度线，0 = 不画")
    ap.add_argument("--out", default=str(ROOT / "probe" / "_crop.png"))
    args = ap.parse_args()

    x0, y0, x1, y1 = args.box
    S = args.scale
    blocks = []
    for n in args.frames:
        p = ROOT / "out" / "vid" / f"f_{n:04d}.jpg"
        if not p.exists():
            print("缺帧", p)
            continue
        im = Image.open(p).convert("RGB").crop((x0, y0, x1, y1))
        im = im.resize((im.width * S, im.height * S), Image.LANCZOS)
        blocks.append((n, im))

    w = max(b.width for _, b in blocks)
    h = sum(b.height + 16 for _, b in blocks)
    sheet = Image.new("RGB", (w, h), (12, 12, 16))
    pen = ImageDraw.Draw(sheet)
    y = 0
    for n, b in blocks:
        sheet.paste(b, (0, y))
        pen.text((4, y + b.height + 1), f"#{n}", fill=(255, 230, 120))
        if args.ruler:
            for x in range(x0 - x0 % args.ruler, x1 + 1, args.ruler):
                sx = (x - x0) * S
                col = (255, 60, 60) if x % (args.ruler * 2) == 0 else (0, 160, 0)
                pen.line([(sx, y), (sx, y + b.height)], fill=col, width=1)
                if x % (args.ruler * 2) == 0 and 0 <= sx < w - 40:
                    pen.text((sx + 1, y + 1), str(x), fill=(255, 255, 0))
        y += b.height + 16
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"{out}  ({sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
