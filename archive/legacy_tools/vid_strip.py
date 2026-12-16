"""从视频帧里裁某个区域，把若干帧竖着拼起来对比（看动画/看某家手牌变化）。

用法：
    python tools/vid_strip.py --box 340 10 1360 120 --frames 60 70 76 80 90
    python tools/vid_strip.py --box 1500 150 1830 800 --frames 60 70 76 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--frames", nargs="+", type=int, required=True)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "out" / "vid_strip.png"))
    args = ap.parse_args()

    d = ROOT / "out" / "vid"
    x0, y0, x1, y1 = args.box
    tiles = []
    for n in args.frames:
        p = d / f"f_{n:04d}.jpg"
        if not p.exists():
            print(f"缺帧 {p.name}")
            continue
        im = Image.open(p).convert("RGB").crop((x0, y0, x1, y1))
        im = im.resize((int(im.width * args.scale), int(im.height * args.scale)), Image.LANCZOS)
        tiles.append((n, im))
    if not tiles:
        return 1

    w = max(t[1].width for t in tiles)
    h = sum(t[1].height + 18 for t in tiles) + 4
    sheet = Image.new("RGB", (w + 8, h), (18, 18, 22))
    pen = ImageDraw.Draw(sheet)
    y = 4
    for n, im in tiles:
        sheet.paste(im, (4, y))
        pen.text((6, y + im.height + 2), f"frame {n}", fill=(255, 220, 120))
        y += im.height + 18
    sheet.save(args.out)
    print(f"{len(tiles)} 帧 -> {args.out}  ({sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
