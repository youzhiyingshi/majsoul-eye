"""把所有副露区（或所有牌河区）的**四边形扫描范围**画到一张图上。

用法：
    python tools/show_scan_areas.py            # 两张都出
    python tools/show_scan_areas.py --img out\\shot2.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import layout  # noqa: E402

MELD_AREAS = [
    ("SELF_MELD_AREA", "自家副露", (255, 209, 102)),
    ("TOP_MELD_AREA", "对家副露", (0, 255, 136)),
    ("LEFT_MELD_AREA", "上家副露", (77, 157, 224)),
    ("RIGHT_MELD_AREA", "下家副露", (180, 107, 255)),
]

RIVER_AREAS = [
    ("SELF_RIVER_AREA", "自家牌河", (255, 209, 102)),
    ("TOP_RIVER_AREA", "对家牌河", (0, 255, 136)),
    ("LEFT_RIVER_AREA", "上家牌河", (77, 157, 224)),
    ("RIGHT_RIVER_AREA", "下家牌河", (180, 107, 255)),
]


def draw_areas(img: Image.Image, spec, title: str) -> Image.Image:
    W, H = img.size
    canvas = img.convert("RGBA")
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)

    for name, label, color in spec:
        area = getattr(layout, name)
        if isinstance(area, layout.Quad):
            p = area.to_pixels(W, H)
            poly = [(p[0], p[1]), (p[2], p[3]), (p[4], p[5]), (p[6], p[7])]
        else:
            x0, y0, x1, y1 = area.to_pixels(W, H)
            poly = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]

        pen.polygon(poly, fill=color + (60,), outline=color + (255,))
        # 描两遍加粗
        pen.line(poly + [poly[0]], fill=color + (255,), width=3)

        # 在四个角上打点，方便看清是不是"四边形"
        for (x, y) in poly:
            pen.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255, 230),
                        outline=color + (255,), width=2)

        lx, ly = min(x for x, _ in poly), min(y for _, y in poly)
        text = f"{label} {name}"
        tw = len(text) * 7
        pen.rectangle([lx, ly - 18, lx + tw + 6, ly - 2], fill=(0, 0, 0, 190))
        pen.text((lx + 3, ly - 16), text, fill=color + (255,))

    out = Image.alpha_composite(canvas, layer).convert("RGB")
    pen2 = ImageDraw.Draw(out)
    pen2.rectangle([0, 0, 640, 26], fill=(0, 0, 0))
    pen2.text((8, 7), title, fill=(255, 255, 255))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", default=str(ROOT / "out" / "shot2.png"))
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    print(f"图像 {img.size}")

    p1 = ROOT / "out" / "scan_meld.png"
    draw_areas(img, MELD_AREAS, "副露区扫描范围（白点=四边形四个角）").save(p1)
    print(f"-> {p1}")

    p2 = ROOT / "out" / "scan_river.png"
    draw_areas(img, RIVER_AREAS, "牌河区扫描范围（白点=四边形四个角）").save(p2)
    print(f"-> {p2}")

    for name, label, _c in MELD_AREAS + RIVER_AREAS:
        a = getattr(layout, name)
        if isinstance(a, layout.Quad):
            p = a.to_pixels(*img.size)
            print(f"  {label:6s} {name:18s} "
                  f"({p[0]},{p[1]}) ({p[2]},{p[3]}) ({p[4]},{p[5]}) ({p[6]},{p[7]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
