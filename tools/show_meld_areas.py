"""把三个副露区连同检测框一起裁出来，看扫描范围到底在哪。"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detect  # noqa: E402
import extract as E  # noqa: E402
import layout  # noqa: E402

img = Image.open(ROOT / "out" / "shot2.png").convert("RGB")
W, H = img.size

for seat in ("top", "left", "right", "self"):
    cfg = E.SEATS[seat]
    roi = getattr(layout, cfg["meld"])
    x0, y0, x1, y1 = roi.to_pixels(W, H)
    # 往外留 40 像素边，看清框外面是什么
    pad = 60
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
    crop = img.crop((cx0, cy0, cx1, cy1)).copy()

    pen = ImageDraw.Draw(crop)
    pen.rectangle([x0 - cx0, y0 - cy0, x1 - cx0 - 1, y1 - cy0 - 1],
                  outline="#ff0000", width=3)
    boxes = detect.find_blocks(img, roi)
    for b in boxes:
        pen.rectangle([b.x0 - cx0, b.y0 - cy0, b.x1 - cx0 - 1, b.y1 - cy0 - 1],
                      outline="#00ff88", width=1)

    S = min(2, 1400 // max(1, crop.width)) or 1
    out = ROOT / "out" / f"meldarea_{seat}.png"
    crop.resize((crop.width * S, crop.height * S), Image.LANCZOS).save(out)
    print(f"{seat}: ROI ({x0},{y0})-({x1},{y1})  检出 {len(boxes)} 块 -> {out.name}  {crop.size}x{S}")
