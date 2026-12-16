"""把 areas.json 里每个区域从它自己的标注图里裁出来，拼成一张总览，肉眼核对。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
AREA = ROOT / "data" / "calibration" / "area"

areas = json.loads((ROOT / "out" / "areas.json").read_text(encoding="utf-8"))

THUMB_W = 260
items = []
for name, info in areas.items():
    src = AREA / f"{name}.png"
    if not src.exists():
        continue
    im = Image.open(src).convert("RGB")
    x0, y0, x1, y1 = info["px"]
    crop = im.crop((x0, y0, x1, y1))
    scale = THUMB_W / crop.width
    crop = crop.resize((THUMB_W, max(1, int(crop.height * scale))), Image.LANCZOS)
    items.append((f"{name} {crop.width}x{crop.height}", crop))

if not items:
    print("没有可裁的区域")
    raise SystemExit(1)

cols = 4
pad, label_h = 6, 16
col_w = THUMB_W + pad
row_h = max(im.height for _n, im in items) + pad + label_h
rows = (len(items) + cols - 1) // cols
sheet = Image.new("RGB", (cols * col_w + pad, rows * row_h + pad), (22, 22, 26))
pen = ImageDraw.Draw(sheet)
for i, (name, im) in enumerate(items):
    r, c = divmod(i, cols)
    x = pad + c * col_w
    y = pad + r * row_h
    sheet.paste(im, (x, y))
    pen.text((x, y + im.height + 2), name, fill=(210, 210, 210))

out = ROOT / "out" / "areas_preview.png"
sheet.save(out)
print(f"{len(items)} 个区域 -> {out}  ({sheet.width}x{sheet.height})")
