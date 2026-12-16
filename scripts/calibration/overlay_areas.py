"""把 layout 里所有 *_AREA 区域画到截图上，肉眼核对区域对不对。"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from majsoul_eye.vision import layout  # noqa: E402

img = Image.open(ROOT / "out" / "shot.png").convert("RGB")
W, H = img.size
canvas = img.copy()
pen = ImageDraw.Draw(canvas)

COLORS = {
    "RIVER": "#00ff88",
    "MELD": "#4d9de0",
    "HAND": "#ffd166",
    "SCORE": "#ff6b6b",
    "DORA": "#b46bff",
    "ROUND": "#ff9f1c",
    "HONBA": "#ff9f1c",
    "RIICHI": "#ff9f1c",
    "WIND": "#ff9f1c",
}

names = [n for n in dir(layout) if n.endswith("_AREA")]
for name in sorted(names):
    rect = getattr(layout, name)
    key = next((k for k in COLORS if k in name), None)
    color = COLORS.get(key, "#ffffff")
    x0, y0, x1, y1 = rect.to_pixels(W, H)
    pen.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=3)
    pen.text((x0 + 4, y0 + 3), name.replace("_AREA", ""), fill=color)

out = ROOT / "out" / "areas_overlay.png"
canvas.save(out)
print(f"{len(names)} 个区域 -> {out}")

# 同时打印清单
for name in sorted(names):
    r = getattr(layout, name)
    x0, y0, x1, y1 = r.to_pixels(W, H)
    print(f"  {name:22s} ({x0:4d},{y0:4d})-({x1:4d},{y1:4d})  {x1-x0:4d}x{y1-y0:3d}")
