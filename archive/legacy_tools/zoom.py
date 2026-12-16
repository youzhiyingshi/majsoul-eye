"""临时：把某个区域放大两倍画出来，带像素标尺，方便肉眼读数。"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
x0, y0, x1, y1 = (int(v) for v in args[:4])
name = args[4] if len(args) > 4 else "crop"

img = Image.open(ROOT / "out" / "shot.png").convert("RGB").resize((1280, 720), Image.LANCZOS)
crop = img.crop((x0, y0, x1, y1))
S = 2
big = crop.resize((crop.width * S, crop.height * S), Image.LANCZOS)
pen = ImageDraw.Draw(big)

# 每 20 源像素一条细线，每 100 标一次数字
for x in range(0, crop.width + 1, 20):
    sx = x * S
    col = (255, 80, 80) if (x0 + x) % 100 == 0 else (0, 140, 0)
    pen.line([(sx, 0), (sx, big.height)], fill=col, width=1)
    if (x0 + x) % 100 == 0:
        pen.text((sx + 2, 2), str(x0 + x), fill=(255, 255, 0))
for y in range(0, crop.height + 1, 20):
    sy = y * S
    col = (255, 80, 80) if (y0 + y) % 100 == 0 else (0, 140, 0)
    pen.line([(0, sy), (big.width, sy)], fill=col, width=1)
    if (y0 + y) % 100 == 0:
        pen.text((2, sy + 1), str(y0 + y), fill=(255, 255, 0))

out = ROOT / "out" / f"_zoom_{name}.png"
big.save(out)
print(f"{out}  ({big.width}x{big.height})  源区域 x {x0}-{x1} y {y0}-{y1}")
