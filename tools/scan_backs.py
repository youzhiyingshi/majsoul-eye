"""全图扫描牌背（用宝牌区采样到的牌背色），列出所有牌背位置。
用来定位暗杠到底在画面的哪个位置。
"""

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detect  # noqa: E402
import extract as E  # noqa: E402
import layout  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "shot5"
img = Image.open(ROOT / "out" / f"{name}.png").convert("RGB")
W, H = img.size

color = E.sample_tileback_color(img)
print(f"{name}: 牌背采样色 = {color}")

mask = E.tileback_mask_color(img, color, tol=48)
comp = detect.label_components(detect.open4(mask, 1))
big = [(x0, y0, x1, y1, a) for x0, y0, x1, y1, a in comp
       if (x1 - x0 + 1) >= 40 and (y1 - y0 + 1) >= 40]
print(f"牌背色的大块（≥40x40）：{len(big)} 个")
for x0, y0, x1, y1, a in sorted(big, key=lambda c: (c[1] // 120, c[0])):
    w, h = x1 - x0 + 1, y1 - y0 + 1
    fill = a / (w * h)
    if fill < 0.35:
        continue
    print(f"  ({x0:4d},{y0:4d})-({x1:4d},{y1:4d})  {w:3d}x{h:3d}  fill={fill:.2f}")
