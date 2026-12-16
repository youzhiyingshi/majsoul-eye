"""在一帧里找出所有"牌背"色块，按位置聚成几组，看每家手牌落在哪。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

import detect  # noqa: E402
import extract as E  # noqa: E402
import layout  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "f_0001"
path = Path(__file__).resolve().parent.parent / "out" / "vid" / f"{name}.jpg"
img = Image.open(path).convert("RGB")

color = E.sample_tileback_color(img)
print(f"{name}: 牌背采样色 {color}")
mask = E.tileback_mask_color(img, color)
boxes = detect.find_blocks(img, layout.Rect(0, 0, 1, 1), mask=mask)
boxes = [b for b in boxes if b.width >= 12 and b.height >= 12]
print(f"牌背块 {len(boxes)} 个\n")

# 按象限粗分
def quadrant(b):
    cx, cy = b.center
    if cy < 380:
        return "上(对家)"
    if cy > 780:
        return "下(自家)"
    return "左(上家)" if cx < 960 else "右(下家)"

groups: dict[str, list] = {}
for b in boxes:
    groups.setdefault(quadrant(b), []).append(b)

for q in ("上(对家)", "下(自家)", "左(上家)", "右(下家)"):
    g = sorted(groups.get(q, []), key=lambda b: (b.y0, b.x0))
    if not g:
        print(f"{q}: 无")
        continue
    print(f"{q}: {len(g)} 块")
    for b in g:
        print(f"    x{b.x0:4d}-{b.x1:4d} y{b.y0:4d}-{b.y1:4d}  {b.width:3d}x{b.height:3d}")
