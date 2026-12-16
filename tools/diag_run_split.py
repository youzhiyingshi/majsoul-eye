"""诊断：看某个副露区在 _keep_main_run 之前/之后的牌块。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

import extract as E  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "shot14"
seat = sys.argv[2] if len(sys.argv) > 2 else "left"

img = Image.open(Path(__file__).resolve().parent.parent / "out" / f"{name}.png").convert("RGB")
cfg = E.SEATS[seat]
axis = cfg["meld_axis"]
key = (lambda b: b.center[0]) if axis == "x" else (lambda b: b.center[1])

boxes = E._blocks(img, cfg["meld"], with_backs=False)
ordered = sorted(boxes, key=key)
print(f"{name} / {seat}: _blocks 检出 {len(ordered)} 块（axis={axis}）")
med = sorted((b.width if axis == "x" else b.height) for b in ordered)[len(ordered) // 2] if ordered else 0
print(f"  中位尺寸 {med}，断开阈值 {med * 2}")
prev = None
for i, b in enumerate(ordered):
    gap = "" if prev is None else f"gap={abs(key(b) - key(prev)):6.1f}"
    print(f"  #{i:2d} x{b.x0:4d}-{b.x1:4d} y{b.y0:4d}-{b.y1:4d} {b.width:3d}x{b.height:3d}  {gap}")
    prev = b

kept = E._keep_main_run(ordered, axis)
print(f"\n_keep_main_run 之后剩 {len(kept)} 块")
