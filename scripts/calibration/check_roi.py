"""检查：四家牌河的 ROI 有没有把牌切掉（牌块贴到 ROI 边界就是被切了）。"""

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from majsoul_eye.vision import detect, layout  # noqa: E402

img = Image.open(ROOT / "out" / "shot.png").convert("RGB")
W, H = img.size

for seat in ("self", "top", "left", "right"):
    roi = getattr(layout, f"{seat.upper()}_RIVER_ROI")
    x0, y0, x1, y1 = roi.to_pixels(W, H)
    boxes = detect.find_blocks(img, roi)
    if len(boxes) >= 3:
        areas = sorted(b.width * b.height for b in boxes)
        med = areas[len(areas) // 2]
        boxes = [b for b in boxes if b.width * b.height >= med * 0.45]

    touch = []
    for b in boxes:
        edges = []
        if b.x0 - x0 <= 1:
            edges.append("左")
        if x1 - b.x1 <= 1:
            edges.append("右")
        if b.y0 - y0 <= 1:
            edges.append("上")
        if y1 - b.y1 <= 1:
            edges.append("下")
        if edges:
            touch.append((b, "+".join(edges)))

    print(f"=== {seat}  ROI({x0},{y0})-({x1},{y1})  {len(boxes)} 块 ===")
    if touch:
        for b, e in touch:
            print(f"  ! 贴{e}边: {b}")
    else:
        print("  ROI 没有切到牌")
    # 顺便给出建议的扩张量
    if boxes:
        print(f"  牌的包围盒: x {min(b.x0 for b in boxes)}-{max(b.x1 for b in boxes)}, "
              f"y {min(b.y0 for b in boxes)}-{max(b.y1 for b in boxes)}")
    print()
