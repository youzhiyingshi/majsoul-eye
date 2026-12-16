"""draw_areas.py —— 把当前的区域框（四家手牌区 + 副露区）画到一张截图上，肉眼核对。

用法
----
    python scripts/calibration/draw_areas.py --img 图片.png
    python scripts/calibration/draw_areas.py --img 图片.png --out probe/areas.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision import layout  # noqa: E402

#: 手牌区：绿；副露区：橙；牌河区：蓝
HANDS = {"top": layout.TOP_HAND_AREA, "left": layout.LEFT_HAND_AREA,
         "right": layout.RIGHT_HAND_AREA, "self": layout.SELF_HAND_AREA}
MELDS = {}
for _k in ("top", "left", "right", "self"):
    _a = getattr(layout, f"{_k.upper()}_MELD_AREA", None)
    if _a is not None:
        MELDS[_k] = _a
RIVERS = {}
for _k in ("top", "left", "right", "self"):
    _a = getattr(layout, f"{_k.upper()}_RIVER_AREA", None)
    if _a is not None:
        RIVERS[_k] = _a


def poly(area, w: int, h: int) -> list[tuple[float, float]]:
    p = area.to_pixels(w, h)
    return [(p[i] * 1.0, p[i + 1] * 1.0) for i in range(0, 8, 2)]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="把手牌/副露/牌河区画到截图上")
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=4, help="线宽")
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    W, H = img.size
    dr = ImageDraw.Draw(img)

    def draw(area, color, label, width=None):
        pts = poly(area, W, H)
        dr.line(pts + [pts[0]], fill=color, width=width or args.width)
        dr.text((pts[0][0] + 4, pts[0][1] + 2), label, fill=color)

    for k, a in RIVERS.items():
        draw(a, (70, 140, 255), f"river_{k}", width=2)
    for k, a in MELDS.items():
        draw(a, (255, 150, 0), f"meld_{k}", width=2)
    for k, a in HANDS.items():
        draw(a, (0, 255, 90), f"hand_{k}")

    out = Path(args.out) if args.out else (REPO / "probe" / "areas.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    # 坐标也打出来，方便直接改 layout.py
    print(f"[ok] {out}")
    for k, a in HANDS.items():
        pts = poly(a, W, H)
        print(f"  hand_{k}: " + " ".join(f"({x:.0f},{y:.0f})" for x, y in pts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
