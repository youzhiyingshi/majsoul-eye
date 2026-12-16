"""calibrate.py —— 把 layout.py 里定义的区域画到真实截图上。

这个文件是**课程提供的样板**，不用你写。你只需要写 `layout.py`，
然后反复跑它、看图、改数字。

用法：

    python calibrate.py                 # 抓屏（雀魂需在前台）→ out/calib.png
    python calibrate.py --img shot.png  # 用已有图片 → out/calib.png
    python calibrate.py --grid          # 额外把每个区域内部按 6x3 / 14x1 画格子

它做的事：
    1. 找雀魂窗口，抓客户区（找不到就抓全屏）
    2. 调 layout.normalize() 归一到 1280×720
    3. 遍历 layout 里所有 Rect / Quad 常量，画上去
    4. 存 out/calib.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from majsoul_eye.vision import layout  # noqa: E402

OUT = ROOT / "out"

# 每类区域一个颜色；名字里带 RIVER 的用暖色，其余用冷色
COLOR_RIVER = "#ff9f1c"
COLOR_HAND = "#2ec4b6"
COLOR_DRAWN = "#ff2e63"      # 摸牌：亮红，在浅色牌面上也看得见
COLOR_MELD = "#4d9de0"
COLOR_DORA = "#b46bff"
COLOR_DEFAULT = "#ff2e63"


def grab() -> Image.Image:
    """抓雀魂窗口客户区；找不到就抓全屏。"""
    try:
        from majsoul_eye.capture import winfind
        from PIL import ImageGrab

        win = winfind.find_majsoul()
        if win is not None:
            print(f"抓窗口: {win.title!r} {win.width}x{win.height}")
            return ImageGrab.grab(bbox=win.bbox, all_screens=False).convert("RGB")
        print("没找到雀魂窗口，改抓全屏")
    except Exception as exc:
        print(f"抓窗口失败（{exc}），改抓全屏")
    from PIL import ImageGrab

    return ImageGrab.grab(all_screens=False).convert("RGB")


def color_of(name: str) -> str:
    if "DRAWN" in name:
        return COLOR_DRAWN
    if "RIVER" in name:
        return COLOR_RIVER
    if "HAND" in name:
        return COLOR_HAND
    if "MELD" in name:
        return COLOR_MELD
    if "DORA" in name:
        return COLOR_DORA
    return COLOR_DEFAULT


def grid_of(name: str) -> tuple[int, int]:
    """按区域名字猜内部网格，只用于画辅助线。"""
    if name.endswith("_ROI"):
        return (1, 1)          # ROI 只是搜索范围，不画内部网格
    if "DRAWN" in name:
        return (1, 1)
    if "HAND" in name:
        # SELF_HAND_13 是 13 张，不是 14 —— 摸牌单独在 SELF_DRAWN 里
        return (13, 1) if "13" in name else (14, 1)
    if "RIVER" in name:
        return (6, 3) if name in ("SELF_RIVER", "TOP_RIVER") else (3, 6)
    if "MELD" in name:
        return (4, 1)
    return (1, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", help="用已有图片代替抓屏")
    ap.add_argument("--grid", action="store_true", help="画内部网格")
    ap.add_argument("--out", default=str(OUT / "calib.png"))
    args = ap.parse_args()

    raw = Image.open(args.img).convert("RGB") if args.img else grab()
    img = layout.normalize(raw)
    print(f"归一化: {raw.size} → {img.size}")

    canvas = img.copy()
    pen = ImageDraw.Draw(canvas)
    W, H = canvas.size

    Rect = getattr(layout, "Rect", None)
    Quad = getattr(layout, "Quad", None)

    found = 0
    rectified: list[tuple[str, Path, int, int]] = []
    for name in sorted(vars(layout)):
        if name.startswith("_"):
            continue
        obj = getattr(layout, name)
        color = color_of(name)

        if Rect is not None and isinstance(obj, Rect):
            l, t, r, b = obj.to_pixels(W, H)
            pen.rectangle([l, t, r - 1, b - 1], outline=color, width=2)
            pen.text((l + 4, t + 2), name, fill=color)
            found += 1
            if args.grid:
                cols, rows = grid_of(name)
                for c in range(1, cols):
                    x = l + (r - l) * c / cols
                    pen.line([(x, t), (x, b)], fill=color, width=1)
                for rw in range(1, rows):
                    y = t + (b - t) * rw / rows
                    pen.line([(l, y), (r, y)], fill=color, width=1)

        elif Quad is not None and isinstance(obj, Quad):
            pts = obj.to_pixels(W, H)
            poly = [(pts[0], pts[1]), (pts[2], pts[3]), (pts[4], pts[5]), (pts[6], pts[7])]
            pen.polygon(poly, outline=color)
            pen.line(poly + [poly[0]], fill=color, width=2)
            pen.text((poly[0][0] + 4, poly[0][1] + 2), name, fill=color)
            found += 1

            # 拍平后单独存一张，网格线画在上面 —— 这张才是验 Quad 准不准的关键
            if args.grid:
                cols, rows = grid_of(name)
                sw, sh = obj.size_hint(W, H)
                cw, ch = sw / cols, sh / rows
                sheet = layout.rectify(img, obj, (sw, sh))
                sp = ImageDraw.Draw(sheet)
                for c in range(1, cols):
                    sp.line([(round(c * cw), 0), (round(c * cw), sheet.height)], fill="#00ff88", width=1)
                for r in range(1, rows):
                    sp.line([(0, round(r * ch)), (sheet.width, round(r * ch))], fill="#00ff88", width=1)
                path = OUT / f"rect_{name}.png"
                sheet.save(path)
                rectified.append((name, path, cols, rows))

    OUT.mkdir(exist_ok=True)
    canvas.save(args.out)
    print(f"画出 {found} 个区域 → {args.out}")
    for nm, pth, cols, rows in rectified:
        print(f"  拍平 {nm}: {cols}列x{rows}行 -> {pth.name}")
    print("打开 calib.png 看框；打开 rect_*.png 看拍平后的网格线是否落在牌缝上。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
