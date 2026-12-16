"""probe.py —— ROI 测量工具（课程提供，不用你写）

这是给你"量坐标"用的螺丝刀。它做三件事：

  1. 把截图归一化到 1280×720
  2. 打印一张字符亮度地图（看清牌桌结构）
  3. 量出某个窗口里"牌面像素"的紧包围盒，并直接给出归一化 Rect

用法：

    # 抓一张当前屏幕（需要雀魂在前台）
    python tools/probe.py

    # 用已有的图片
    python tools/probe.py --img out/shot.png

    # 量一个窗口，得到紧包围盒
    python tools/probe.py --img out/shot.png --box 140 580 1150 720

    # 只量不画地图
    python tools/probe.py --img out/shot.png --no-map --box 430 340 900 540

"牌面像素"的判据：灰度 > 180 且 R、G、B 三个通道差值很小（米白色）。
这样可以避开金色的 UI 面板和红色的牌侧壁。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CANONICAL = (1280, 720)
FACE_GRAY = 180          # 牌面灰度下限
FACE_CHROMA = 25         # RGB 通道最大差（越大越"有颜色"）


def load(path: str | None):
    """读图或抓屏，统一归一化到 1280×720。"""
    from PIL import Image, ImageGrab

    if path:
        img = Image.open(path).convert("RGB")
    else:
        img = ImageGrab.grab(all_screens=False).convert("RGB")
    if img.size != CANONICAL:
        img = img.resize(CANONICAL, Image.LANCZOS)
    return img


def face_mask(img):
    """返回 (H, W) 布尔数组：True = 像牌面。"""
    import numpy as np

    a = np.asarray(img, dtype=np.int16)
    g = a.mean(axis=2)
    chroma = a.max(axis=2) - a.min(axis=2)
    return (g > FACE_GRAY) & (chroma < FACE_CHROMA)


def print_map(mask, cols: int = 64, rows: int = 36) -> None:
    """把布尔掩码压成字符地图。"""
    import numpy as np

    H, W = mask.shape
    bh, bw = H // rows, W // cols
    blocks = mask[: rows * bh, : cols * bw].reshape(rows, bh, cols, bw).mean(axis=(1, 3))
    chars = " .:-=+*#%@"
    print("     " + "".join(str((c // 10) % 10) for c in range(cols)))
    for r in range(rows):
        line = "".join(chars[min(len(chars) - 1, int(v * 1.6 * len(chars) / 2))] for v in blocks[r])
        print(f"y={r * bh:4d} {line}")


def measure(mask, box: tuple[int, int, int, int], min_frac: float = 0.20) -> None:
    """在窗口内找牌面像素的紧包围盒，打印像素与归一化两种形式。"""
    import numpy as np

    x0, y0, x1, y1 = box
    x0, x1 = max(0, min(x0, x1)), min(CANONICAL[0], max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(CANONICAL[1], max(y0, y1))
    sub = mask[y0:y1, x0:x1]
    if sub.size == 0:
        print("空窗口")
        return

    rows = sub.mean(axis=1)
    cols = sub.mean(axis=0)
    ys = np.nonzero(rows > min_frac)[0]
    xs = np.nonzero(cols > min_frac)[0]
    if len(ys) == 0 or len(xs) == 0:
        print(f"窗口 {box} 里没找到牌面像素。试着调大窗口，或降低 --min-frac。")
        print(f"该窗口的牌面占比：{sub.mean():.1%}")
        return

    left, right = int(xs.min()) + x0, int(xs.max()) + x0
    top, bottom = int(ys.min()) + y0, int(ys.max()) + y0
    w, h = right - left + 1, bottom - top + 1

    print(f"像素包围盒 : ({left}, {top}) - ({right}, {bottom})   尺寸 {w} x {h}")
    print(
        f"归一化 Rect: Rect({left / 1280:.4f}, {top / 720:.4f}, "
        f"{w / 1280:.4f}, {h / 720:.4f})"
    )
    print(f"窗口内牌面占比: {sub.mean():.1%}（低于 15% 说明窗口没套准）")


def main() -> int:
    ap = argparse.ArgumentParser(description="ROI 测量工具")
    ap.add_argument("--img", help="图片路径；省略则抓屏")
    ap.add_argument("--box", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"),
                    help="在窗口内量紧包围盒")
    ap.add_argument("--no-map", action="store_true", help="不打印字符地图")
    ap.add_argument("--save", help="把归一化后的图另存到该路径")
    ap.add_argument("--min-frac", type=float, default=0.20, help="行列判定阈值，默认 0.20")
    args = ap.parse_args()

    img = load(args.img)
    print(f"归一化尺寸: {img.size}")
    if args.save:
        img.save(args.save)
        print(f"已存 {args.save}")

    mask = face_mask(img)
    if not args.no_map:
        print()
        print_map(mask)
        print()

    if args.box:
        measure(mask, tuple(args.box), args.min_frac)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
