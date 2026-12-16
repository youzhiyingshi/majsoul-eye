"""scripts/calibration/quad_from_lines.py —— 从"用户用红线画好的截图"里自动提取四边形

为什么：手牌区在屏幕上不是矩形——上下家是**斜着的平行四边形**，而且带透视
（越靠近观察者牌越大）。用矩形框去裁一定带脏（副露、UI 白块、邻家的牌）。
让用户用红线把区域圈出来最省事，但坐标不该手抄——直接从图里量。

做法：
  1. 取"红色像素"掩码（r>140, g<80, b<80）。红色的大块（立直棒、风牌、
     "玉之间"红条）要排除，否则极值点会被它们抢走；
  2. 用 3×3 腐蚀找"厚块"，再膨胀回去，`红 & ~厚块` 就只剩那几条细线；
  3. 细线的四个极值点就是四角：min(x+y)=左上，max(x−y)=右上，
     max(x+y)=右下，min(x−y)=左下（凸四边形成立）。

    python scripts/calibration/quad_from_lines.py --img probe/quad/left.webp --seat left
    # 会打印 layout.py 里能直接粘的一行 Quad(...)（归一化坐标），并出一张校对图

⚠️ 归一化坐标一律按 **1920×1080** 的物理像素算（和 layout.py 里现有 Quad 一致）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


def _shift(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(m)
    ys = slice(max(0, dy), m.shape[0] + min(0, dy))
    yd = slice(max(0, -dy), m.shape[0] + min(0, -dy))
    xs = slice(max(0, dx), m.shape[1] + min(0, dx))
    xd = slice(max(0, -dx), m.shape[1] + min(0, -dx))
    out[yd, xd] = m[ys, xs]
    return out


def erode(m: np.ndarray, it: int = 1) -> np.ndarray:
    out = m.copy()
    for _ in range(it):
        e = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    e &= _shift(out, dy, dx)
        out = e
    return out


def dilate(m: np.ndarray, it: int = 1) -> np.ndarray:
    out = m.copy()
    for _ in range(it):
        d = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    d |= _shift(out, dy, dx)
        out = d
    return out


def quad_mask(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """红线的掩码：先取红色，再挑"包围盒很大、填充率很低"的那一团。

    为什么要按连通域挑：截图里红色的东西不少（立直棒、风牌、段位徽章、
    "玉之间"红条），但它们都是**厚块**——填充率（像素数/包围盒面积）≥0.2；
    四条红线围成一个空心的四边形，包围盒横跨大半屏、填充率只有 0.02 左右。
    用这一条就能一眼挑出来，不依赖颜色细微差别（webp 压缩会把同一个红
    压成 151 和 236 两族，按颜色卡阈值完全不靠谱）。
    """
    sys.path.insert(0, str(ROOT))
    from majsoul_eye.vision import detect

    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    red = (r > 130) & (g < 95) & (b < 95) & ((r - g) > 60)

    best, best_area, note = None, -1, "none"
    for x0, y0, x1, y1, area in detect.label_components(red):
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        box = bw * bh
        if area < 300 or box < 20000:
            continue
        fill = area / box
        if fill > 0.14:                     # 厚块/实心区域，不是空心四边形
            continue
        if box > best_area:
            best, best_area, note = (x0, y0, x1, y1), box, f"box={box} fill={fill:.3f}"
    if best is None:
        return np.zeros(red.shape, bool), "没找到"
    x0, y0, x1, y1 = best
    m = np.zeros_like(red)
    m[y0:y1 + 1, x0:x1 + 1] = red[y0:y1 + 1, x0:x1 + 1]
    return m, note


def corners_of(mask: np.ndarray) -> list[tuple[int, int]]:
    ys, xs = np.nonzero(mask)
    s = xs + ys
    d = xs - ys
    ul = (int(xs[np.argmin(s)]), int(ys[np.argmin(s)]))
    lr = (int(xs[np.argmax(s)]), int(ys[np.argmax(s)]))
    ur = (int(xs[np.argmax(d)]), int(ys[np.argmax(d)]))
    ll = (int(xs[np.argmin(d)]), int(ys[np.argmin(d)]))
    return [ul, ur, lr, ll]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from PIL import Image, ImageDraw

    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--seat", default="?")
    ap.add_argument("--out", default=None, help="校对图路径")
    args = ap.parse_args()

    im = Image.open(args.img).convert("RGB")
    a = np.asarray(im)
    thin, note = quad_mask(a)
    if thin.sum() < 200:
        print(f"[x] 红线太少（{int(thin.sum())} 像素，{note}），检查图片")
        return 2
    ul, ur, lr, ll = corners_of(thin)
    print(f"座位 {args.seat}  图 {im.size}  {note}")
    print(f"  左上 {ul}   右上 {ur}")
    print(f"  左下 {ll}   右下 {lr}")

    W, H = im.size
    n = lambda p: (round(p[0] / W, 4), round(p[1] / H, 4))  # noqa: E731
    print(f"\n  Quad(ul={n(ul)}, ll={n(ll)}, lr={n(lr)}, ur={n(ur)})\n")

    pic = im.copy()
    dr = ImageDraw.Draw(pic)
    dr.line([ul, ur, lr, ll, ul], fill=(0, 255, 0), width=3)
    for p, name in ((ul, "ul"), (ur, "ur"), (lr, "lr"), (ll, "ll")):
        dr.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], outline=(0, 255, 0), width=2)
        dr.text((p[0] + 8, p[1] - 6), name, fill=(0, 255, 0))
    out = Path(args.out) if args.out else ROOT / "probe" / "quad" / f"_check_{args.seat}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pic.save(out)
    print(f"  校对图 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
