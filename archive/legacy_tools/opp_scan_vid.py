"""tools/opp_scan_vid.py —— 在 out/vid 的帧序列上扫某块区域的牌背段结构

用途：录屏里的牌面是**真实画面**（不是掩码），可以亲眼核对几何。
先在已知小样本上把「摸牌出现 / 并块 / 打牌」看清楚，再拿它去设计状态机。

用法：
    # 对家手牌：横排，沿 x
    python tools/opp_scan_vid.py --box 1100 0 1400 120 --axis x
    # 上家手牌：竖排斜列，沿 y
    python tools/opp_scan_vid.py --box 180 60 420 500 --axis y
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def back_mask(rgb: np.ndarray) -> np.ndarray:
    """牌背（暖色、饱和）掩码。两套皮肤都覆盖：

    · 橙背 (245,170,60)：r−b=185、g=170
    · 红背 (121,10,35) ：r−b=86、g=10
    米白明牌 (245,235,215) 的 r−b 只有 30，被切掉；桌布 r−b 是负的，也被切掉。
    """
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    return (r > 90) & ((r - b) > 55) & (g < 205)


def runs_of(on: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    if not on.any():
        return []
    pad = np.concatenate(([0], on.astype(np.int8), [0]))
    idx = np.flatnonzero(np.diff(pad) != 0)
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def merge_runs(rr, max_gap: int):
    out = []
    for a, b in rr:
        if out and a - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--box", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--axis", default="x", choices=["x", "y"])
    ap.add_argument("--dir", default=str(ROOT / "out" / "vid"))
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    x0, y0, x1, y1 = args.box
    files = sorted(glob.glob(str(Path(args.dir) / "f_*.jpg")))[: args.limit]
    print(f"{len(files)} 帧，区域 x{x0}..{x1} y{y0}..{y1} 轴={args.axis}")

    prev = None
    for i, f in enumerate(files):
        im = np.asarray(Image.open(f).convert("RGB").crop((x0, y0, x1, y1)))
        m = back_mask(im)
        p = m.sum(axis=0 if args.axis == "x" else 1).astype(np.float32)
        if p.max() <= 0:
            if args.all:
                print(f"  #{i:04d} 空")
            prev = None
            continue
        t_ref = float(np.percentile(p[p > p.max() * 0.5], 75))
        on = p > max(2.0, 0.35 * t_ref)
        gs = merge_runs(runs_of(on, 2), max(2, int(0.25 * t_ref)))
        key = tuple((round(a / 4), round(b / 4)) for a, b in gs)
        if key != prev or args.all:
            desc = "  ".join(f"[{a:3d},{b:3d}]w{b - a:3d}" for a, b in gs)
            print(f"  #{i:04d} T={t_ref:4.1f} 组={len(gs)} {desc}")
            prev = key
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
