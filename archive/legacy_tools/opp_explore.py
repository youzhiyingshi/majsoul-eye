"""tools/opp_explore.py —— 先看数据：三家牌背带在一维投影里长什么样

目的：把「别家手牌结构」的真实数字量出来，别靠猜。

    # 1) 三家掩码的段结构时间线（只在变化时打印）
    python tools/opp_explore.py --dir probe/opp_1213_161133 --seat top --chunks 2 --groups

    # 2) 某几帧的 ASCII 曲线 + 分组
    python tools/opp_explore.py --dir probe/opp_1213_161133 --seat left --chunks 1 --frames 0,50
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def runs_of(on: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    if not on.any():
        return []
    pad = np.concatenate(([0], on.astype(np.int8), [0]))
    idx = np.flatnonzero(np.diff(pad) != 0)
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def merge_runs(rr: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    """把间隔 <= max_gap 的段并成一组（牌缝 1~2px，不是真间隔）。"""
    out: list[tuple[int, int]] = []
    for a, b in rr:
        if out and a - out[-1][1] <= max_gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def profile(mask: np.ndarray, seat: str) -> np.ndarray:
    m = (mask > 127)
    if seat == "top":
        return m.sum(axis=0).astype(np.float32)          # 沿 x
    return m.sum(axis=1).astype(np.float32)              # 沿 y


def ascii_plot(p: np.ndarray, width: int = 110) -> str:
    v = p.copy()
    if v.max() <= 0:
        return "(空)"
    step = max(1, len(v) // width)
    vv = v[: len(v) // step * step].reshape(-1, step).max(axis=1)
    vv = vv / max(1e-6, vv.max())
    lo = float(np.percentile(vv, 10))
    ch = " .:-=+*#%@"
    out = []
    for x in vv:
        t = float(np.clip((x - lo * 0.6) / max(1e-6, 1.0 - lo * 0.6), 0.0, 1.0))
        out.append(ch[min(len(ch) - 1, int(t * (len(ch) - 1)))])
    return "".join(out)


def groups_of(p: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """profile → (牌厚基准 T, 分组列表)。

    T 必须用**非零中位数**，不能用 max 的百分位：
    画面里总有一两条 UI 白线（实测 right 座某帧有一行 63，而牌厚只有 20），
    按 max 取基准会让阈值虚高到 22，整排牌直接判成空。
    """
    pnz = p[p > 0]
    if pnz.size < 8:
        return 0.0, []
    t_ref = float(np.median(pnz))
    on = p > max(2.0, 0.40 * t_ref)
    rr = runs_of(on, 2)
    return t_ref, merge_runs(rr, max_gap=max(2, int(0.30 * t_ref)))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="top", choices=["top", "left", "right"])
    ap.add_argument("--frames", default="", help="要打印 ASCII 曲线的绝对帧号，逗号分隔")
    ap.add_argument("--groups", action="store_true", help="打段结构时间线")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--chunks", type=int, default=4)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.dir) / "zones_*.npz")))
    if not files:
        print("没找到 zones_*.npz")
        return 2

    seat = args.seat
    masks, ts = [], []
    for f in files[: args.chunks]:
        z = np.load(f)
        masks.append(z[seat])
        ts.extend(float(x) for x in z["t"])
    m = np.concatenate(masks)
    print(f"座位 {seat}: {m.shape[0]} 帧，帧尺寸 {m.shape[1]}x{m.shape[2]}（半分辨率）")

    prev = None
    for i in range(m.shape[0]):
        t_ref, gs = groups_of(profile(m[i], seat))
        key = tuple((round(a / 4), round(b / 4)) for a, b in gs)
        if args.groups and (key != prev or args.all):
            desc = "  ".join(f"[{a:3d},{b:3d}]w{b-a:3d}" for a, b in gs)
            print(f"  #{i:05d} t={ts[i]:7.3f}s T={t_ref:4.1f} 组={len(gs)} {desc}")
            prev = key
        elif not args.groups:
            print(f"  #{i:05d} t={ts[i]:7.3f}s T={t_ref:4.1f} 组={len(gs)}")

    for spec in [s for s in args.frames.split(",") if s.strip()]:
        i = int(spec)
        if i >= len(m):
            print(f"\n#{i} 超出范围")
            continue
        p = profile(m[i], seat)
        t_ref, gs = groups_of(p)
        print(f"\n#{i} t={ts[i]:.3f}s  profile len={len(p)} max={p.max():.0f} T={t_ref:.1f}")
        print(ascii_plot(p))
        print("  组:", "  ".join(f"[{a},{b}] w{b - a}" for a, b in gs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
