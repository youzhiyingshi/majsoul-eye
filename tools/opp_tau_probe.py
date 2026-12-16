"""tools/opp_tau_probe.py —— 验证"牌单位坐标"能不能消掉侧家的透视

背景：侧家同一条牌行上，牌宽从 60px 变到 27px（2.2 倍透视），所以
"跨度差"会同时出现 35 和 51 两个基频，`n = 跨度/牌距` 彻底失效。

猜想：牌的世界尺寸不变，所以 **dτ = du / h(u)**（h = 占用曲线在该处的高度 =
该处牌的厚度）是无量纲的"牌单位"。在 τ 坐标里，一次摸/打的增量应该收敛成**一个值**。

    python tools/opp_tau_probe.py --dir probe/opp_1213_173633
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import opp_motion as OM  # noqa: E402


def tau_of(prof: np.ndarray, lo: int, hi: int) -> float:
    """[lo,hi) 段的 τ 长度（牌单位）。h(u) 用曲线本身（= 该处的牌厚）。"""
    seg = np.asarray(prof[max(0, lo):min(len(prof), hi)], dtype=np.float64)
    h = np.maximum(seg, 1.0)
    h = np.convolve(h, np.ones(9) / 9.0, mode="same")     # 平滑掉牌缝的坑
    h = np.maximum(h, 1.0)
    return float(np.sum(1.0 / h))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="left", choices=["top", "left", "right"])
    ap.add_argument("--step", type=int, default=6)
    args = ap.parse_args()

    masks, ts, canon = OM.load_dir(Path(args.dir), args.seat)
    if not masks:
        print("没数据")
        return 2
    geom = (OM.calibrate(masks, args.seat, vertical=False, tail_hint=(-1.0, 0.0))
            if canon else OM.calibrate(masks, args.seat))
    print(geom)

    taus, nxt = [], []
    for i in range(0, len(masks), args.step):
        p = OM.profile(masks[i], geom)
        th = OM.thickness(p)
        if th <= 0:
            continue
        gs = OM.groups_of(p, th, geom.pitch)
        if not gs:
            continue
        blk = max(gs, key=lambda g: g[1] - g[0])
        taus.append(tau_of(p, blk[0], blk[1]))
        nxt.append(blk[1] - blk[0])

    runs = OM._stable_runs(taus, tol=0.10 * float(np.median(taus)) if taus else 1.0)
    gaps = [round(b - a, 2) for a, b in zip(runs, runs[1:])]
    small = [g for g in gaps if abs(g) > 0.02]
    print(f"τ 稳定态 {len(runs)} 个，前 12 个：{[round(x, 1) for x in runs][:12]}")
    print(f"τ 差值（前 20）：{small[:20]}")
    if small:
        arr = np.abs(np.array(small))
        print(f"  最小档中位数 = {np.median(arr[arr <= 1.5 * arr.min()]):.2f}"
              f"   （1 张牌应有的 τ 增量）")
        print(f"  τ 稳定态 / 该增量 = "
              f"{[round(x / np.median(arr[arr <= 1.5 * arr.min()]), 2) for x in runs[:12]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
