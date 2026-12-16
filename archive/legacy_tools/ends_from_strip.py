"""ends_from_strip.py —— 从 2-D 掩码条量连块**两端的位置**，看摸切/手切的特征。

用户的判据：不需要牌缝，只要看两端——
    · 摸切：分离的摸牌消失、**远离摸牌那端不动**
    · 手切：摸牌并进来、**远离摸牌那端缩进 1 张**

用法：
    python tools/ends_from_strip.py --dir probe/opp_xxx --seat right
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="量连块两端位置")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="right")
    ap.add_argument("--tol", type=int, default=2, help="两端稳定判据（列）")
    ap.add_argument("--min-dur", type=float, default=0.30)
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    strips, ts = [], []
    for f in sorted(d.glob("zones_*.npz")):
        z = np.load(f)
        key = f"mask_{args.seat}"
        if key not in z:
            print(f"[x] 没有 {key}")
            return 2
        strips.extend(np.asarray(a) for a in z[key])
        ts.extend(float(x) for x in z["t"])

    # 逐帧取"占用区间"的两端
    ends = []
    for s in strips:
        cols = (s.sum(axis=0) > 0)
        nz = np.nonzero(cols)[0]
        if nz.size < 20:
            ends.append(None)
            continue
        ends.append((int(nz.min()), int(nz.max())))

    # 两端都稳定的段
    runs: list[dict] = []
    for (e, t) in zip(ends, ts):
        if e is None:
            continue
        if runs and abs(runs[-1]["lo"] - e[0]) <= args.tol \
                and abs(runs[-1]["hi"] - e[1]) <= args.tol:
            runs[-1]["t1"] = t
        else:
            runs.append({"lo": e[0], "hi": e[1], "t0": t, "t1": t})
    runs = [r for r in runs if r["t1"] - r["t0"] >= args.min_dur]
    if len(runs) < 3:
        print("稳定段太少")
        return 1

    # 牌距：用一段"整手牌"的跨度除以估计张数（这里用中位跨度/13）
    spans = np.array([r["hi"] - r["lo"] for r in runs])
    pitch = float(np.median(spans)) / 13.0

    print(f"{args.seat}: {len(runs)} 个稳定段，牌距≈{pitch:.1f} 列（0.5 倍）")
    print("  t(秒)     lo→lo   hi→hi    Δlo(张)  Δhi(张)   解读")
    n_tsumo = n_tedashi = n_other = 0
    for a, b in zip(runs, runs[1:]):
        dlo = (b["lo"] - a["lo"]) / pitch
        dhi = (b["hi"] - a["hi"]) / pitch
        if abs(dlo) < 0.35 and abs(dhi) < 0.35:
            tag = "都没动（摸牌/统计抖动）"
        elif dlo > 0.35 and abs(dhi) < 0.45:
            tag = "lo 端缩、hi 端不动"
            n_tsumo += 1
        elif dhi > 0.35 and abs(dlo) < 0.45:
            tag = "hi 端缩、lo 端不动"
            n_tedashi += 1
        elif dlo > 0.35 and dhi > 0.35:
            tag = "两端都缩（副露/换局）"
        else:
            tag = "其它"
            n_other += 1
        print(f"  {b['t0']:7.2f}  {a['lo']:3d}→{b['lo']:3d}  {a['hi']:3d}→{b['hi']:3d}"
              f"   {dlo:+6.2f}  {dhi:+6.2f}   {tag}")
    print(f"小结：lo 端缩 {n_tsumo}  hi 端缩 {n_tedashi}  其它 {n_other}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
