"""pick_block.py —— 验证"取哪一段连续牌背当手牌"（用户提的最靠近底端那条）。

侧家的副露和手牌在同一行上，之前取"最长的一段"会在副露比手牌长的时候取错。
这里对比三种取法，看哪一种量出来的长度是 13→10→7→4 这种台阶：
    · longest  —— 最长的一段（现状）
    · near_lo  —— 最靠近 u=0 那端的一段
    · near_hi  —— 最靠近 u 末端的一段

用法：python scripts/calibration/pick_block.py --dir probe/opp_xxx --seat right
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from majsoul_eye.state import opp_motion as OM  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="对比取段策略")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="right")
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    masks, ts, _ = OM.load_dir(d, args.seat)
    g = OM.SeatGeom(args.seat, -1.0, 0.0, 1.0, 30.0, 1)
    pitch = OM.load_gray_pitch(d, args.seat) or 44.0

    rows = []
    for m, t in zip(masks, ts):
        p = OM.profile(m, g)
        th = OM.thickness(p)
        if th <= 0:
            continue
        gs = OM.groups_of(p, th, max(2.0, 0.22 * th))
        if not gs:
            continue
        longest = max(gs, key=lambda x: x[1] - x[0])
        near_lo = min(gs, key=lambda x: x[0])
        near_hi = max(gs, key=lambda x: x[1])
        rows.append((t, (longest[1] - longest[0]) / pitch,
                     (near_lo[1] - near_lo[0]) / pitch,
                     (near_hi[1] - near_hi[0]) / pitch, len(gs)))
    if not rows:
        print("没有可用帧")
        return 1

    def runs_of(idx: int, tol: float = 0.6, min_dur: float = 0.30):
        out = []
        for r in rows:
            t, v = r[0], r[idx]
            if out and abs(out[-1][0] - v) <= tol:
                out[-1][2] = t
                out[-1][3] += 1
            else:
                out.append([v, t, t, 1])
        return [x for x in out if x[2] - x[1] >= min_dur]

    for idx, name in ((1, "longest"), (2, "near_lo"), (3, "near_hi")):
        rr = runs_of(idx)
        vals = [round(x[0], 1) for x in rr]
        from collections import Counter
        top = Counter(vals).most_common(6)
        print(f"{name:8s}: {len(rr):3d} 段  主值 {top}")
        print(f"          前 14 段长度 {vals[:14]}")
    print(f"牌距 {pitch:.1f}px，分组数中位 {int(np.median([r[4] for r in rows]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
