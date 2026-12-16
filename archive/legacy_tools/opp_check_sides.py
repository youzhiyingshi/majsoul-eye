"""tools/opp_check_sides.py —— 统计"独立小段"出现在牌行的哪一端，以及它的宽度

用途：确认**摸牌在哪个方向**。别家立直/手牌行的两端都可能出现孤立小段
（摸牌、副露滑走的牌、UI 碎片），靠肉眼猜不如数出来。

    python tools/opp_check_sides.py --dir probe/opp_1213_161133
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import opp_motion as OM  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="probe/opp_1213_161133")
    ap.add_argument("--step", type=int, default=5, help="每隔几帧取一帧")
    args = ap.parse_args()

    for seat in ("top", "left", "right"):
        masks, ts = OM.load_dir(Path(args.dir), seat)
        if not masks:
            print(f"{seat}: 没数据")
            continue
        geom = OM.calibrate(masks, seat)
        hist = {1: 0, -1: 0}
        widths = {1: [], -1: []}
        gaps = {1: [], -1: []}
        for i in range(0, len(masks), args.step):
            p = OM.profile(masks[i], geom)
            th = OM.thickness(p)
            if th <= 0:
                continue
            gs = OM.groups_of(p, th, geom.pitch)
            if len(gs) != 2:
                continue
            blk = max(gs, key=lambda x: x[1] - x[0])
            small = gs[0] if gs[1] is blk else gs[1]
            w = float(small[1] - small[0])
            if not (0.55 * geom.pitch <= w <= 1.80 * geom.pitch):
                continue
            side = 1 if small[0] > blk[1] else -1
            hist[side] += 1
            widths[side].append(w)
            gaps[side].append((small[0] - blk[1]) if side > 0 else (blk[0] - small[1]))
        print(f"{seat}: pitch={geom.pitch:.2f} 方向=({geom.ux:+.2f},{geom.uy:+.2f})")
        for side, name in ((1, "正端"), (-1, "负端")):
            if hist[side]:
                print(f"   {name}: {hist[side]:3d} 帧  宽中位 {np.median(widths[side]):.1f}px "
                      f"(={np.median(widths[side]) / geom.pitch:.2f} pitch)  "
                      f"缝中位 {np.median(gaps[side]):.1f}px "
                      f"(={np.median(gaps[side]) / geom.pitch:.2f} pitch)")
            else:
                print(f"   {name}: 0 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
