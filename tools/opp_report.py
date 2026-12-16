"""tools/opp_report.py —— 一个 probe 目录的验收报告：事件表 + 置信度分布 + 核对图

    python tools/opp_report.py --dir probe/opp_1213_172301
    python tools/opp_report.py --dir probe/opp_1213_172301 --seat top --review probe/review_x
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import opp_motion as OM  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default=None, choices=["top", "left", "right"])
    ap.add_argument("--review", default=None)
    ap.add_argument("--min-conf", type=float, default=0.8)
    args = ap.parse_args()

    seats = [args.seat] if args.seat else ["top", "left", "right"]
    for seat in seats:
        masks, ts, canon = OM.load_dir(Path(args.dir), seat)
        if not masks:
            print(f"[x] {seat}: 没读出来")
            continue
        geom = (OM.calibrate(masks, seat, vertical=False, tail_hint=(-1.0, 0.0))
                if canon else OM.calibrate(masks, seat))
        states = OM.scan(masks, geom, ts)
        ev = OM.events_of(states, seat, geom)
        disc = [e for e in ev if e.kind == "discard"]
        hi = [e for e in disc if e.conf >= args.min_conf]
        print(f"===== {seat}  {geom}")
        print(f"  打牌 {len(disc)}  高置信(>={args.min_conf}) {len(hi)}  "
              f"低置信 {len(disc) - len(hi)}")
        print(f"  高置信里：摸切 {sum(1 for e in hi if e.tsumogiri)}  "
              f"手切 {sum(1 for e in hi if e.tsumogiri is False)}")
        for e in disc:
            what = "摸切" if e.tsumogiri else "手切"
            far = "—" if e.far_shift is None else f"{e.far_shift:+.2f}"
            near = "—" if e.retreat is None else f"{e.retreat:+.2f}"
            print(f"   t={e.t:7.3f}s {what} conf={e.conf:.2f} "
                  f"远端={far} 近端={near} 涨格={e.merged_frames} 独立摸牌帧={e.tail_frames}")
        if args.review:
            out = Path(args.review)
            out.mkdir(parents=True, exist_ok=True)
            n = 0
            for e in disc:
                if e.conf >= args.min_conf:
                    OM.render_review(masks, states, e,
                                     out / f"{seat}_{e.i:05d}.png", geom=geom)
                    n += 1
            print(f"  核对图（只出高置信）{n} 张 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
