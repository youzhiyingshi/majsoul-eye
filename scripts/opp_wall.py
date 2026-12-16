"""scripts/opp_wall.py —— 按用户描述的逻辑输出别家事件流。

触发链：
    余 N 签名变化 → 摸牌事件 → 检查三家手牌区谁多了 1 张 → 记摸牌者
    牌河张数 +1   → 打牌事件 → 看打牌动画中手牌远端是否缩 1 格 → 摸切/手切
    手牌区稳定内缩（不吃摸牌、不是打牌复原）→ 副露 → 下次打牌强制手切（吃碰）

手牌区由 `opp_events.SeatModel` 动态维护：初始四边形来自 layout.py，
沿牌行找连续橙色牌背，摸牌端预留 1.7 个牌位；之后只允许向内缩小。

用法：
    python scripts/opp_wall.py --dir probe/opp_1214_235332
    python scripts/opp_wall.py --dir probe/opp_xxx --seat top
    python scripts/opp_wall.py --dir probe/opp_xxx --json out/events.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.state import opp_events as OE  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="余数 + 牌河 + 手牌区差分 → 别家事件流")
    ap.add_argument("--dir", required=True, help="probe 目录（zones_*.npz）")
    ap.add_argument("--seat", default=None, choices=list(OE.SEATS),
                    help="只打印某一家（默认三家）")
    ap.add_argument("--json", default=None, help="把事件流另存为 JSON")
    ap.add_argument("--seats-diag", action="store_true", help="打印每家手牌区起止与平台")
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    events, diag = OE.run_events(d)
    if not events:
        print("[x] 没有事件（缺 zones_*.npz？）")
        return 2

    wall = diag.get("wall_changes", [])
    models: dict[str, OE.SeatModel] = diag["models"]
    print(f"余数变化触发 {len(wall)} 次；"
          f"未归属摸牌 {diag.get('unresolved_draws', 0)} 次")

    if args.seats_diag:
        for seat in OE.SEATS:
            m = models[seat]
            print(f"  {seat}: pitch={m.pitch:.2f} 手牌区 u=[{m.region_lo:.0f},{m.region_hi:.0f}] "
                  f"初始块=[{m.block_lo:.0f},{m.block_hi:.0f}] 平台 {len(m.runs)} 个")

    seats = [args.seat] if args.seat else list(OE.SEATS)
    print(f"  {'t':>8}  {'座位':5}  {'事件':8}  {'摸切':4}  说明")
    for e in events:
        if e.seat not in seats and e.seat != "?":
            continue
        if e.kind == "draw":
            kind = "摸牌"
            ts = ""
        elif e.kind == "meld":
            kind = "吃/碰" if e.delta == 3 else ("杠" if e.delta == 4 else "副露")
            ts = ""
        else:
            kind = "打牌"
            ts = "摸切" if e.tsumogiri else ("手切" if e.tsumogiri is False else "未知")
        print(f"  {e.t:8.2f}  {e.seat:5}  {kind:8}  {ts:4}  {e.evidence}")

    # 小结
    for seat in seats:
        ev = [e for e in events if e.seat == seat]
        n_draw = sum(e.kind == "draw" for e in ev)
        n_disc = sum(e.kind == "discard" for e in ev)
        n_t = sum(e.kind == "discard" and e.tsumogiri is True for e in ev)
        n_h = sum(e.kind == "discard" and e.tsumogiri is False for e in ev)
        n_u = sum(e.kind == "discard" and e.tsumogiri is None for e in ev)
        n_m = sum(e.kind == "meld" for e in ev)
        print(f"-- {seat}: 摸牌 {n_draw}  打牌 {n_disc}"
              f"（摸切 {n_t} / 手切 {n_h} / 未知 {n_u}）  副露 {n_m}")

    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = REPO / out
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"t": round(e.t, 3), "seat": e.seat, "kind": e.kind,
                 "tsumogiri": e.tsumogiri, "delta": e.delta,
                 "conf": round(e.conf, 2), "evidence": e.evidence}
                for e in events]
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"事件流 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
