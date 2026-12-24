"""t20 · 实时 Session：稳定事件逐条送入真实本地 Mortal 并取得建议。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_failures: list[str] = []


def check(label: str, fn) -> None:
    try:
        ok = fn()
    except Exception:
        print(f"  FAIL  {label}")
        for line in traceback.format_exc().strip().splitlines()[-4:]:
            print(f"        {line}")
        _failures.append(label)
        return
    if ok is False:
        print(f"  FAIL  {label}")
        _failures.append(label)
    else:
        detail = f"  ({ok})" if isinstance(ok, str) else ""
        print(f"  PASS  {label}{detail}")


class Raw:
    def __init__(self, kind, seat, t, *, tsumogiri=None, conf=0.9, frame=-1):
        self.kind = kind
        self.seat = seat
        self.t = t
        self.tsumogiri = tsumogiri
        self.conf = conf
        self.frame = frame
        self.evidence = f"raw {kind} {seat}"
        self.delta = None


def main() -> int:
    print("=" * 72)
    print("t20 · 实时 Session → 真实 Mortal")
    print("=" * 72)

    py312 = ROOT / ".vendor" / "python312" / "python.exe"
    model_dir = ROOT / ".vendor" / "mortal-akagi"
    if not (py312.exists() and (model_dir / "model.py").exists()):
        print("  SKIP  本地 Mortal 运行时未安装")
        print("全部通过（跳过）")
        return 0

    from majsoul_eye.protocol import Event, load_session
    from majsoul_eye.state.live_session import LiveSession

    header, events = load_session(ROOT / "tests" / "fixtures" / "non_tenpai_round.json")
    seats = {1: "right", 2: "top", 3: "left"}
    own, river, opp = [], [], []
    for ev in events:
        if ev.kind == "tsumo" and ev.actor == 0:
            own.append(ev)
        elif ev.kind == "dahai" and ev.actor == 0:
            own.append(ev)
            river.append(Event("dahai", actor=0, t=ev.t + 0.1, pai=ev.pai,
                                conf=0.95))
        elif ev.actor in seats and ev.kind == "tsumo":
            opp.append(Raw("draw", seats[ev.actor], ev.t))
        elif ev.actor in seats and ev.kind == "dahai":
            river.append(Event("dahai", actor=ev.actor, t=ev.t + 0.1,
                               pai=ev.pai, conf=0.95))
            opp.append(Raw("discard", seats[ev.actor], ev.t,
                           tsumogiri=ev.tsumogiri))

    with LiveSession.start_local(header, timeout=120.0, tolerance=1.0) as session:
        session.add_own(own)
        session.add_river(river)
        session.add_opp(opp)
        u = session.advance(now=20.0)
        check("Session 未因缺字段阻塞", lambda: not u.blocked)
        check("9 条内部事件全部提交", lambda: len(session.committed_events) == 9)
        check("至少收到一条自家建议",
              lambda: len(u.actions) >= 1 and u.advice is not None
              and u.advice.get("actor") == 0)
        check("建议是决策类动作",
              lambda: u.advice.get("type") in
              ("dahai", "reach", "pon", "chi", "kan", "hora"))
        print(f"        事件 {len(u.events)} 条，动作 {len(u.actions)} 条，"
              f"末条建议 {u.advice.get('type')} {u.advice.get('pai')}")

        u2 = session.advance(now=21.0)
        check("没有新事件时不再产生重复建议",
              lambda: u2.events == [] and u2.actions == []
              and u2.advice is None)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
