"""t26 · 立直横牌 → reach / dahai / reach_accepted 事件序列。"""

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
        for line in traceback.format_exc().strip().splitlines()[-3:]:
            print(f"        {line}")
        _failures.append(label)
        return
    if ok is False:
        print(f"  FAIL  {label}")
        _failures.append(label)
    else:
        detail = f"  ({ok})" if isinstance(ok, str) else ""
        print(f"  PASS  {label}{detail}")


class Slot:
    def __init__(self, order, label, sideways=False):
        self.order = order
        self.occupied = label is not None
        self.label = label or "?"
        self.score = 0.95
        self.sideways = sideways


class Raw:
    def __init__(self, seat, t):
        self.kind = "discard"
        self.seat = seat
        self.t = t
        self.tsumogiri = True
        self.conf = 0.9
        self.frame = -1
        self.evidence = "raw"
        self.delta = None


class FakeMortal:
    def __init__(self):
        self.sent = []
        self.closed = False

    def send(self, event):
        self.sent.append(dict(event))

    def read_action(self, timeout):
        return {"type": "none"}

    def close(self):
        self.closed = True


def main() -> int:
    print("=" * 72)
    print("t26 · 立直事件")
    print("=" * 72)

    from majsoul_eye.protocol import Event, RoundHeader, load_session
    from majsoul_eye.state.event_fusion import fuse_events
    from majsoul_eye.state.live_session import LiveSession, expand_riichi_events
    from majsoul_eye.state.river_tracker import RiverTracker

    rt = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        rt.update({"top": [Slot(0, "1m", sideways=False)]}, t=0.0)
    rt.update({"top": [Slot(0, "1m", sideways=False),
                       Slot(1, "9m", sideways=True)]}, t=1.0)
    evs = rt.update({"top": [Slot(0, "1m", sideways=False),
                             Slot(1, "9m", sideways=True)]}, t=1.1)
    check("横置立直牌在牌河事件里保留 sideways=True",
          lambda: len(evs) == 1 and evs[0].pai == "9m" and evs[0].sideways)

    own = [Event("dahai", actor=0, t=1.0, pai="1p", tsumogiri=False)]
    riv = [Event("dahai", actor=0, t=1.0, pai="1p", sideways=True)]
    fused = fuse_events(own, riv)
    check("自家手牌/牌河配对后保留立直横牌属性",
          lambda: len(fused.events) == 1 and fused.events[0].sideways)
    check("内部事件 JSON 往返保留 sideways",
          lambda: Event.from_dict(fused.events[0].to_dict()).sideways)

    plain = [Event("dahai", actor=1, t=5.0, pai="9m", tsumogiri=True,
                   sideways=True)]
    expanded = expand_riichi_events(plain)
    check("横置弃牌自动补成 reach → dahai → reach_accepted",
          lambda: [e.kind for e in expanded]
          == ["reach", "dahai", "reach_accepted"]
          and expanded[0].actor == expanded[1].actor == expanded[2].actor == 1)
    no_dup = expand_riichi_events([
        Event("reach", actor=1, t=4.95),
        Event("dahai", actor=1, t=5.0, pai="9m", tsumogiri=True,
              sideways=True),
    ])
    check("已有 reach 时不重复插入",
          lambda: sum(e.kind == "reach" for e in no_dup) == 1
          and sum(e.kind == "reach_accepted" for e in no_dup) == 1)
    check("非横置弃牌不产生立直事件",
          lambda: [e.kind for e in expand_riichi_events([
              Event("dahai", actor=2, t=5.0, pai="1p", tsumogiri=False)])]
          == ["dahai"])

    # Session 会把完整序列按顺序送入 Mortal。
    header, _events = load_session(ROOT / "tests" / "fixtures" / "golden_round.json")
    fake = FakeMortal()
    with LiveSession(header, mortal=fake, ack_all=True, timeout=1.0) as s:
        s.add_river([Event("dahai", actor=1, t=1.0, pai="9m",
                           sideways=True, conf=0.95)])
        s.add_opp([Raw("right", 1.0)])
        out = s.advance(now=10.0)
    kinds = [e["type"] for e in fake.sent]
    check("Session 向 Mortal 发出 reach/dahai/reach_accepted",
          lambda: "reach" in kinds and "reach_accepted" in kinds
          and kinds.index("reach") < kinds.index("dahai")
          < kinds.index("reach_accepted"))
    check("Session 没有因合法立直序列阻塞", lambda: not out.blocked)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
