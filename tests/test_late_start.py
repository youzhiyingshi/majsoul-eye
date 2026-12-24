"""t41 · 干净发牌帧被错过时，在自家第一次行动前补录开局。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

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


class Slot:
    def __init__(self, order=0, label=None, score=0.95):
        self.order = order
        self.occupied = label is not None
        self.label = label or "?"
        self.score = score


def grids(*, self_tiles=(), discards=None, orders=None):
    discards = discards or {}
    out = {}
    for seat in ("self", "top", "left", "right"):
        slots = [Slot(order=i) for i in range(4)]
        out[seat] = slots
    for i, label in enumerate(self_tiles):
        out["self"][i] = Slot(i, label)
    for seat, labels in discards.items():
        if isinstance(labels, str):
            labels = [labels]
        for i, label in enumerate(labels):
            order = i if orders is None else orders.get(seat, i)
            out[seat][i] = Slot(order, label)
    return out


def main() -> int:
    print("=" * 72)
    print("t41 · 首次行动前补录开局")
    print("=" * 72)
    from PIL import Image
    from majsoul_eye.state.auto_round import (
        AutoRoundRuntime, CleanStart, LateStartDetector, plan_late_start,
        late_start_replay_events)
    from majsoul_eye.state.own_events import make_observation
    from majsoul_eye.vision.field_reader import FieldObservation

    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]
    own = make_observation(base)
    img = Image.new("RGB", (1920, 1080))

    # 下家（actor=1）亲：对手 1/2/3 各打一张后才轮到自家第一次行动。
    right_first = grids(discards={"right": "7s", "top": "E", "left": "F"})
    plan = plan_late_start(own, right_first, 1)
    check("下家亲：按 1→2→3 顺序补录三家首打",
          lambda: plan is not None
          and plan.discards == [(1, "7s"), (2, "E"), (3, "F")])
    check("只打了前两家时补录前缀",
          lambda: plan_late_start(
              own, grids(discards={"right": "7s", "top": "E"}), 1)
          .discards == [(1, "7s"), (2, "E")])
    check("对家亲：只补录 2→3 两家",
          lambda: plan_late_start(
              own, grids(discards={"top": "E", "left": "F"}), 2)
          .discards == [(2, "E"), (3, "F")])
    check("对家亲但下家也有弃牌 → 不是开局形状",
          lambda: plan_late_start(
              own, grids(discards={"right": "7s", "top": "E",
                                   "left": "F"}), 2) is None)
    check("上家亲：只补录上家一张",
          lambda: plan_late_start(
              own, grids(discards={"left": "F"}), 3)
          .discards == [(3, "F")])
    check("自家已有弃牌 → 不补录",
          lambda: plan_late_start(
              own, grids(self_tiles=["9p"],
                         discards={"right": "7s", "top": "E",
                                   "left": "F"}), 1) is None)
    check("自家带独立摸牌也允许",
          lambda: plan_late_start(
              make_observation(base, "9p"), right_first, 1) is not None)
    check("同一对手已打两张 → 不是开局形状",
          lambda: plan_late_start(
              own, grids(discards={"right": ["7s", "1p"], "top": "E",
                                   "left": "F"}), 1) is None)
    check("牌河槽位不是第 0 格 → 不是开局形状",
          lambda: plan_late_start(
              own, grids(discards={"right": "7s"}, orders={"right": 1}), 1)
          is None)
    check("弃牌牌名低置信度 → 不补录",
          lambda: plan_late_start(
              own, grids(discards={"right": "7s", "top": "E", "left": "F"}),
              1) is not None
          and plan_late_start(own, {
              "self": grids()["self"],
              "right": [Slot(0, "7s", 0.3), Slot(1), Slot(2), Slot(3)],
              "top": [Slot(0, "E"), Slot(1), Slot(2), Slot(3)],
              "left": [Slot(0, "F"), Slot(1), Slot(2), Slot(3)],
          }, 1) is None)
    check("自家是亲家 → 走原来的干净发牌路径",
          lambda: plan_late_start(own, right_first, 0) is None)

    replay = late_start_replay_events(plan, t=50.0, frame=9)
    check("补录事件：每家先摸牌后打牌，牌名 ? + 手切",
          lambda: [(e.kind, e.actor, e.pai, e.tsumogiri) for e in replay]
          == [("tsumo", 1, "?", None), ("dahai", 1, "7s", False),
              ("tsumo", 2, "?", None), ("dahai", 2, "E", False),
              ("tsumo", 3, "?", None), ("dahai", 3, "F", False)])
    check("补录事件时间递增且早于当前帧",
          lambda: all(a.t < b.t for a, b in zip(replay, replay[1:]))
          and replay[-1].t < 50.0
          and all(e.source == "late_start" for e in replay))

    complete = FieldObservation(
        bakaze="E", kyoku=4, honba=3, kyotaku=0, oya=1,
        scores=(35700, 19500, 22300, 22500), dora_marker="5s",
        remaining=66)

    class Reader:
        def __init__(self, obs):
            self.obs = obs
            self.calls = 0

        def read(self, _im):
            self.calls += 1
            return self.obs

    reader = Reader(complete)
    det = LateStartDetector(reader, retry_sec=0.0)
    late = det.update(img, own, right_first, t=10.0, frame=1)
    check("场况完整时产出补录 CleanStart",
          lambda: late is not None and late.late and late.header.oya == 1
          and late.header.tehais[0] == tuple(base)
          and len(late.replay) == 6 and not late.drew_initial)

    # 自家刚摸牌：余牌数应再少 1；允许 ±1 的 OCR 误差。
    own_drawn = make_observation(base, "9p")
    check("自家已摸牌时余牌数按 65 校验",
          lambda: LateStartDetector(Reader(complete), retry_sec=0.0).update(
              img, own_drawn, right_first, t=11.0, frame=2) is not None
          and LateStartDetector(
              Reader(FieldObservation(
                  bakaze="E", kyoku=4, honba=3, kyotaku=0, oya=1,
                  scores=(35700, 19500, 22300, 22500), dora_marker="5s",
                  remaining=60)), retry_sec=0.0).update(
              img, own_drawn, right_first, t=11.0, frame=2) is None)
    check("亲家读成自家时不补录",
          lambda: LateStartDetector(
              Reader(FieldObservation(
                  bakaze="E", kyoku=4, honba=3, kyotaku=0, oya=0,
                  scores=(35700, 19500, 22300, 22500), dora_marker="5s",
                  remaining=66)), retry_sec=0.0).update(
              img, own, right_first, t=12.0, frame=3) is None)
    check("没有开局形状时不触发场况 OCR",
          lambda: (lambda r: (LateStartDetector(r, retry_sec=0.0).update(
              img, own, grids(), t=13.0, frame=4), r.calls))(
              Reader(complete))[1] == 0)

    # ---- AutoRoundRuntime 集成：补录事件进入 Session 直通通道 ----
    class FakeTracker:
        def prime(self, obs, t=0.0, frame=-1):
            pass

    class FakeSession:
        def __init__(self):
            self.direct = []
            self.blocked = False
            self.note = ""

        def add_direct(self, events):
            self.direct.extend(events)

        def close(self):
            pass

    class FakeRuntime:
        def __init__(self):
            self.frame_stream = SimpleNamespace(own_tracker=FakeTracker())
            self.session = FakeSession()
            self.calls = 0

        def process(self, im, *, t, frame=-1, read_field=False):
            self.calls += 1
            return SimpleNamespace(
                session=SimpleNamespace(blocked=False, note="", advice=None),
                signals=SimpleNamespace(own=own, grids=right_first))

        def close(self):
            pass

    class FakeWatchStream:
        def process(self, im, *, t, frame=-1, read_field=False):
            from majsoul_eye.state.frame_stream import FrameSignals
            return FrameSignals(own=own, grids=right_first, own_events=[],
                                river_events=[])

    made = []

    def factory(clean):
        rt = FakeRuntime()
        made.append(rt)
        return rt

    from majsoul_eye.state.auto_round import CleanStartDetector
    mgr = AutoRoundRuntime(
        runtime_factory=factory,
        detector=CleanStartDetector(Reader(FieldObservation()), stable_sec=9.0),
        watch_stream_factory=FakeWatchStream,
        late_detector=LateStartDetector(Reader(complete), retry_sec=0.0))
    upd = mgr.process(img, t=20.0, frame=0)
    check("运行时空闲时会尝试补录开局",
          lambda: upd.started and upd.note == "late start"
          and len(made) == 1 and upd.clean.late)
    check("补录事件已送入 Session 直通通道",
          lambda: len(made[0].session.direct) == 6
          and made[0].session.direct[0].kind == "tsumo"
          and made[0].session.direct[1].pai == "7s")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
