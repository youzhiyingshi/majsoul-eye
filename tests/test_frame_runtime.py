"""t23 · FrameRuntime 编排：自家/牌河/别家结构统一进入 Session。"""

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


class _OwnTracker:
    def __init__(self):
        self.meld_candidates = []


class _FakeFrameStream:
    def __init__(self, signals):
        self._signals = list(signals)
        self.own_tracker = _OwnTracker()

    def process(self, img, *, t, frame=-1, read_field=False):
        sig = self._signals.pop(0)
        sig.t = t
        sig.frame = frame
        return sig


class _FakeOppTracker:
    def __init__(self, hints_by_t):
        self.hints_by_t = hints_by_t
        self.scheduled = []

    def schedule_discard(self, seat, t, frame=-1):
        self.scheduled.append((seat, t, frame))

    def update(self, curves, *, t, frame=-1):
        return list(self.hints_by_t.get(round(t, 2), []))


class _FakeCurveReader:
    frame_w = 1920
    frame_h = 1080

    def read(self, img):
        return {"top": 1, "left": 2, "right": 3}


class _FakeSession:
    def __init__(self, update):
        self.update = update
        self.own, self.river, self.opp, self.advances = [], [], [], []

    def add_own(self, events):
        self.own.extend(events)

    def add_river(self, events):
        self.river.extend(events)

    def add_opp(self, events):
        self.opp.extend(events)

    def advance(self, now):
        self.advances.append(now)
        return self.update


def main() -> int:
    print("=" * 72)
    print("t23 · FrameRuntime 编排")
    print("=" * 72)

    from PIL import Image
    from majsoul_eye.protocol import Event
    from majsoul_eye.state.frame_stream import FrameSignals
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.state.live_session import SessionUpdate
    from majsoul_eye.state.opponent_stream import OpponentHint

    sig = FrameSignals(own=None, grids={}, t=0, frame=0,
                       own_events=[Event("tsumo", actor=0, t=0.1, pai="6s")],
                       river_events=[
                           Event("dahai", actor=1, t=0.2, pai="9m"),
                           Event("dahai", actor=0, t=0.3, pai="6s"),
                       ])
    hint = OpponentHint("discard", "right", 0.2, tsumogiri=True, conf=0.9)
    fs = _FakeFrameStream([sig])
    fs.own_tracker.meld_candidates.append((0.05, 13, 10))
    ot = _FakeOppTracker({0.5: [hint]})
    fake_update = SessionUpdate(advice={"type": "dahai", "pai": "6s"})
    sess = _FakeSession(fake_update)
    rt = FrameRuntime(sess, frame_stream=fs, curve_reader=_FakeCurveReader(),
                      opp_tracker=ot)

    out = rt.process(Image.new("RGB", (1920, 1080)), t=0.5, frame=7)
    check("自家事件送入 Session", lambda: len(sess.own) == 1
          and sess.own[0].pai == "6s")
    check("牌河事件送入 Session", lambda: len(sess.river) == 2)
    check("别家弃牌调度使用牌河 actor 与时刻",
          lambda: ot.scheduled == [("right", 0.2, -1)])
    check("别家结构 hint 和自家副露候选送入 Session",
          lambda: any(h.kind == "meld" and h.seat == "self" for h in sess.opp)
          and hint in sess.opp)
    check("Session 在帧时间推进并返回建议",
          lambda: sess.advances == [0.5]
          and out.session.advice == {"type": "dahai", "pai": "6s"})

    # 自家牌河的假清空（吃碰动画/重排）不能把 eager 提交压回 2 秒稳定窗口。
    from majsoul_eye.protocol import RoundHeader
    from majsoul_eye.state.live_session import LiveSession
    from majsoul_eye.state.river_tracker import RiverRemoval

    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]

    class _Proc:
        def __init__(self):
            self.sent = []

        def send(self, ev):
            self.sent.append(ev)

        def read_action(self, timeout=10.0):
            return {"type": "none"}

        def close(self):
            pass

    class _Tracker:
        def __init__(self):
            self.call_candidates = []
            self.meld_candidates = []
            self.desyncs = []

    class _RiverTracker:
        removals = [RiverRemoval("self", 0, "5m", 9.5)]
        # 同一槽位 0.1 秒后又以同一张牌补回：被跟踪器自己否决的假清空。
        suppressed_readds = [("self", 9.6, 0, "5m")]

    class _FS:
        def __init__(self, signal):
            self._signal = signal
            self.own_tracker = _Tracker()
            self.river_tracker = _RiverTracker()

        def process(self, img, *, t, frame=-1, read_field=False):
            self._signal.t = t
            self._signal.frame = frame
            return self._signal

    header = RoundHeader(
        bakaze="E", kyoku=1, honba=0, kyotaku=0, oya=0,
        scores=(25000, 25000, 25000, 25000), dora_marker="5m",
        tehais=(tuple(base), ("?",) * 13, ("?",) * 13, ("?",) * 13))
    live = LiveSession(header, mortal=_Proc(), ack_all=True, eager=True)
    signal = FrameSignals(own=None, grids={}, t=9.8, frame=3,
                          own_events=[Event("tsumo", actor=0, t=9.8,
                                            pai="6s")],
                          river_events=[])
    rt2 = FrameRuntime(live, frame_stream=_FS(signal),
                       curve_reader=_FakeCurveReader(),
                       opp_tracker=_FakeOppTracker({}))
    rt2.process(Image.new("RGB", (1920, 1080)), t=10.0, frame=3)
    check("自家牌河假清空不拖慢 eager 提交",
          lambda: any(e.kind == "tsumo" and e.pai == "6s"
                      for e in live.committed_events))

    # 极快摸切：牌河看到自家弃牌，手牌稳定状态前后一致，补出 tsumo+dahai。
    from types import SimpleNamespace

    class _SettledTracker:
        def __init__(self, ok=True):
            self.call_candidates = []
            self.meld_candidates = []
            self.desyncs = []
            self.ok = ok

        def settled_without_draw(self, obs=None):
            return self.ok

    class _RiverTrackerEmpty:
        removals = []

    class _RecoveryFS:
        def __init__(self, signals, tracker):
            self._signals = list(signals)
            self.own_tracker = tracker
            self.river_tracker = _RiverTrackerEmpty()

        def process(self, img, *, t, frame=-1, read_field=False):
            sig = self._signals.pop(0)
            sig.t = t
            sig.frame = frame
            return sig

    img2 = Image.new("RGB", (1920, 1080))
    tracker = _SettledTracker(True)
    sig_fast = FrameSignals(
        own=SimpleNamespace(), grids={}, own_events=[],
        river_events=[Event("dahai", actor=0, t=1.0, pai="9m", conf=0.9)])
    sess_fast = _FakeSession(SessionUpdate())
    rt_fast = FrameRuntime(
        sess_fast, frame_stream=_RecoveryFS([sig_fast], tracker),
        curve_reader=_FakeCurveReader(), opp_tracker=_FakeOppTracker({}))
    rt_fast.process(img2, t=1.1, frame=5)
    fast_ev = list(sess_fast.own)
    check("牌河已见自家弃牌而手牌未动时补出极快摸切",
          lambda: [(e.kind, e.pai) for e in fast_ev]
          == [("tsumo", "9m"), ("dahai", "9m")]
          and fast_ev[1].tsumogiri is True)

    tracker2 = _SettledTracker(True)
    sig_own = FrameSignals(
        own=SimpleNamespace(), grids={},
        own_events=[Event("dahai", actor=0, t=2.0, pai="6p", tsumogiri=True)],
        river_events=[])
    sig_river = FrameSignals(
        own=SimpleNamespace(), grids={}, own_events=[],
        river_events=[Event("dahai", actor=0, t=2.2, pai="6p", conf=0.9)])
    sess_own = _FakeSession(SessionUpdate())
    rt_own = FrameRuntime(
        sess_own, frame_stream=_RecoveryFS([sig_own, sig_river], tracker2),
        curve_reader=_FakeCurveReader(), opp_tracker=_FakeOppTracker({}))
    rt_own.process(img2, t=2.0, frame=6)
    own_before = len(sess_own.own)
    rt_own.process(img2, t=2.3, frame=7)
    check("已发出的自家打牌不会被牌河补录成第二条",
          lambda: own_before == 1 and len(sess_own.own) == own_before)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
