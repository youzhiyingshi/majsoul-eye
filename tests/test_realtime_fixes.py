"""t38 · 实时链路修复：eager 提交、失步拦截、采集停顿与常驻 Mortal。"""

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


class _Tracker:
    def __init__(self):
        self.call_candidates = []
        self.meld_candidates = []
        self.desyncs = []


class _FrameStream:
    def __init__(self, signals):
        self._signals = list(signals)
        self.own_tracker = _Tracker()

    def process(self, img, *, t, frame=-1, read_field=False):
        return self._signals.pop(0)


class _Curve:
    frame_w = frame_h = 8

    def read(self, img):
        return {}


class _Opp:
    def schedule_discard(self, *a, **k):
        pass

    def update(self, curves, *, t, frame=-1):
        return []


class _Session:
    def __init__(self):
        self.note = ""
        self.added = []

    def add_own(self, events):
        self.added.append(("own", list(events)))

    def add_river(self, events):
        self.added.append(("river", list(events)))

    def add_opp(self, events):
        self.added.append(("opp", list(events)))

    def interrupt(self, note, issues=None):
        self.note = note
        from majsoul_eye.state.live_session import SessionUpdate
        return SessionUpdate(blocked=True, note=note,
                             blocking_issues=list(issues or []))

    def advance(self, now):
        from majsoul_eye.state.live_session import SessionUpdate
        return SessionUpdate()


def main() -> int:
    print("=" * 72)
    print("t38 · 实时链路修复")
    print("=" * 72)
    from PIL import Image
    from majsoul_eye.protocol import Event
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.state.frame_stream import FrameSignals
    from majsoul_eye.state.own_events import OwnHandTracker, make_observation
    from majsoul_eye.state.streaming_fusion import StreamingFuser

    # 1) eager：配对完整时不再白等 2 秒 hold。
    f = StreamingFuser(tolerance=1.0, hold_sec=2.0, eager=True)
    f.add_own([Event("tsumo", actor=0, t=1.0, pai="1m")])
    early = f.advance(1.3)
    check("eager 在无配对问题时立即提交",
          lambda: len(early.events) == 1 and early.events[0].kind == "tsumo")
    check("eager 提交后不重复输出", lambda: f.advance(1.5).events == [])

    # 2) eager：区间内还有未配对事件时退回 hold。
    f2 = StreamingFuser(tolerance=1.0, hold_sec=2.0, eager=True)
    f2.add_opp([Event("dahai", actor=1, t=0.5, pai="?", tsumogiri=False)])
    f2.add_own([Event("tsumo", actor=0, t=1.2, pai="1m")])
    held = f2.advance(1.5)
    check("有未配对问题时 eager 不抢跑",
          lambda: held.events == [] and held.blocking_issues == [])

    # 3) 手牌跳变（摸牌出现 + 暗手同时变化）被记为失步。
    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]
    tr = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25)
    tr.prime(make_observation(base), t=0.0, frame=0)
    changed = make_observation(base[:-1] + ["N"], "9m")
    tr.update(changed, t=1.0, frame=10)
    tr.update(changed, t=1.3, frame=12)
    check("摸牌出现同时暗手变化会记录失步",
          lambda: len(tr.desyncs) == 1 and "暗手同时" in tr.desyncs[0][1])

    from dataclasses import replace as dc_replace
    tr_conf = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25)
    tr_conf.prime(make_observation(base), t=0.0, frame=0)
    noisy = make_observation(base[:-1] + ["P"])
    noisy.concealed[0] = dc_replace(noisy.concealed[0], score=0.2)
    ne1 = tr_conf.update(noisy, t=1.0, frame=10)
    ne2 = tr_conf.update(noisy, t=1.3, frame=12)
    check("低置信度候选帧不确认状态、不失步",
          lambda: ne1 == [] and ne2 == [] and tr_conf.desyncs == [])

    # 4) FrameRuntime 在失步/采集停顿时暂停本局，而不是继续给建议。
    img = Image.new("RGB", (8, 8))
    clean = FrameSignals(own=None, grids={}, own_events=[], river_events=[])
    from majsoul_eye.state.call_stream import CallCandidate, RiverRemoval
    for delayed in (True, False):
        stream = _FrameStream([clean, clean, clean])
        stream.river_tracker = SimpleNamespace(removals=[])
        stream.own_tracker.call_candidates.append(
            CallCandidate(1., 1, (), (), ("1s", "2s"), ("3s", "1s", "2s")))
        stream.own_tracker.meld_candidates.append((1., 13, 11))
        session = _Session()
        runtime = FrameRuntime(session, frame_stream=stream, curve_reader=_Curve(),
                               opp_tracker=_Opp())
        runtime.process(img, t=1.3)
        assert not any(events for _, events in session.added)
        if delayed:
            stream.river_tracker.removals.append(RiverRemoval("left", 7, "3s", 1.67))
        runtime.process(img, t=1.7)
        runtime.process(img, t=2.2)
        assert [ev.kind for _, events in session.added for ev in events] == [
            "chi" if delayed else "meld"]

    fs = _FrameStream([clean, clean, clean])
    sess = _Session()
    rt = FrameRuntime(sess, frame_stream=fs, curve_reader=_Curve(),
                      opp_tracker=_Opp(), gap_reset_sec=1.0)
    rt.process(img, t=0.0)
    rt.process(img, t=0.5)
    added_before = len(sess.added)
    # 帧处理本身慢（t 间隔大）不算漏事件；只有处理之外的墙钟停顿才算。
    big_t = rt.process(img, t=20.0)
    check("仅帧时间戳间隔大不会误报采集停顿",
          lambda: not big_t.session.blocked and len(sess.added) > added_before)
    added_before = len(sess.added)
    import time as _time
    rt._last_wall_end = _time.perf_counter() - 5.0
    out = rt.process(img, t=3.0)
    check("采集停顿超过阈值会暂停本局",
          lambda: out.session.blocked and "停顿" in out.session.note
          and len(sess.added) == added_before)

    # 外层换局 OCR 耗时 1.8s，下一帧实际只等待了 0.25s。
    from unittest.mock import Mock, patch
    from majsoul_eye.state.auto_round import AutoRoundRuntime
    from majsoul_eye.protocol import RoundHeader
    sig = FrameSignals(own=make_observation(base),
                       grids={seat: [] for seat in ("self", "left", "top", "right")},
                       own_events=[], river_events=[])
    runtime = FrameRuntime(_Session(), frame_stream=_FrameStream([sig, sig]),
                           curve_reader=_Curve(), opp_tracker=_Opp(), gap_reset_sec=1.5)
    clock = Mock(return_value=10.0)
    detector = Mock()
    def slow_read(*args, **kwargs):
        clock.return_value += 1.8
    detector.update.side_effect = slow_read
    auto = AutoRoundRuntime(runtime_factory=lambda _: runtime,
                            transition_detector=detector, watch_stream_factory=Mock)
    auto._runtime = runtime
    auto._current_header = RoundHeader(dora_marker="E")
    auto._seen_play_since_start = True
    with patch("majsoul_eye.state.frame_runtime.time.perf_counter", clock):
        auto.process(img, t=10.0)
        clock.return_value = 12.05
        following = auto.process(img, t=12.05)
    check("换局 OCR 的 1.8 秒耗时不算采集停顿",
          lambda: detector.update.called and following.active and not following.blocked)

    # 5) 常驻 Mortal：预热一次，两局复用同一个进程且都能得到建议。
    py312 = ROOT / ".vendor" / "python312" / "python.exe"
    if py312.exists() and (ROOT / ".vendor" / "mortal-akagi" / "model.py").exists():
        from majsoul_eye.mortal import MortalHost
        from majsoul_eye.protocol import load_session
        from majsoul_eye.state.live_session import LiveSession

        header, events = load_session(
            ROOT / "tests" / "fixtures" / "non_tenpai_round.json")
        seats = {1: "right", 2: "top", 3: "left"}
        own, river, opp = [], [], []
        for ev in events:
            if ev.kind == "tsumo" and ev.actor == 0:
                own.append(ev)
            elif ev.kind == "dahai" and ev.actor == 0:
                own.append(ev)
                river.append(Event("dahai", actor=0, t=ev.t + 0.1,
                                   pai=ev.pai, conf=0.95))
            elif ev.actor in seats and ev.kind == "tsumo":
                opp.append(SimpleNamespace(kind="draw", seat=seats[ev.actor],
                                           t=ev.t, conf=0.9, frame=-1,
                                           evidence="raw", delta=None))
            elif ev.actor in seats and ev.kind == "dahai":
                river.append(Event("dahai", actor=ev.actor, t=ev.t + 0.1,
                                   pai=ev.pai, conf=0.95))
                opp.append(SimpleNamespace(kind="discard", seat=seats[ev.actor],
                                           t=ev.t, tsumogiri=ev.tsumogiri,
                                           conf=0.9, frame=-1,
                                           evidence="raw", delta=None))
        argv = [str(ROOT / "scripts" / "mortal_local.cmd"), "0", "--ack-all"]
        host = MortalHost(argv, warm_timeout=120.0)
        try:
            proc = host.acquire()
            got = []
            for _ in range(2):
                with LiveSession(header, player_id=0, mortal=proc,
                                 ack_all=True, timeout=120.0,
                                 tolerance=1.0, eager=True) as s:
                    s.add_own(own)
                    s.add_river(river)
                    s.add_opp(opp)
                    got.append(s.advance(now=20.0).advice)
            check("常驻 Mortal 跨局复用",
                  lambda: all(got) and host.acquire() is proc)
        finally:
            host.close()
    else:
        print("  SKIP  本地 Mortal 运行时未安装")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
