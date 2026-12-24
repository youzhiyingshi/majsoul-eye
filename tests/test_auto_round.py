"""t24 · 干净发牌帧检测、庄家第 14 张与自动开局/阻塞后重等。"""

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
    def __init__(self, occupied=False):
        self.occupied = occupied


def grids(*, any_occupied=False):
    out = {}
    for seat in ("self", "top", "left", "right"):
        slots = [Slot(False) for _ in range(24)]
        if any_occupied and seat == "right":
            slots[0].occupied = True
        out[seat] = slots
    return out


class StaticFieldReader:
    def __init__(self, obs_factory):
        self._factory = obs_factory
        self.calls = 0

    def read(self, img):
        self.calls += 1
        return self._factory(self.calls)


class SeqFieldReader:
    def __init__(self, observations):
        self._obs = list(observations)
        self.calls = 0

    def read(self, img):
        self.calls += 1
        idx = min(self.calls - 1, len(self._obs) - 1)
        return self._obs[idx]


def main() -> int:
    print("=" * 72)
    print("t24 · 自动开局")
    print("=" * 72)

    from PIL import Image
    from majsoul_eye.protocol import RoundHeader
    from majsoul_eye.state.auto_round import (
        AutoRoundRuntime, CleanStartDetector)
    from majsoul_eye.state.frame_stream import FrameSignals
    from majsoul_eye.state.own_events import OwnHandTracker, make_observation
    from majsoul_eye.vision.field_reader import FieldObservation

    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]
    img = Image.new("RGB", (1920, 1080))

    # 庄家开局已经带独立摸牌：prime 13 张基线后应产出 tsumo W。
    tr = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25)
    tr.prime(make_observation(base), t=0.0, frame=0)
    e1 = tr.update(make_observation(base, "W"), t=1.0, frame=10)
    e2 = tr.update(make_observation(base, "W"), t=1.3, frame=12)
    check("prime 后庄家第 14 张会触发 tsumo",
          lambda: e1 == [] and len(e2) == 1 and e2[0].kind == "tsumo"
          and e2[0].pai == "W")

    complete = FieldObservation(
        bakaze="E", kyoku=1, honba=0, kyotaku=0, oya=0,
        scores=(25000, 25000, 25000, 25000), dora_marker="5p")
    partial = FieldObservation(
        bakaze=None, kyoku=1, honba=0, kyotaku=0, oya=0,
        scores=(25000, 25000, 25000, 25000), dora_marker="5p")

    reader = SeqFieldReader([partial, complete])
    det = CleanStartDetector(reader, stable_sec=0.1, field_retry_sec=0.5)
    own = make_observation(base)
    check("干净发牌首帧只开始计时",
          lambda: det.update(img, own, grids(), t=0.0) is None)
    check("OCR 缺场风时不草率开局并等待重试",
          lambda: det.update(img, own, grids(), t=0.2) is None
          and reader.calls == 1)
    check("重试间隔内不重复 OCR",
          lambda: det.update(img, own, grids(), t=0.4) is None
          and reader.calls == 1)
    clean = det.update(img, own, grids(), t=0.75)
    check("补全场风后产出 CleanStart",
          lambda: clean is not None and reader.calls == 2
          and clean.header.bakaze == "E"
          and clean.header.tehais[0] == tuple(base))
    check("同一个发牌帧只产出一次",
          lambda: det.update(img, own, grids(), t=0.9) is None)
    check("有牌河时不算发牌帧",
          lambda: CleanStartDetector(StaticFieldReader(lambda n: complete))
          .update(img, own, grids(any_occupied=True), t=1.0) is None)

    det2 = CleanStartDetector(StaticFieldReader(lambda n: complete),
                              stable_sec=0.0, field_retry_sec=0.0)
    dealer = det2.update(img, make_observation(base, "W"), grids(), t=0.0)
    check("庄家开局第 14 张允许作为干净开局",
          lambda: dealer is not None and dealer.drew_initial
          and dealer.header.tehais[0] == tuple(base))

    from dataclasses import replace
    start69 = replace(complete, remaining=69)
    det69 = CleanStartDetector(StaticFieldReader(lambda n: start69),
                                  stable_sec=1.0, field_retry_sec=0.5)
    clean69 = det69.update(img, own, grids(), t=0.0)
    check("余69 可直接确认新局，无需等待稳定窗口",
          lambda: clean69 is not None
          and clean69.header.bakaze == "E"
          and clean69.header.tehais[0] == tuple(base))

    low_conf_own = make_observation(base)
    low_conf_own.concealed[0] = replace(low_conf_own.concealed[0], score=0.2)
    det_low = CleanStartDetector(StaticFieldReader(lambda n: start69),
                                 stable_sec=0.0, field_retry_sec=0.0)
    check("低置信度手牌不会作为开局快照",
          lambda: det_low.update(img, low_conf_own, grids(), t=0.0) is None)

    start69b = replace(complete, remaining=69)
    reader69 = SeqFieldReader([partial, start69b])
    det69b = CleanStartDetector(reader69, stable_sec=1.0,
                                 field_retry_sec=0.25)
    q0 = det69b.update(img, own, grids(), t=0.0)
    q1 = det69b.update(img, own, grids(), t=0.3)
    check("余69 窗口内场况缺字段会按短间隔补读并开局",
          lambda: q0 is None and q1 is not None and reader69.calls == 2)

    # ---- AutoRoundRuntime 编排：启动、阻塞后关闭并等待下一局 ----
    class FakeTracker:
        def __init__(self):
            self.primes = []

        def prime(self, obs, t=0.0, frame=-1):
            self.primes.append((tuple(obs.hand_tiles), obs.drawn))

    class FakeRuntimeStream:
        def __init__(self):
            self.own_tracker = FakeTracker()

    class FakeSession:
        blocked = False
        note = ""

        def close(self):
            pass

    class FakeRuntime:
        def __init__(self):
            self.frame_stream = FakeRuntimeStream()
            self.session = FakeSession()
            self.calls = 0
            self.closed = False

        def process(self, im, *, t, frame=-1, read_field=False):
            self.calls += 1
            if self.calls >= 2:
                self.session.blocked = True
                self.session.note = "副露阻塞"
            return SimpleNamespace(session=SimpleNamespace(
                blocked=self.session.blocked, note=self.session.note,
                advice={"type": "dahai", "pai": "S"}))

        def close(self):
            self.closed = True

    class FakeWatchStream:
        def __init__(self, signals):
            self._signals = list(signals)

        def process(self, im, *, t, frame=-1, read_field=False):
            if self._signals:
                return self._signals.pop(0)
            return FrameSignals(own=make_observation(base), grids=grids(),
                                own_events=[], river_events=[])

    signals = [FrameSignals(own=own, grids=grids(), own_events=[],
                            river_events=[]) for _ in range(4)]
    watch = FakeWatchStream(signals)
    runtimes = []

    def factory(clean):
        rt = FakeRuntime()
        runtimes.append(rt)
        return rt

    det3 = CleanStartDetector(StaticFieldReader(lambda n: complete),
                              stable_sec=0.0, field_retry_sec=0.0)
    manager = AutoRoundRuntime(runtime_factory=factory, detector=det3,
                               watch_stream_factory=lambda: watch)
    u1 = manager.process(img, t=0.0, frame=0)
    check("干净帧自动创建运行时",
          lambda: u1.started and u1.active and len(runtimes) == 1)
    check("启动前用无摸牌 13 张 prime 自家跟踪器",
          lambda: runtimes[0].frame_stream.own_tracker.primes
          == [(tuple(base), None)])
    u2 = manager.process(img, t=0.5, frame=1)
    check("Session 阻塞后关闭运行时并返回非活动",
          lambda: u2.blocked and not u2.active
          and runtimes[0].closed and manager.runtime is None)
    u3 = manager.process(img, t=1.0, frame=2)
    check("阻塞后下一干净发牌帧会重新开局",
          lambda: u3.started and len(runtimes) == 2)
    manager.end_round()
    check("手动结束会关闭当前运行时",
          lambda: manager.runtime is None and runtimes[1].closed)

    # ---- 运行中检测到新局：牌河为空、自家13张、场况头变化 ----
    h1 = complete.to_header(base)
    header2 = FieldObservation(
        bakaze="E", kyoku=2, honba=0, kyotaku=0, oya=1,
        scores=(25000, 24000, 25000, 26000), dora_marker="3m").to_header(base)

    class FakeRuntime2:
        def __init__(self):
            self.frame_stream = FakeRuntimeStream()
            self.session = SimpleNamespace(blocked=False, note="", advice=None)
            self.closed = False
            self.queue = []

        def process(self, im, *, t, frame=-1, read_field=False):
            sig = self.queue.pop(0) if self.queue else SimpleNamespace(
                own=make_observation(base), grids=grids())
            return SimpleNamespace(
                session=SimpleNamespace(blocked=False, note="",
                                        advice={"type": "dahai", "pai": "S"}),
                signals=sig)

        def close(self):
            self.closed = True

    nonclean = SimpleNamespace(own=own, grids=grids(any_occupied=True))
    clean_sig = SimpleNamespace(own=own, grids=grids())
    starts = []
    made = []

    def factory2(clean_obj):
        rt = FakeRuntime2()
        starts.append(clean_obj.header)
        made.append(rt)
        rt.queue = [clean_sig] if len(made) == 1 else [clean_sig]
        return rt

    init_clean = FrameSignals(own=own, grids=grids(), own_events=[],
                              river_events=[])
    watch2 = FakeWatchStream([init_clean, nonclean, clean_sig])

    # 用动态序列的 field reader：初始检测给 h1，运行中换局检测给 header2。
    class TwoHeaderReader:
        def __init__(self):
            self.calls = 0

        def read(self, img):
            self.calls += 1
            if self.calls == 1:
                return complete
            return FieldObservation(
                bakaze="E", kyoku=2, honba=0, kyotaku=0, oya=1,
                scores=(25000, 24000, 25000, 26000), dora_marker="3m")

    # 两个 detector 共用一个 reader：第一次调用是初始开局，第二次是新局检测。
    rdr = TwoHeaderReader()
    det_init = CleanStartDetector(rdr, stable_sec=0.0, field_retry_sec=0.0)
    det_trans = CleanStartDetector(rdr, stable_sec=0.0, field_retry_sec=0.0)
    mgr2 = AutoRoundRuntime(runtime_factory=factory2, detector=det_init,
                            transition_detector=det_trans,
                            watch_stream_factory=lambda: watch2)
    a = mgr2.process(img, t=0.0, frame=0)
    # FakeRuntime2.process popped clean_sig during startup; queue is now empty,
    # so a live non-clean frame below is injected directly.
    made[0].queue = [nonclean, clean_sig]
    b = mgr2.process(img, t=0.5, frame=1)
    ok_after_nonclean = bool(a.started and b.active
                            and len(made[0].queue) == 1)
    c = mgr2.process(img, t=1.0, frame=2)
    check("运行中首个非干净帧只记录已进入打牌阶段",
          lambda: ok_after_nonclean)
    check("再次出现干净发牌帧且场况变化时自动换新 Session",
          lambda: c.started and c.note == "detected new round"
          and len(starts) == 2 and starts[0].kyoku == 1 and starts[1].kyoku == 2
          and made[0].closed and mgr2.runtime is made[1])
    check("旧 Session 关闭后新 Session 仍处于活动状态",
          lambda: c.active and c.clean is not None
          and c.clean.header.kyoku == 2)

    # 首打被碰后短暂空河，暗手只有一张变化。不能重复跑换局识别。
    called = make_observation(base[:-1] + ["9m"])
    made[-1].session.committed_events = [SimpleNamespace(kind="tsumo"),
                                         SimpleNamespace(kind="dahai")]
    made[-1].queue = [nonclean, SimpleNamespace(own=called, grids=grids())]
    before = rdr.calls
    mgr2.process(img, t=2.0)
    after_call = mgr2.process(img, t=2.3)
    check("首打被鸣导致空河不会重复读取场况",
          lambda: after_call.active and not after_call.started and rdr.calls == before)

    # 牌谱切换相对庄位时，必须先停止旧视角，再从新画面确认局头。
    from unittest.mock import patch
    mgr2._in_replay = True
    previous = mgr2.runtime
    with patch("majsoul_eye.state.auto_round.replay_controls_visible", return_value=True), \
            patch("majsoul_eye.state.auto_round.FieldReader.read_dealer",
                  return_value=(2, {"top": .20})):
        mgr2.process(img, t=2.6)
    check("切换牌谱视角不拼接两副暗手", lambda: previous.closed and mgr2.runtime is not previous)

    # 结算画面让自家暗手区消失：持续 0.8s 后关闭 Session，等待下一局。
    hidden_sig = SimpleNamespace(own=SimpleNamespace(concealed=[],
                                                     drawn=None, melds=[]),
                                 grids=grids())
    clean_sig2 = SimpleNamespace(own=own, grids=grids())
    init_clean2 = FrameSignals(own=own, grids=grids(), own_events=[],
                               river_events=[])
    watch3 = FakeWatchStream([init_clean2])
    starts3 = []
    made3 = []

    def factory3(clean_obj):
        rt = FakeRuntime2()
        starts3.append(clean_obj.header)
        made3.append(rt)
        rt.queue = [clean_sig2]
        return rt

    mgr3 = AutoRoundRuntime(
        runtime_factory=factory3,
        detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        transition_detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        watch_stream_factory=lambda: watch3)
    mgr3.process(img, t=0.0, frame=0)       # 开局
    made3[0].queue = [hidden_sig, hidden_sig, hidden_sig, hidden_sig]
    e1 = mgr3.process(img, t=0.5, frame=1)
    e2 = mgr3.process(img, t=0.8, frame=2)
    e3 = mgr3.process(img, t=1.2, frame=3)
    e4 = mgr3.process(img, t=1.5, frame=4)
    check("自家手牌区持续消失后结束本局 Session",
          lambda: e3.active and not e4.active
          and "本局结束" in e4.note
          and made3[0].closed and mgr3.runtime is None)

    hidden2_sig = SimpleNamespace(
        own=SimpleNamespace(concealed=["1m", "2m"], drawn=None, melds=[]),
        grids=grids())
    watch4 = FakeWatchStream([init_clean2])
    made4 = []

    def factory4(clean_obj):
        rt = FakeRuntime2()
        made4.append(rt)
        rt.queue = [hidden2_sig, hidden2_sig, hidden2_sig, hidden2_sig]
        return rt

    mgr4 = AutoRoundRuntime(
        runtime_factory=factory4,
        detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        transition_detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        watch_stream_factory=lambda: watch4)
    mgr4.process(img, t=0.0, frame=0)
    made4[0].queue = [hidden2_sig, hidden2_sig, hidden2_sig, hidden2_sig]
    h1 = mgr4.process(img, t=0.5, frame=1)
    h2 = mgr4.process(img, t=0.8, frame=2)
    h3 = mgr4.process(img, t=1.2, frame=3)
    h4 = mgr4.process(img, t=1.5, frame=4)
    check("无副露暗手持续只剩 2 张时也结束本局",
          lambda: h3.active and not h4.active
          and made4[0].closed and mgr4.runtime is None)

    hidden3_sig = SimpleNamespace(
        own=SimpleNamespace(concealed=["1m", "2m"], drawn=None,
                            melds=["?"]),
        grids=grids())
    watch5 = FakeWatchStream([init_clean2])
    made5 = []

    def factory5(clean_obj):
        rt = FakeRuntime2()
        made5.append(rt)
        return rt

    mgr5 = AutoRoundRuntime(
        runtime_factory=factory5,
        detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        transition_detector=CleanStartDetector(
            StaticFieldReader(lambda _n: complete),
            stable_sec=0.0, field_retry_sec=0.0),
        watch_stream_factory=lambda: watch5)
    mgr5.process(img, t=0.0, frame=0)
    made5[0].queue = [hidden3_sig, hidden3_sig, hidden3_sig, hidden3_sig]
    g1 = mgr5.process(img, t=0.5, frame=1)
    g2 = mgr5.process(img, t=0.8, frame=2)
    g3 = mgr5.process(img, t=1.2, frame=3)
    g4 = mgr5.process(img, t=1.5, frame=4)
    check("暗手 2 张 + 一副露的展示画面也结束本局",
          lambda: g3.active and not g4.active
          and made5[0].closed and mgr5.runtime is None)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
