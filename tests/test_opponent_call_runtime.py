"""t31 · 对家副露解析接入 FrameRuntime 的延迟重试与阻塞回退。"""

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


class FakeOwnTracker:
    def __init__(self):
        self.call_candidates = []
        self.meld_candidates = []


class FakeRiverTracker:
    def __init__(self, removals):
        self.removals = removals


class FakeFrameStream:
    def __init__(self, removals):
        self.clf = None
        self.own_tracker = FakeOwnTracker()
        self.river_tracker = FakeRiverTracker(removals)
        self.own_events = []
        self.river_events = []

    def process(self, im, *, t, frame=-1, read_field=False):
        from majsoul_eye.state.frame_stream import FrameSignals
        return FrameSignals(own=None, grids={}, t=t, frame=frame,
                            own_events=list(self.own_events),
                            river_events=list(self.river_events))


class FakeCurveReader:
    frame_w, frame_h = 1920, 1080

    def read(self, im):
        return {}


class FakeOppTracker:
    def __init__(self, hint):
        self.hint = hint
        self.emitted = False
        self.resumed = []

    def schedule_discard(self, *a, **k):
        pass

    def update(self, curves, *, t, frame=-1):
        if not self.emitted:
            self.emitted = True
            return [self.hint]
        return []

    def on_call_resolved(self, seat, kind, **kwargs):
        self.resumed.append((seat, kind))


class FakeSession:
    def __init__(self, header=None):
        self.header = header
        self.own, self.river, self.opp, self.direct = [], [], [], []

    def add_own(self, events):
        self.own.extend(events)

    def add_river(self, events):
        self.river.extend(events)

    def add_opp(self, events):
        self.opp.extend(events)

    def add_direct(self, events):
        self.direct.extend(events)

    def advance(self, now):
        return SimpleNamespace(blocked=False, actions=[], advice=None, note="")


def make_runtime(reader, removals, hint=None, *, header=None, dora_reader=None,
                 recovering=False):
    from PIL import Image
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.state.opponent_stream import OpponentHint

    fs = FakeFrameStream(removals)
    tracker = FakeOppTracker(OpponentHint(
        "meld", "top", 5.0, frame=0, conf=0.8, evidence="hand shrink"))
    if recovering:
        tracker.canceled = []
        tracker.hand_recovered = lambda seat: True
        tracker.cancel_meld = lambda seat: tracker.canceled.append(seat)
    sess = FakeSession(header)
    rt = FrameRuntime(sess, frame_stream=fs, curve_reader=FakeCurveReader(),
                      opp_tracker=tracker, meld_snapshot_reader=reader,
                      dora_observation_reader=dora_reader,
                      tolerance=1.0, opp_call_retry_sec=0.2)
    return rt, sess, tracker, Image.new("RGB", (1920, 1080))


def main() -> int:
    print("=" * 72)
    print("t31 · 对家副露接入 FrameRuntime")
    print("=" * 72)
    from majsoul_eye.state.river_tracker import RiverRemoval
    from majsoul_eye.vision.meld_reader import MeldSnapshot

    removals = [RiverRemoval("right", 2, "E", 5.0)]
    snapshots = iter([MeldSnapshot.from_labels("top", []),
                      MeldSnapshot.from_labels("top", ["E", "E", "E"])])
    rt, sess, tracker, img = make_runtime(
        lambda im, seat, hand_boxes=None: next(snapshots), removals, None)
    rt.process(img, t=5.0, frame=0)
    check("副露提示先进入挂起队列，不立即阻塞",
          lambda: "top" in rt._pending_opp_calls
          and not any(h.kind == "meld" for h in sess.opp))
    rt.process(img, t=5.9, frame=1)
    check("首轮快照尚未看到新增牌时继续等待",
          lambda: "top" in rt._pending_opp_calls and not sess.direct)
    rt.process(img, t=6.2, frame=2)
    check("延迟重试读到副露牌后生成对家碰事件",
          lambda: len(sess.direct) == 1
          and sess.direct[0].kind == "pon"
          and sess.direct[0].actor == 2 and sess.direct[0].target == 1)
    check("解析成功后跟踪器被通知恢复，挂起队列清空",
          lambda: tracker.resumed == [("top", "pon")]
          and "top" not in rt._pending_opp_calls)

    # 晚到的副露提示：自己在 2.7s 被鸣的牌在 5.0s 才看到手牌收缩。
    late_removals = [RiverRemoval("right", 2, "E", 2.7)]
    late_snapshots = iter([MeldSnapshot.from_labels("top", []),
                           MeldSnapshot.from_labels("top", ["E", "E", "E"])])
    late_rt, late_sess, late_tracker, late_img = make_runtime(
        lambda im, seat, hand_boxes=None: next(late_snapshots), late_removals, None)
    for ltt in (5.0, 5.9, 6.2):
        late_rt.process(late_img, t=ltt, frame=int(ltt * 10))
    check("鸣牌提示迟到时仍用 2 秒以上的上游牌河移除解析",
          lambda: len(late_sess.direct) == 1
          and late_sess.direct[0].kind == "pon"
          and late_sess.direct[0].actor == 2)

    # 立直动画盖住牌河，宣言牌的移除比手牌开始收缩晚 0.909s。
    for labels, expected in [(["9p", "8p", "7p"], True), (["9p", "8p", "?"], False)]:
        delayed, delayed_sess, _, delayed_img = make_runtime(
            lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top", labels),
            [RiverRemoval("right", 9, "7p", 5.909)])
        delayed.process(delayed_img, t=5.0)
        delayed.process(delayed_img, t=6.31)
        check(f"迟到的宣言牌移除只接受完整匹配 {labels}",
              lambda: bool(delayed_sess.direct) == expected and (
                  not expected or (delayed_sess.direct[0].kind == "chi"
                                   and delayed_sess.direct[0].pai == "7p")))

    # 第一帧可读的副露快照已经越过 1.85 秒期限，仍有完整的顺子证据。
    final, f_session, _, f_img = make_runtime(
        lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top", ["8s", "7s", "6s"]),
        [RiverRemoval("right", 9, "6s", 5.554)])
    final.process(f_img, t=5)
    final.process(f_img, t=6.931)
    check("稀疏采样超时前最后核对完整副露",
          lambda: [e.kind for e in f_session.direct] == ["chi"])

    # 超时：一直看不到副露牌时，回退为 meld 阻塞提示。
    removals2 = [RiverRemoval("right", 2, "E", 5.0)]
    rt2, sess2, tracker2, img2 = make_runtime(
        lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top", []), removals2, None)
    for tt in (5.0, 5.9, 6.2, 6.9):
        rt2.process(img2, t=tt, frame=int(tt * 10))
    check("超时后回退为 meld 阻塞提示",
          lambda: any(h.kind == "meld" and h.seat == "top" for h in sess2.opp)
          and not sess2.direct and not rt2._pending_opp_calls)

    # 手牌区回到原宽度且副露区没有新增牌：这是动画遮挡，不是副露。
    rt3, sess3, tracker3, img3 = make_runtime(
        lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top", []), [],
        recovering=True)
    for tt in (5.0, 5.9, 6.2):
        rt3.process(img3, t=tt, frame=int(tt * 10))
    check("手牌恢复后取消假 meld，不阻塞整局",
          lambda: tracker3.canceled == ["top"]
          and not any(h.kind == "meld" for h in sess3.opp)
          and not rt3._pending_opp_calls)

    # 对家明杠：解析后读新增宝牌指示牌，发送 dora 事件。
    from types import SimpleNamespace as NS
    from majsoul_eye.vision.dora_reader import DoraObservation

    kan_removals = [RiverRemoval("right", 2, "9s", 5.0)]
    kan_snapshots = iter([MeldSnapshot.from_labels("top", []),
                          MeldSnapshot.from_labels("top", ["9s", "9s", "9s"],
                                                   total=4)])
    kan_rt, kan_sess, kan_tracker, kan_img = make_runtime(
        lambda im, seat, hand_boxes=None: next(kan_snapshots), kan_removals,
        header=NS(dora_marker="5p"),
        dora_reader=lambda im: DoraObservation(("5p", "1s"), (0.9, 0.9),
                                               ((0, 0, 1, 1), (2, 0, 3, 1))))
    for tt in (5.0, 5.9, 6.2):
        kan_rt.process(kan_img, t=tt, frame=int(tt * 10))
    check("对家明杠被解析并通知跟踪器",
          lambda: any(e.kind == "daiminkan" for e in kan_sess.direct)
          and kan_tracker.resumed == [("top", "daiminkan")])
    check("明杠后新增指示牌产生 dora 事件",
          lambda: any(e.kind == "dora" and e.dora_marker == "1s"
                      for e in kan_sess.direct))

    # 自家暗杠：dora 的时间戳应落在 ankan 与岭上 tsumo 之间。
    from majsoul_eye.protocol import Event
    self_rt, self_sess, self_tracker, self_img = make_runtime(
        lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top", []), [],
        header=NS(dora_marker="5p"),
        dora_reader=lambda im: DoraObservation(("5p", "1s"), (0.9, 0.9),
                                               ((0, 0, 1, 1), (2, 0, 3, 1))))
    self_tracker.emitted = True
    self_rt.frame_stream.own_events = [
        Event("ankan", actor=0, t=5.0, pai="5m",
              consumed=("5m",) * 4),
        Event("tsumo", actor=0, t=5.01, pai="6s"),
    ]
    self_rt.process(self_img, t=5.2, frame=52)
    dora = [e for e in self_sess.direct if e.kind == "dora"]
    check("自家暗杠的 dora 排在 ankan 与岭上摸牌之间",
          lambda: len(dora) == 1
          and 5.0 < dora[0].t < 5.01)

    # 对家暗杠：没有牌河移除，只靠副露区新增 4 块含牌背来解析。
    ankan_snapshots = iter([MeldSnapshot.from_labels("top", []),
                            MeldSnapshot.from_labels("top", ["9s", "9s"],
                                                     total=4)])
    ankan_rt, ankan_sess, ankan_tracker, ankan_img = make_runtime(
        lambda im, seat, hand_boxes=None: next(ankan_snapshots), [])
    for tt in (5.0, 5.9, 6.2):
        ankan_rt.process(ankan_img, t=tt, frame=int(tt * 10))
    check("无牌河移除也能解析对家暗杠",
          lambda: any(e.kind == "ankan" for e in ankan_sess.direct)
          and ankan_tracker.resumed == [("top", "ankan")])

    # 对家加杠：加杠只让暗手少 1 张，靠该家弃牌时的副露区快照识别。
    kakan_rt, kakan_sess, kakan_tracker, kakan_img = make_runtime(
        lambda im, seat, hand_boxes=None: MeldSnapshot.from_labels("top",
                                                  ["E", "E", "E", "E"]), [])
    kakan_tracker.emitted = True
    kakan_rt._opp_meld_snapshots["top"] = MeldSnapshot.from_labels(
        "top", ["E", "E", "E"])
    kakan_rt.frame_stream.river_events = [
        Event("dahai", actor=2, t=5.0, pai="E")]
    kakan_rt.process(kakan_img, t=5.0, frame=50)
    check("对家弃牌前读快照，识别加杠事件",
          lambda: any(e.kind == "kakan" for e in kakan_sess.direct)
          and kakan_tracker.resumed == [("top", "kakan")])
    check("加杠轮补发两次未知摸牌",
          lambda: [h.kind for h in kakan_sess.opp].count("draw") == 2)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
