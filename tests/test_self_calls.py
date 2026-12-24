"""t25 · 自家吃/碰/明杠与副露后强制手切的第一版识别。"""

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


def main() -> int:
    print("=" * 72)
    print("t25 · 自家副露事件")
    print("=" * 72)

    from majsoul_eye.state.own_events import OwnHandTracker, make_observation
    from majsoul_eye.state.river_tracker import RiverRemoval, RiverTracker
    from majsoul_eye.state.call_stream import (
        resolve_self_call, resolve_self_call_events)

    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]

    # 碰：暗手少了 2 张 E，进入等待副露后打牌。
    tr = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    tr.update(make_observation(base), t=0.0)
    tr.update(make_observation(base), t=0.1)
    after_pon = list(base)
    after_pon.remove("E")
    after_pon.remove("E")
    tr.update(make_observation(after_pon), t=1.0)
    tr.update(make_observation(after_pon), t=1.1)
    check("无摸牌位暗手少 2 张 → CallCandidate",
          lambda: len(tr.call_candidates) == 1
          and tr.call_candidates[0].lost == ("E", "E"))
    after_discard = list(after_pon)
    after_discard.remove("F")                  # 再打出一张 F
    tr.update(make_observation(after_discard), t=2.0)
    ev = tr.update(make_observation(after_discard), t=2.1)
    check("副露后的下一打输出强制手切",
          lambda: len(ev) == 1 and ev[0].kind == "dahai"
          and ev[0].pai == "F" and ev[0].tsumogiri is False)

    # 牌河移除记录
    class Slot:
        def __init__(self, order, label=None):
            self.order = order
            self.occupied = label is not None
            self.label = label or "?"
            self.score = 0.95
            self.sideways = False

    rt = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        rt.update({"top": [Slot(0, "E"), Slot(1, "F")]}, t=0.0)
    rt.update({"top": [Slot(1, "F")]}, t=1.0)
    rt.update({"top": [Slot(1, "F")]}, t=1.1)
    check("槽位被鸣走会记录 RiverRemoval",
          lambda: len(rt.removals) == 1 and rt.removals[0].pai == "E"
          and rt.removals[0].seat == "top")

    call = tr.call_candidates[0]
    used: set[int] = set()
    rem_top = [RiverRemoval("top", 3, "E", 0.8)]
    pon = resolve_self_call(call, rem_top, used)
    check("暗手少两张 E + 上家河 E → 碰",
          lambda: pon is not None and pon.kind == "pon" and pon.actor == 0
          and pon.target == 2 and pon.pai == "E"
          and pon.consumed == ("E", "E"))
    check("同一个牌河移除不能重复用于另一次鸣牌",
          lambda: resolve_self_call(call, rem_top, used) is None)

    from majsoul_eye.state.own_events import CallCandidate
    chi_call = CallCandidate(10.2, 1, (), (), ("1p", "2p"))
    chi = resolve_self_call(chi_call, [RiverRemoval("left", 4, "3p", 9.9)],
                            set())
    check("左家河 3p + 暗手少 1p/2p → 吃",
          lambda: chi is not None and chi.kind == "chi"
          and chi.target == 3 and chi.consumed == ("1p", "2p"))
    bad_chi = resolve_self_call(chi_call, [RiverRemoval("right", 4, "3p", 9.9)],
                               set())
    check("右家的牌不会被当成自己吃",
          lambda: bad_chi is None)
    kan_call = CallCandidate(10.2, 1, (), (), ("9s", "9s", "9s"))
    kan = resolve_self_call(kan_call, [RiverRemoval("top", 5, "9s", 9.9)],
                            set())
    check("暗手少三张 9s + 河 9s → 明杠",
          lambda: kan is not None and kan.kind == "daiminkan"
          and kan.consumed == ("9s", "9s", "9s"))

    # 大明杠后要从岭上摸一张；实时画面常把“杠 + 岭上摸牌”合成一次手牌变化。
    daiminkan_call = CallCandidate(
        10.2, 1, ("9s", "9s", "9s", "7m"), ("7m", "4s"),
        ("9s", "9s", "9s"), meld_added=("9s", "9s", "9s", "9s"))
    daiminkan_events = resolve_self_call_events(
        daiminkan_call, [RiverRemoval("top", 5, "9s", 9.9)], set())
    check("大明杠候选补齐岭上摸牌",
          lambda: [e.kind for e in daiminkan_events] == ["daiminkan", "tsumo"]
          and daiminkan_events[1].pai == "4s"
          and daiminkan_events[1].t > daiminkan_events[0].t)
    red_pon_call = CallCandidate(10.2, 1, (), (), ("5p", "5pr"))
    red_pon = resolve_self_call(red_pon_call,
                                [RiverRemoval("top", 6, "5pr", 9.9)], set())
    check("赤五参与碰时按基础牌名匹配",
          lambda: red_pon is not None and red_pon.kind == "pon")

    merged_chi = CallCandidate(
        10.0, 1, (), (), ("4s", "6p", "7p"),
        meld_added=("5p", "6p", "7p"))
    used_chi: set[int] = set()
    merged_events = resolve_self_call_events(
        merged_chi, [RiverRemoval("left", 7, "5p", 7.4)], used_chi)
    check("合并的吃+打牌一次解析出吃和随后手切",
          lambda: [e.kind for e in merged_events] == ["chi", "dahai"]
          and merged_events[0].target == 3
          and merged_events[0].consumed == ("6p", "7p")
          and merged_events[1].pai == "4s"
          and merged_events[1].tsumogiri is False
          and used_chi == {0})
    merged_pon = CallCandidate(
        10.0, 1, (), (), ("F", "E", "E"),
        meld_added=("E", "E", "E"))
    pon_events = resolve_self_call_events(
        merged_pon, [RiverRemoval("top", 7, "E", 9.5)], set())
    check("合并的碰+打牌也能拆成两条事件",
          lambda: [e.kind for e in pon_events] == ["pon", "dahai"]
          and pon_events[0].consumed == ("E", "E")
          and pon_events[1].pai == "F")

    # FrameRuntime 集成：解析成功的自家碰应作为协议事件送入 Session，
    # 同一时刻的 meld 候选不再重复触发阻塞。
    from types import SimpleNamespace
    from PIL import Image
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.state.frame_stream import FrameSignals

    class FakeOwnTracker:
        def __init__(self):
            self.call_candidates = [
                CallCandidate(1.0, 10, (), (), ("E", "E"))]
            self.meld_candidates = [(1.0, 13, 11)]

    class FakeRiverTracker:
        removals = [RiverRemoval("top", 3, "E", 0.8)]

    class FakeFrameStream:
        def __init__(self):
            self.own_tracker = FakeOwnTracker()
            self.river_tracker = FakeRiverTracker()

        def process(self, im, *, t, frame=-1, read_field=False):
            return FrameSignals(own=make_observation([]), grids={}, t=t,
                                frame=frame, own_events=[], river_events=[])

    class FakeReader:
        frame_w, frame_h = 1920, 1080

        def read(self, im):
            return {}

    class FakeOpp:
        def schedule_discard(self, *a, **k):
            pass

        def update(self, curves, *, t, frame=-1):
            return []

    class FakeSession:
        def __init__(self):
            self.own, self.opp, self.river = [], [], []

        def add_own(self, events):
            self.own.extend(events)

        def add_river(self, events):
            self.river.extend(events)

        def add_opp(self, events):
            self.opp.extend(events)

        def advance(self, now):
            return SimpleNamespace(advice=None, blocked=False, note="")

    sess = FakeSession()
    runtime = FrameRuntime(sess, frame_stream=FakeFrameStream(),
                           curve_reader=FakeReader(), opp_tracker=FakeOpp())
    runtime.process(Image.new("RGB", (1920, 1080)), t=1.2, frame=10)
    check("自家碰作为协议事件进入 Session",
          lambda: any(e.kind == "pon" and e.target == 2 for e in sess.own))
    check("已解析的碰不再产生 meld 阻塞",
          lambda: not any(h.kind == "meld" for h in sess.opp))

    # 真实录像回归：横放的被鸣牌 4m 在副露区曾被读成 C（置信度 0.22），
    # 合并的碰+打牌因此无法解析、整局在副露后立刻阻塞。现在按裁切框宽高比
    # 识别横放牌，并允许副露区读数有噪声。
    from majsoul_eye.vision.own_hand import read_own_hand
    from majsoul_eye.vision.classifier import load_classifier
    fixture = ROOT / "tests" / "fixtures" / "real_self_pon_rotated.jpg"
    if fixture.exists():
        obs = read_own_hand(Image.open(fixture).convert("RGB"),
                            classifier=load_classifier())
        check("真实副露帧：横放 4m/赤 5s 读对",
              lambda: [t.label for t in obs.melds]
              == ["4m", "4m", "4m", "5sr", "4s", "6s"])
        check("真实副露帧：暗手 7 张",
              lambda: obs.hand_tiles
              == ["3m", "3m", "3m", "5m", "7m", "7m", "8p"])
    else:
        print("  SKIP  缺少 real_self_pon_rotated.jpg")

    noisy_pon = CallCandidate(
        123.484, 3360, (), (), ("4m", "4m", "7p"),
        meld_added=("4m", "4m", "C"))
    used_pon: set[int] = set()
    pon_events = resolve_self_call_events(
        noisy_pon, [RiverRemoval("top", 11, "4m", 122.198)], used_pon)
    check("副露区错读一张 C 仍能解析碰 + 手切",
          lambda: [e.kind for e in pon_events] == ["pon", "dahai"]
          and pon_events[0].consumed == ("4m", "4m")
          and pon_events[0].target == 2
          and pon_events[1].pai == "7p"
          and used_pon == {0})

    noisy_chi = CallCandidate(
        168.46, 1, (), (), ("4s", "6s", "9m"),
        meld_added=("5mr", "4s", "6s"))
    chi_events = resolve_self_call_events(
        noisy_chi, [RiverRemoval("left", 11, "5sr", 167.9)], set())
    check("副露区把赤 5s 读成 5mr 仍能解析吃 + 手切",
          lambda: [e.kind for e in chi_events] == ["chi", "dahai"]
          and chi_events[0].consumed == ("4s", "6s")
          and chi_events[0].target == 3
          and chi_events[1].pai == "9m")

    noise_first = resolve_self_call(
        CallCandidate(10.2, 1, (), (), ("1p", "2p")),
        [RiverRemoval("left", 4, "3p", 9.9),
         RiverRemoval("top", 5, "9s", 10.1)], set())
    check("最近一次移除是噪声时继续匹配更早的被鸣牌",
          lambda: noise_first is not None and noise_first.kind == "chi"
          and noise_first.pai == "3p")

    ambiguous = CallCandidate(
        10.0, 1, (), (), ("2s", "3s", "5s"), meld_added=("?", "?", "?"))
    check("多个合法解释且副露区不可读时保守放弃",
          lambda: resolve_self_call_events(
              ambiguous, [RiverRemoval("left", 4, "4s", 9.8)], set()) == [])
    labelled = CallCandidate(
        10.0, 1, (), (), ("2s", "3s", "5s"),
        meld_added=("2s", "3s", "4s"))
    labelled_events = resolve_self_call_events(
        labelled, [RiverRemoval("left", 4, "4s", 9.8)], set())
    check("多个合法解释时用副露区牌名投票",
          lambda: [e.kind for e in labelled_events] == ["chi", "dahai"]
          and labelled_events[0].consumed == ("2s", "3s")
          and labelled_events[1].pai == "5s")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
