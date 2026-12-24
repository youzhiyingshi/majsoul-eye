"""t15 · 自家摸打事件与摸切/手切回归。"""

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
    print("t15 · 自家摸打事件")
    print("=" * 72)

    from majsoul_eye.state.own_events import OwnHandTracker, make_observation

    base = ["1m", "2m", "3m", "4p", "5pr", "6p", "7s", "8s", "9s", "E", "E", "F", "F"]

    tr = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    check("初始稳定手牌只建立基线",
          lambda: tr.update(make_observation(base), t=0, frame=0) == [])
    check("第二帧同一手牌不出事件",
          lambda: tr.update(make_observation(base), t=1, frame=1) == [])

    check("摸到牌第一帧不提交",
          lambda: tr.update(make_observation(base, "6s"), t=2, frame=2) == [])
    evs = tr.update(make_observation(base, "6s"), t=3, frame=3)
    check("连续两帧有摸牌位 → tsumo",
          lambda: len(evs) == 1 and evs[0].kind == "tsumo"
          and evs[0].pai == "6s" and evs[0].actor == 0)

    check("打出后第一帧不提交",
          lambda: tr.update(make_observation(
              ["1m", "2m", "3m", "4p", "5pr", "6p", "7s", "8s", "9s",
               "E", "E", "F", "F"]), t=4, frame=4) == [])
    # 上一步是摸切：暗手应当回到原集合，6s 被弃掉；用有变化的暗手模拟手切更清楚。
    # 先恢复成原 13 张（摸切）验证 tsumogiri。
    cut_evs = tr.update(make_observation(base), t=5, frame=5)
    check("暗手不变、摸牌位消失 → 摸切",
          lambda: len(cut_evs) == 1 and cut_evs[0].kind == "dahai"
          and cut_evs[0].pai == "6s" and cut_evs[0].tsumogiri is True)

    # 下一次：摸到 3s，暗手保留 3s、打出 9s → 手切
    for _ in range(2):
        tr.update(make_observation(base, "3s"), t=6, frame=6)
    tedashi_hand = ["1m", "2m", "3m", "4p", "5pr", "6p", "7s", "8s", "3s",
                    "E", "E", "F", "F"]
    tr.update(make_observation(tedashi_hand), t=7, frame=7)
    evs2 = tr.update(make_observation(tedashi_hand), t=8, frame=8)
    check("暗手少了 9s、多了刚摸的 3s → 手切 9s",
          lambda: len(evs2) == 1 and evs2[0].kind == "dahai"
          and evs2[0].pai == "9s" and evs2[0].tsumogiri is False)

    # 单帧识别抖动：手牌少一张又恢复，不应产生事件
    tr2 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr2.update(make_observation(base))
    tr2.update(make_observation(base[:-1]))
    check("单帧缺牌后恢复，不产生事件",
          lambda: tr2.update(make_observation(base)) == [])

    # 暗手一次少三张：按副露候选处理，不伪造打牌
    tr3 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr3.update(make_observation(base))
    tr3.update(make_observation(base[:-3]))
    check("一次少三张 → 记副露候选，不出打牌",
          lambda: tr3.update(make_observation(base[:-3])) == []
          and len(tr3.meld_candidates) == 1)

    # 同一对子打出其中一张时，集合差分仍然正确
    tr4 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr4.update(make_observation(base, "3s"))
    hand = base.copy()
    hand.pop(10)            # 手切一张 E 后，摸到的 3s 补进 13 张暗手
    hand.append("3s")
    tr4.update(make_observation(hand))
    ev4 = tr4.update(make_observation(hand))
    check("对子被手切一张时按多重集合算 1 张",
          lambda: len(ev4) == 1 and ev4[0].pai == "E"
          and ev4[0].tsumogiri is False)

    # 时间稳定：短暂少牌的动画帧不能提交
    tr5 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25)
    for t in (0.0, 0.1, 0.2, 0.3):
        tr5.update(make_observation(base), t=t)
    for t in (1.0, 1.1, 1.2, 1.3):
        ev = tr5.update(make_observation(base, "6s"), t=t)
    short_draw = [x for x in (ev or []) if x.kind == "tsumo"]
    # 短暂动画：摸牌位消失、手牌只有 12 张
    for t in (1.4, 1.5):
        tr5.update(make_observation(base[:-1]), t=t)
    # 动画结束后的真实 13 张：摸到的 6s 留下，打出一张 9s
    final_hand = base.copy()
    final_hand.remove("9s")
    final_hand.append("6s")
    ev = None
    for t in (1.6, 1.7, 1.8, 1.85):
        out = tr5.update(make_observation(final_hand), t=t)
        if out:
            ev = out
    check("短暂 12 张动画帧不被提交为状态",
          lambda: tr5.irregular == [] and tr5.meld_candidates == [])

    check("摸牌位出现按时间稳定后确认 tsumo",
          lambda: len(short_draw) == 1 and short_draw[0].pai == "6s")
    check("动画后的稳定手牌正确给出 手切 9s",
          lambda: ev is not None and ev[0].pai == "9s"
          and ev[0].tsumogiri is False)

    # 真实录像里的出牌动画：手牌先出现 12 张、随后又恢复为 13 张。
    # 大额掉牌要多确认一会儿，不能马上当成副露阻塞。
    tr6 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25,
                         meld_confirm_sec=0.5)
    for t in (0.0, 0.1, 0.3, 0.4):
        tr6.update(make_observation(base), t=t)
    got = []
    for t in (1.0, 1.1, 1.3, 1.4):
        got += tr6.update(make_observation(base, "5m"), t=t)
    no_e = list(base)
    no_e.remove("E")
    for t in (1.5, 1.8):
        out = tr6.update(make_observation(no_e), t=t)
        got += out
    final = no_e + ["5m"]
    for t in (1.9, 2.0, 2.2, 2.3):
        got += tr6.update(make_observation(final), t=t)
    dapai = [e for e in got if e.kind == "dahai"]
    check("出牌动画的瞬时掉牌不被当成副露",
          lambda: tr6.meld_candidates == [])
    check("动画结束后按手切补出真实弃牌",
          lambda: len(dapai) == 1 and dapai[0].pai == "E"
          and dapai[0].tsumogiri is False)

    # 另一种真实动画：摸牌位还在，暗手先少一张，随后摸牌并进暗手。
    tr7 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25,
                         meld_confirm_sec=0.75)
    for t in (0.0, 0.1, 0.3, 0.4):
        tr7.update(make_observation(base), t=t)
    got7 = []
    for t in (1.0, 1.1, 1.3, 1.4):
        got7 += tr7.update(make_observation(base, "5m"), t=t)
    for t in (1.5, 1.7, 2.0):
        got7 += tr7.update(make_observation(no_e, "5m"), t=t)
    final_no_draw = no_e + ["5m"]
    for t in (2.1, 2.3, 2.5, 2.6):
        got7 += tr7.update(make_observation(final_no_draw), t=t)
    dapai7 = [e for e in got7 if e.kind == "dahai"]
    check("摸牌位仍在时的瞬时掉牌不被提交",
          lambda: tr7.meld_candidates == [])
    check("摸牌并进暗手后正确补出手切对应弃牌",
          lambda: len(dapai7) == 1 and dapai7[0].pai == "E"
          and dapai7[0].tsumogiri is False)

    # 开局基线本身带独立摸牌：后续摸牌并入暗手、打出一张时仍能补出打牌。
    tr8 = OwnHandTracker(min_stable_frames=1, min_stable_sec=0.0)
    tr8.prime(make_observation(base, "P"), t=0.0, frame=0)
    final8 = list(base)
    final8.remove("9s")
    final8.append("P")
    ev8 = tr8.update(make_observation(final8), t=0.5, frame=1)
    check("带独立摸牌的开局基线仍能补出第一打",
          lambda: len(ev8) == 1 and ev8[0].kind == "dahai"
          and ev8[0].pai == "9s" and ev8[0].tsumogiri is False)

    # 4fps 下快速摸切：中间每个状态都不到 0.25s，不满足稳定条件。
    tr9 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.25)
    for t in (0.0, 0.1, 0.3, 0.4):
        tr9.update(make_observation(base), t=t)
    tr9.update(make_observation(base, "5m"), t=1.0)     # 摸牌只短暂出现
    no_9s = list(base)
    no_9s.remove("9s")
    tr9.update(make_observation(no_9s, "5m"), t=1.1)
    tr9.update(make_observation(no_9s), t=1.2)
    fast_events = []
    for t in (1.3, 1.4, 1.5, 1.6):
        fast_events += tr9.update(make_observation(no_9s + ["5m"]), t=t)
    check("快速摸切由过渡帧补出 tsumo 与手切",
          lambda: [(e.kind, e.pai) for e in fast_events]
          == [("tsumo", "5m"), ("dahai", "9s")]
          and fast_events[1].tsumogiri is False
          and fast_events[1].t == 1.3)

    # 真实段位录像的故障模式：切牌动画中漏掉两张牌，牌名都还确定，
    # 但布局不完整；这种观测必须整帧忽略，不能被记成自家副露。
    tr10 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr10.update(make_observation(base), t=0.0)
    for t in (0.1, 0.2):
        tr10.update(make_observation(base, "6s"), t=t)
    bad = make_observation(base[:-2])
    bad.layout_incomplete = True
    for t in (0.5, 0.6):
        tr10.update(bad, t=t)
    check("布局不完整的漏牌观测不记副露",
          lambda: tr10.meld_candidates == [] and tr10.irregular == [])
    final_hand = list(base)
    final_hand.remove("9s")
    final_hand.append("6s")
    got10 = []
    for t in (1.0, 1.1):
        got10 += tr10.update(make_observation(final_hand), t=t)
    check("漏牌帧之后恢复并正常打出 9s",
          lambda: len(got10) == 1 and got10[0].kind == "dahai"
          and got10[0].pai == "9s" and got10[0].tsumogiri is False)

    # 四副露/杠后常见：摸牌位没被单独分出来，暗手稳定多出一张。
    # 要补出 tsumo，并在下一手按摸切/手切正常出 dahai。
    tr11 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr11.update(make_observation(base), t=0.0)
    drawn_in_hand = base + ["9s"]
    got11 = []
    for t in (1.0, 1.1):
        got11 += tr11.update(make_observation(drawn_in_hand), t=t)
    check("暗手无摸牌位但稳定多一张 → 补出 tsumo",
          lambda: len(got11) == 1 and got11[0].kind == "tsumo"
          and got11[0].pai == "9s")
    got11b = []
    for t in (2.0, 2.1):
        got11b += tr11.update(make_observation(base), t=t)
    check("补出摸牌后打回同一张 → 摸切",
          lambda: len(got11b) == 1 and got11b[0].kind == "dahai"
          and got11b[0].pai == "9s" and got11b[0].tsumogiri is True
          and tr11.desyncs == [])

    tr12 = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr12.update(make_observation(base), t=0.0)
    got12 = []
    for t in (1.0, 1.1):
        got12 += tr12.update(make_observation(base + ["9s"]), t=t)
    hand12 = list(base)
    hand12.remove("1m")
    hand12.append("9s")
    got12b = []
    for t in (2.0, 2.1):
        got12b += tr12.update(make_observation(hand12), t=t)
    check("补出摸牌后打原有手牌 → 手切",
          lambda: len(got12b) == 1 and got12b[0].kind == "dahai"
          and got12b[0].pai == "1m" and got12b[0].tsumogiri is False
          and tr12.desyncs == [])

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
