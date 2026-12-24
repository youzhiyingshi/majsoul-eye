"""t16 · 自家/牌河/别家结构事件融合回归。"""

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


class Raw:
    """模拟 opp_events.TableEvent 的最小结构。"""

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
    print("t16 · 事件融合")
    print("=" * 72)

    from majsoul_eye.protocol import (
        Event,
        MjaiExporter,
        RoundHeader,
        validate_mjai_sequence,
    )
    from majsoul_eye.state.event_fusion import fuse_events

    own = [
        Event("tsumo", actor=0, t=1.0, pai="6s", conf=0.98, evidence="own draw"),
        Event("dahai", actor=0, t=2.0, pai="F", tsumogiri=False,
              conf=0.96, evidence="own discard"),
    ]
    river = [
        Event("dahai", actor=0, t=2.1, pai="F", conf=0.95,
              evidence="self river slot 0"),
        Event("dahai", actor=1, t=2.6, pai="9m", conf=0.94,
              evidence="right river slot 0"),
        Event("dahai", actor=2, t=3.2, pai="N", conf=0.93,
              evidence="top river slot 0"),
        Event("dahai", actor=3, t=4.0, pai="1p", conf=0.92,
              evidence="left river slot 0"),
    ]
    raw_opp = [
        Raw("draw", "right", 2.2),
        Raw("discard", "right", 2.77, tsumogiri=True),
        Raw("draw", "top", 3.0),
        Raw("discard", "top", 3.3, tsumogiri=False),
        Raw("draw", "left", 3.6),
        Raw("discard", "left", 3.9, tsumogiri=True),
    ]

    # ---------- 完整融合 ----------
    res = fuse_events(own, river, raw_opp, tolerance=1.0)
    ev = res.events
    check("融合结果按时间排序", lambda: [x.t for x in ev] == sorted(x.t for x in ev))
    check("事件总数为 8", lambda: len(ev) == 8)
    check("自家 tsumo 原样保留",
          lambda: any(x.kind == "tsumo" and x.actor == 0 and x.pai == "6s"
                      for x in ev))
    self_discards = [x for x in ev if x.kind == "dahai" and x.actor == 0]
    check("自家打牌只保留一条（手牌/牌河去重）",
          lambda: len(self_discards) == 1 and self_discards[0].pai == "F"
          and self_discards[0].tsumogiri is False)
    check("自家打牌保留手牌跟踪时间",
          lambda: abs(self_discards[0].t - 2.0) < 1e-6)

    opp_d = {x.actor: x for x in ev if x.kind == "dahai" and x.actor in (1, 2, 3)}
    check("别家弃牌补上牌河牌名",
          lambda: opp_d[1].pai == "9m" and opp_d[2].pai == "N"
          and opp_d[3].pai == "1p")
    check("别家弃牌保留结构事件的摸切/手切",
          lambda: opp_d[1].tsumogiri is True and opp_d[2].tsumogiri is False
          and opp_d[3].tsumogiri is True)
    check("别家摸牌的牌名统一为 ?",
          lambda: all(x.pai == "?" for x in ev
                      if x.kind == "tsumo" and x.actor != 0)
          and sum(x.kind == "tsumo" and x.actor != 0 for x in ev) == 3)
    check("别家事件不重复",
          lambda: sum(x.kind == "dahai" and x.actor == 1 for x in ev) == 1)
    check("四路都配上的融合没有阻塞问题",
          lambda: res.blocking_issues == [])

    # ---------- 自家手牌与牌河牌名冲突 ----------
    res2 = fuse_events(
        [Event("dahai", actor=0, t=5.0, pai="1m", tsumogiri=False)],
        [Event("dahai", actor=0, t=5.1, pai="2m", conf=0.9)],
    )
    check("自家牌名冲突时仍只出一条事件并降置信度",
          lambda: len(res2.events) == 1 and res2.events[0].pai == "1m"
          and res2.events[0].conf <= 0.5)
    check("自家牌名冲突记为阻塞问题",
          lambda: any(x.kind == "self_tile_mismatch" and x.blocking
                      for x in res2.issues))

    # ---------- 缺牌名 / 缺摸切判定 ----------
    res3 = fuse_events([], [], [
        Raw("discard", "right", 1.0, tsumogiri=True),
        Raw("draw", "?", 1.5),
        Raw("meld", "top", 1.8, conf=0.95),
    ])
    check("别家结构弃牌缺少牌河时 pai 为 ?",
          lambda: any(x.kind == "dahai" and x.actor == 1 and x.pai == "?"
                      for x in res3.events))
    check("缺牌名记为阻塞问题",
          lambda: any(x.kind == "opponent_discard_without_tile" and x.blocking
                      for x in res3.issues))
    check("座位未知的摸牌不进入事件流",
          lambda: not any(x.kind == "tsumo" for x in res3.events)
          and any(x.kind == "event_without_actor" for x in res3.issues))
    check("别家副露记为阻塞问题且不伪造事件",
          lambda: not any(x.kind in ("chi", "pon", "daiminkan", "ankan", "kakan")
                          for x in res3.events)
          and any(x.kind == "unresolved_meld" and x.blocking for x in res3.issues))

    res4 = fuse_events([], [
        Event("dahai", actor=2, t=2.0, pai="5s", conf=0.9),
        Event("dahai", actor=0, t=2.5, pai="7p", conf=0.9),
    ])
    check("只有牌河的自/别家弃牌记为摸切未知",
          lambda: all(x.tsumogiri is None for x in res4.events
                      if x.kind == "dahai")
          and any(x.kind == "opponent_discard_missing_category" for x in res4.issues)
          and any(x.kind == "self_discard_missing_tsumogiri" for x in res4.issues))

    # ---------- 配对是一对一、单调的 ----------
    own5 = [
        Event("dahai", actor=0, t=1.00, pai="1m", tsumogiri=False),
        Event("dahai", actor=0, t=2.60, pai="2m", tsumogiri=True),
    ]
    river5 = [
        Event("dahai", actor=0, t=1.08, pai="1m", conf=0.9),
        Event("dahai", actor=0, t=2.55, pai="2m", conf=0.9),
    ]
    res5 = fuse_events(own5, river5, tolerance=0.8)
    check("连续两张自家弃牌各自一对一配对",
          lambda: len(res5.events) == 2 and not res5.issues)

    # 立直宣言牌：手牌在 1.0s 先看到，牌河到 2.2s 才出现，独立容差应能配对。
    own7 = [Event("dahai", actor=0, t=1.0, pai="5pr", tsumogiri=False,
                  conf=0.9)]
    river7 = [Event("dahai", actor=0, t=2.2, pai="5pr", conf=0.9,
                    sideways=True)]
    res7 = fuse_events(own7, river7, tolerance=1.0, self_tolerance=2.0)
    check("自家立直牌晚 1.2 秒进牌河仍按宽窗口配对",
          lambda: len(res7.events) == 1
          and res7.events[0].pai == "5pr"
          and res7.events[0].tsumogiri is False
          and res7.events[0].sideways
          and not [x for x in res7.issues if x.blocking])

    # 手牌区被动画遮挡近 2 秒：牌河先看到弃牌，手牌事件晚到。配对后
    # 事件时间应取较早的牌河时刻，避免排到后续别家动作之后。
    res7b = fuse_events(
        [Event("dahai", actor=0, t=3.5, pai="E", tsumogiri=False,
               conf=0.9, evidence="late own discard")],
        [Event("dahai", actor=0, t=1.5, pai="E", conf=0.9,
               evidence="self river slot")],
        tolerance=1.0, self_tolerance=3.0)
    check("晚到 2 秒的自家手牌事件仍配对，并采用较早的牌河时间",
          lambda: len(res7b.events) == 1
          and abs(res7b.events[0].t - 1.5) < 1e-6
          and res7b.events[0].tsumogiri is False
          and not [x for x in res7b.issues if x.blocking])

    # ---------- 融合结果可直接变成合法 mjai ----------
    # 去掉上面那个未配对的自家打牌，构造一局 4 家摸切的完整小段。
    own6 = [
        Event("tsumo", actor=0, t=1.0, pai="5s", conf=0.98),
        Event("dahai", actor=0, t=2.0, pai="5s", tsumogiri=True, conf=0.96),
    ]
    river6 = [
        Event("dahai", actor=0, t=2.1, pai="5s", conf=0.95),
        Event("dahai", actor=1, t=2.5, pai="9m", conf=0.95),
        Event("dahai", actor=2, t=3.1, pai="N", conf=0.95),
        Event("dahai", actor=3, t=3.7, pai="1p", conf=0.95),
    ]
    raw6 = [
        Raw("draw", "right", 2.15),
        Raw("discard", "right", 2.4, tsumogiri=True),
        Raw("draw", "top", 2.7),
        Raw("discard", "top", 3.0, tsumogiri=False),
        Raw("draw", "left", 3.3),
        Raw("discard", "left", 3.6, tsumogiri=True),
    ]
    res6 = fuse_events(own6, river6, raw6, tolerance=1.0)
    header = RoundHeader(
        dora_marker="9m",
        tehais=(
            ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
             "E", "E", "F", "F"),
            ("?",) * 13, ("?",) * 13, ("?",) * 13,
        ),
    )
    mjai = MjaiExporter(header).build(res6.events)
    check("融合后的自家/别家弃牌可导出合法 mjai",
          lambda: validate_mjai_sequence(mjai) is None
          and res6.blocking_issues == [])
    check("导出中自家 dahai 带真实摸切标记",
          lambda: any(x["type"] == "dahai" and x["actor"] == 0
                      and x["tsumogiri"] is True for x in mjai))

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
