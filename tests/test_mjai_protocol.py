"""t11 · 内部事件 → mjai 协议回归。"""

from __future__ import annotations

import json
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


def raises(fn, exc_type) -> bool:
    try:
        fn()
    except exc_type:
        return True
    return False


def main() -> int:
    print("=" * 72)
    print("t11 · mjai 协议导出")
    print("=" * 72)

    from majsoul_eye.protocol import (
        Event,
        MjaiExporter,
        ProtocolError,
        RoundHeader,
        events_to_mjai,
        load_session,
        parse_mjai_jsonl,
        validate_mjai_sequence,
    )

    fixture = ROOT / "tests" / "fixtures" / "golden_round.json"
    header, events = load_session(fixture)
    mjai = events_to_mjai(header, events)

    check("golden 会话可加载", lambda: len(header.tehais) == 4 and len(events) == 9)
    check("golden 汇出 11 条 mjai", lambda: len(mjai) == 11)
    check("golden mjai 序列校验通过", lambda: validate_mjai_sequence(mjai) is None)
    check("顺序是 start_game → start_kyoku → 动作",
          lambda: [e["type"] for e in mjai[:3]] ==
          ["start_game", "start_kyoku", "tsumo"])
    check("自家起手 13 张、对家 13 个 ?",
          lambda: len(mjai[1]["tehais"][0]) == 13
          and all(t == "?" for t in mjai[1]["tehais"][1]))
    check("对家摸牌保留 ?", lambda: mjai[4] ==
          {"type": "tsumo", "actor": 1, "pai": "?"})
    check("打牌带牌名与摸切标记", lambda: mjai[5] ==
          {"type": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True})
    check("末条动作是自家第二次摸牌",
          lambda: mjai[-1] == {"type": "tsumo", "actor": 0, "pai": "7p"})

    check("内部事件 draw/discard 别名可识别",
          lambda: Event.from_dict({"kind": "draw", "actor": "right",
                                   "pai": "?"}).kind == "tsumo"
          and Event.from_dict({"kind": "discard", "actor": "self",
                               "pai": "1m", "tsumogiri": False}).kind == "dahai")
    check("座位名 self/right/top/left 映射到 0..3",
          lambda: [Event.from_dict({"kind": "reach", "actor": s}).actor
                   for s in ("self", "right", "top", "left")] == [0, 1, 2, 3])

    # 副露来源根据最近一次弃牌自动补全
    h = RoundHeader(
        oya=2,
        dora_marker="E",
        tehais=(("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
                 "E", "S", "W", "N"),) + (("?",) * 13,) * 3,
    )
    call_events = [
        {"kind": "dahai", "actor": 0, "pai": "E", "tsumogiri": False},
        {"kind": "pon", "actor": 2, "pai": "E", "consumed": ["E", "E"]},
        {"kind": "dahai", "actor": 2, "pai": "1p", "tsumogiri": False},
        {"kind": "chi", "actor": 3, "pai": "1p", "consumed": ["2p", "3p"]},
        {"kind": "dahai", "actor": 3, "pai": "9s", "tsumogiri": True},
    ]
    call_mjai = events_to_mjai(h, call_events)
    check("碰和吃的 target 自动补成最近弃牌者",
          lambda: call_mjai[3]["type"] == "pon" and call_mjai[3]["target"] == 0
          and call_mjai[5]["type"] == "chi" and call_mjai[5]["target"] == 2)
    check("补全 target 后可完整校验", lambda: validate_mjai_sequence(call_mjai) is None)

    bad_chi = [{"kind": "dahai", "actor": 0, "pai": "1p", "tsumogiri": True},
               {"kind": "chi", "actor": 2, "pai": "1p", "consumed": ["2p", "3p"]}]
    check("吃必须来自上家",
          lambda: raises(lambda: events_to_mjai(h, bad_chi), ProtocolError) is True)

    no_tsumogiri = [{"kind": "dahai", "actor": 0, "pai": "1m"}]
    check("dahai 缺 tsumogiri 时拒绝",
          lambda: raises(lambda: events_to_mjai(h, no_tsumogiri), ProtocolError) is True)

    unknown_own_draw = [{"kind": "tsumo", "actor": 0, "pai": "?"}]
    check("自家摸牌为 ? 时拒绝",
          lambda: raises(lambda: events_to_mjai(h, unknown_own_draw), ProtocolError) is True)

    bad_own = RoundHeader(tehais=(("?",) * 13,) + (("?",) * 13,) * 3,
                          dora_marker="E")
    check("自家起手为空时拒绝",
          lambda: raises(lambda: events_to_mjai(bad_own, []), ProtocolError) is True)

    unknown_call = [{"kind": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True},
                    {"kind": "pon", "actor": 2, "pai": "?", "consumed": ["?", "?"]}]
    check("副露牌名未知时拒绝",
          lambda: raises(lambda: events_to_mjai(h, unknown_call), ProtocolError) is True)

    # 全部事件类型都能生成合法 mjai
    all_events = [
        {"kind": "tsumo", "actor": 0, "pai": "6s"},
        {"kind": "dahai", "actor": 0, "pai": "6s", "tsumogiri": True},
        {"kind": "pon", "actor": 1, "target": 0, "pai": "6s",
         "consumed": ["6s", "6s"]},
        {"kind": "dahai", "actor": 1, "pai": "9m", "tsumogiri": False},
        {"kind": "daiminkan", "actor": 2, "target": 1, "pai": "9m",
         "consumed": ["9m", "9m", "9m"]},
        {"kind": "ankan", "actor": 3, "consumed": ["E", "E", "E", "E"]},
        {"kind": "kakan", "actor": 0, "pai": "S", "consumed": ["S", "S", "S"]},
        {"kind": "dora", "dora_marker": "7p"},
        {"kind": "reach", "actor": 0},
        {"kind": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"kind": "reach_accepted", "actor": 0},
        {"kind": "hora", "actor": 2, "target": 0},
        {"kind": "ryukyoku"},
        {"kind": "end_kyoku"},
        {"kind": "end_game"},
    ]
    all_mjai = events_to_mjai(h, all_events)
    check("15 类动作/局末事件全部可转换",
          lambda: validate_mjai_sequence(all_mjai) is None
          and [e["type"] for e in all_mjai[2:]] ==
          [e["kind"] for e in all_events])
    check("荣和 target 能从最近弃牌者推断",
          lambda: all_mjai[2 + 11]["target"] == 0)

    check("非法 JSON 被识别",
          lambda: raises(lambda: parse_mjai_jsonl("{bad"), ProtocolError) is True)
    check("序列为空被拒绝",
          lambda: raises(lambda: validate_mjai_sequence([]), ProtocolError) is True)
    check("dahai 的 tsumogiri 必须是 bool",
          lambda: raises(lambda: validate_mjai_sequence([
              {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": 1}]),
              ProtocolError) is True)
    check("未知 mjai 类型被拒绝",
          lambda: raises(lambda: validate_mjai_sequence([
              {"type": "draw", "actor": 0, "pai": "1m"}]),
              ProtocolError) is True)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
