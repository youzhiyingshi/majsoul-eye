"""内部事件 → Mortal 可消费的 mjai JSON 序列。

只做协议转换和基础合法性检查，不猜测画面没有提供的信息。
例如副露缺少牌名或明杠/暗杠类型时直接报错，避免把编造的牌局喂给 AI。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .events import (
    EVENT_KINDS,
    UNKNOWN,
    Event,
    ProtocolError,
    RoundHeader,
    actor_id,
    iter_events,
    normalize_tile,
)

_ACTIONS_WITH_ACTOR = {
    "tsumo", "dahai", "chi", "pon", "daiminkan", "ankan", "kakan",
    "reach", "reach_accepted", "hora",
}


def _tile(value: Any, *, allow_unknown: bool = True) -> str:
    t = normalize_tile(value)
    if not allow_unknown and t == UNKNOWN:
        raise ProtocolError("这里需要已知牌名，收到了 ?")
    return t


def _actor(ev: Event, field: str = "actor") -> int:
    value = getattr(ev, field)
    if value is None:
        raise ProtocolError(f"{ev.kind} 缺少 {field}")
    return actor_id(value)


def round_to_mjai(header: RoundHeader, *, include_start_game: bool = True,
                  require_own_hand: bool = True) -> list[dict[str, Any]]:
    """返回一局开头的 start_game / start_kyoku 事件。"""
    if header.dora_marker == UNKNOWN:
        raise ProtocolError("start_kyoku 需要已知的 dora_marker")
    if require_own_hand:
        own = header.tehais[0]
        if any(t == UNKNOWN for t in own):
            raise ProtocolError("自家起手存在未知牌，Mortal 需要完整的自己的 13 张手牌")
    known = [t for hand in header.tehais for t in hand if t != UNKNOWN]
    counts: dict[str, int] = {}
    for tile in known:
        base = _base_tile(tile)
        counts[base] = counts.get(base, 0) + 1
        if counts[base] > 4:
            raise ProtocolError(f"已知牌超过 4 张：{base}")

    out: list[dict[str, Any]] = []
    if include_start_game:
        out.append({"type": "start_game"})
    out.append({
        "type": "start_kyoku",
        "bakaze": header.bakaze,
        "dora_marker": header.dora_marker,
        "kyoku": int(header.kyoku),
        "honba": int(header.honba),
        "kyotaku": int(header.kyotaku),
        "oya": int(header.oya),
        "scores": [int(x) for x in header.scores],
        "tehais": [list(hand) for hand in header.tehais],
    })
    return out


def _base_tile(tile: str) -> str:
    if len(tile) == 3 and tile.endswith("r"):
        return tile[:2]
    return tile


class MjaiExporter:
    """把一局内部事件转换成 mjai 序列。

    自动补全副露的 target 和荣和的 target，但只在时间线上只有唯一来源时
    这么做；没有最近一次弃牌可参考时要求事件自己给出 target。
    """

    def __init__(self, header: RoundHeader, *, include_start_game: bool = True,
                 require_own_hand: bool = True):
        self.header = header
        self.include_start_game = include_start_game
        self.require_own_hand = require_own_hand

    def build(self, events: Iterable[Event | Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = round_to_mjai(self.header, include_start_game=self.include_start_game,
                            require_own_hand=self.require_own_hand)
        last_discarder: int | None = None

        for raw in iter_events(events):
            ev = raw
            kind = ev.kind
            if kind == "tsumo":
                a = _actor(ev)
                if a == 0 and _tile(ev.pai) == UNKNOWN:
                    raise ProtocolError("自家摸牌必须是已知牌名")
                if ev.pai is None:
                    raise ProtocolError("tsumo 缺少 pai")
                out.append({"type": "tsumo", "actor": a,
                            "pai": _tile(ev.pai, allow_unknown=(a != 0))})
                last_discarder = None

            elif kind == "dahai":
                a = _actor(ev)
                if ev.tsumogiri is None:
                    raise ProtocolError("dahai 缺少 tsumogiri 判定")
                out.append({
                    "type": "dahai",
                    "actor": a,
                    "pai": _tile(ev.pai, allow_unknown=False),
                    "tsumogiri": bool(ev.tsumogiri),
                })
                last_discarder = a

            elif kind in ("chi", "pon", "daiminkan"):
                a = _actor(ev)
                need = 2 if kind in ("chi", "pon") else 3
                if len(ev.consumed) != need:
                    raise ProtocolError(f"{kind} 的 consumed 需要 {need} 张")
                consumed = [_tile(t, allow_unknown=False) for t in ev.consumed]
                pai = _tile(ev.pai, allow_unknown=False)
                target = ev.target if ev.target is not None else last_discarder
                if target is None:
                    raise ProtocolError(f"{kind} 缺少 target，且时间线上没有可参考的弃牌")
                if target == a:
                    raise ProtocolError(f"{kind} 的 actor 与 target 相同")
                if kind == "chi" and (target + 1) % 4 != a:
                    raise ProtocolError("吃必须来自自己的上家")
                out.append({
                    "type": kind,
                    "actor": a,
                    "target": target,
                    "pai": pai,
                    "consumed": consumed,
                })
                last_discarder = None

            elif kind == "ankan":
                a = _actor(ev)
                if len(ev.consumed) != 4:
                    raise ProtocolError("ankan 的 consumed 需要 4 张")
                out.append({"type": "ankan", "actor": a,
                            "consumed": [_tile(t, allow_unknown=False) for t in ev.consumed]})
                last_discarder = None

            elif kind == "kakan":
                a = _actor(ev)
                if len(ev.consumed) != 3:
                    raise ProtocolError("kakan 的 consumed 需要 3 张")
                if ev.pai is None:
                    raise ProtocolError("kakan 缺少 pai")
                out.append({"type": "kakan", "actor": a,
                            "pai": _tile(ev.pai, allow_unknown=False),
                            "consumed": [_tile(t, allow_unknown=False) for t in ev.consumed]})
                last_discarder = None

            elif kind in ("reach", "reach_accepted"):
                out.append({"type": kind, "actor": _actor(ev)})

            elif kind == "dora":
                out.append({"type": "dora",
                            "dora_marker": _tile(ev.dora_marker, allow_unknown=False)})

            elif kind == "hora":
                a = _actor(ev)
                if ev.target is not None:
                    target = actor_id(ev.target)
                elif last_discarder is not None and last_discarder != a:
                    target = last_discarder
                else:
                    target = a
                item: dict[str, Any] = {"type": "hora", "actor": a, "target": target}
                if ev.deltas is not None:
                    item["deltas"] = list(ev.deltas)
                if ev.ura_markers is not None:
                    item["ura_markers"] = [_tile(t, allow_unknown=False)
                                           for t in ev.ura_markers]
                out.append(item)

            elif kind == "ryukyoku":
                item = {"type": "ryukyoku"}
                if ev.deltas is not None:
                    item["deltas"] = list(ev.deltas)
                out.append(item)

            elif kind in ("end_kyoku", "end_game"):
                out.append({"type": kind})

            else:
                raise ProtocolError(f"该事件类型尚未实现转换：{kind}")
        return out


def events_to_mjai(header: RoundHeader,
                   events: Iterable[Event | Mapping[str, Any]],
                   *, include_start_game: bool = True,
                   require_own_hand: bool = True) -> list[dict[str, Any]]:
    return MjaiExporter(header, include_start_game=include_start_game,
                        require_own_hand=require_own_hand).build(events)


def _check_tile_list(value: Any, name: str, n: int | None = None) -> None:
    if not isinstance(value, (list, tuple)):
        raise ProtocolError(f"{name} 必须是牌名数组")
    if n is not None and len(value) != n:
        raise ProtocolError(f"{name} 需要 {n} 张")
    for t in value:
        _tile(t, allow_unknown=True)


def validate_mjai_event(obj: Mapping[str, Any]) -> None:
    """按 Mortal/libriichi 的 Event 字段约束检查一条 mjai 消息。"""
    kind = obj.get("type")
    if kind not in EVENT_KINDS | {"start_game", "none"}:
        raise ProtocolError(f"未知 mjai 事件：{kind!r}")

    if kind in ("start_game", "end_kyoku", "end_game", "none"):
        return
    if kind == "start_kyoku":
        for key in ("bakaze", "dora_marker", "kyoku", "honba", "kyotaku",
                    "oya", "scores", "tehais"):
            if key not in obj:
                raise ProtocolError(f"start_kyoku 缺少 {key}")
        if obj["bakaze"] not in ("E", "S", "W", "N"):
            raise ProtocolError("start_kyoku.bakaze 非法")
        _tile(obj["dora_marker"], allow_unknown=False)
        if not 1 <= int(obj["kyoku"]) <= 4:
            raise ProtocolError("start_kyoku.kyoku 越界")
        if not 0 <= int(obj["honba"]) <= 255 or not 0 <= int(obj["kyotaku"]) <= 255:
            raise ProtocolError("start_kyoku.honba/kyotaku 越界")
        actor_id(obj["oya"])
        if not isinstance(obj["scores"], (list, tuple)) or len(obj["scores"]) != 4:
            raise ProtocolError("start_kyoku.scores 需要 4 项")
        if not isinstance(obj["tehais"], (list, tuple)) or len(obj["tehais"]) != 4:
            raise ProtocolError("start_kyoku.tehais 需要 4 家")
        for hand in obj["tehais"]:
            _check_tile_list(hand, "start_kyoku.tehais[]", 13)
        return

    if kind in _ACTIONS_WITH_ACTOR:
        actor_id(obj.get("actor"))
    if kind == "tsumo":
        _tile(obj.get("pai"), allow_unknown=True)
    elif kind == "dahai":
        _tile(obj.get("pai"), allow_unknown=False)
        if not isinstance(obj.get("tsumogiri"), bool):
            raise ProtocolError("dahai.tsumogiri 必须是布尔值")
    elif kind in ("chi", "pon"):
        if not isinstance(obj.get("pai"), str) or obj["pai"] == UNKNOWN:
            raise ProtocolError(f"{kind}.pai 需要已知牌名")
        actor_id(obj.get("target"))
        _check_tile_list(obj.get("consumed"), f"{kind}.consumed", 2)
    elif kind == "daiminkan":
        if not isinstance(obj.get("pai"), str) or obj["pai"] == UNKNOWN:
            raise ProtocolError("daiminkan.pai 需要已知牌名")
        actor_id(obj.get("target"))
        _check_tile_list(obj.get("consumed"), "daiminkan.consumed", 3)
    elif kind == "ankan":
        _check_tile_list(obj.get("consumed"), "ankan.consumed", 4)
    elif kind == "kakan":
        if not isinstance(obj.get("pai"), str) or obj["pai"] == UNKNOWN:
            raise ProtocolError("kakan.pai 需要已知牌名")
        _check_tile_list(obj.get("consumed"), "kakan.consumed", 3)
    elif kind == "dora":
        _tile(obj.get("dora_marker"), allow_unknown=False)
    elif kind == "hora":
        actor_id(obj.get("target"))
        if "deltas" in obj and obj["deltas"] is not None:
            if len(obj["deltas"]) != 4:
                raise ProtocolError("hora.deltas 需要 4 项")
        if "ura_markers" in obj and obj["ura_markers"] is not None:
            _check_tile_list(obj["ura_markers"], "hora.ura_markers")
    elif kind == "ryukyoku":
        if obj.get("deltas") is not None and len(obj["deltas"]) != 4:
            raise ProtocolError("ryukyoku.deltas 需要 4 项")


def validate_mjai_sequence(events: Sequence[Mapping[str, Any]]) -> None:
    if not events:
        raise ProtocolError("mjai 序列为空")
    for i, obj in enumerate(events):
        try:
            validate_mjai_event(obj)
        except ProtocolError as exc:
            raise ProtocolError(f"第 {i + 1} 条 mjai 事件：{exc}") from exc
    types = [e.get("type") for e in events]
    if "start_kyoku" in types and types.index("start_kyoku") not in (0, 1):
        raise ProtocolError("start_kyoku 必须位于序列开头")
    if "start_game" in types and types.index("start_game") != 0:
        raise ProtocolError("start_game 必须位于序列开头")


def parse_mjai_jsonl(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"第 {lineno} 行不是合法 JSON：{exc}") from exc
        if not isinstance(obj, dict):
            raise ProtocolError(f"第 {lineno} 行不是 JSON 对象")
        events.append(obj)
    validate_mjai_sequence(events)
    return events


def read_mjai_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return parse_mjai_jsonl(Path(path).read_text(encoding="utf-8"))


def mjai_jsonl(events: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for e in events)
