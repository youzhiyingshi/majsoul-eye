"""内部牌局事件模型。

这一层只描述“从画面重建出的事实”，不绑定任何 AI 引擎。
座位固定为牌桌上的四个位置，不随局数、自风或亲家变化：

    0 = 自家（屏幕下方）
    1 = 下家（屏幕右侧，自己的下一家）
    2 = 对家（屏幕上方）
    3 = 上家（屏幕左侧）

这与 Mortal 在自视角对局中使用的 actor id 一致。场风、自风、亲家由
RoundHeader 表达；事件本身只引用固定座位。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

UNKNOWN = "?"

ACTOR_TO_SEAT = ("self", "right", "top", "left")
SEAT_TO_ACTOR = {name: i for i, name in enumerate(ACTOR_TO_SEAT)}

TILE_RE = re.compile(r"^(?:[1-9][mps]|[ESWNPFC]|5[mps]r|\?)$")

KIND_ALIASES = {
    "draw": "tsumo",
    "discard": "dahai",
}

EVENT_KINDS = {
    "start_kyoku",
    "tsumo",
    "dahai",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "reach",
    "reach_accepted",
    "dora",
    "hora",
    "ryukyoku",
    "end_kyoku",
    "end_game",
}


class ProtocolError(ValueError):
    """事件数据不符合内部协议或 mjai 约束。"""


def normalize_tile(value: Any) -> str:
    """把牌名统一成 mjai 写法；空值统一为未知牌 ``?``。"""
    if value is None:
        return UNKNOWN
    s = str(value).strip()
    if s in ("", "?"):
        return UNKNOWN
    if s[0] == "0" and s[1:] in ("m", "p", "s"):
        s = "5" + s[1:] + "r"
    if not TILE_RE.fullmatch(s):
        raise ProtocolError(f"非法牌名：{value!r}")
    return s


def actor_id(value: Any) -> int:
    """接受 0..3 或 self/right/top/left，返回固定 actor id。"""
    if isinstance(value, bool):
        raise ProtocolError(f"非法 actor：{value!r}")
    if isinstance(value, int):
        if 0 <= value <= 3:
            return value
        raise ProtocolError(f"actor 越界：{value}")
    s = str(value).strip().lower()
    if s in SEAT_TO_ACTOR:
        return SEAT_TO_ACTOR[s]
    if s.isdigit():
        return actor_id(int(s))
    raise ProtocolError(f"未知座位：{value!r}")


@dataclass(frozen=True)
class RoundHeader:
    """一局开始时 Mortal 所需的场面信息。"""

    bakaze: str = "E"
    kyoku: int = 1
    honba: int = 0
    kyotaku: int = 0
    oya: int = 0
    scores: tuple[int, int, int, int] = (25000, 25000, 25000, 25000)
    dora_marker: str = UNKNOWN
    tehais: tuple[tuple[str, ...], ...] = (
        tuple([UNKNOWN] * 13),
        tuple([UNKNOWN] * 13),
        tuple([UNKNOWN] * 13),
        tuple([UNKNOWN] * 13),
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "bakaze", normalize_tile(self.bakaze))
        object.__setattr__(self, "dora_marker", normalize_tile(self.dora_marker))
        if self.bakaze not in ("E", "S", "W", "N"):
            raise ProtocolError(f"场风必须是 E/S/W/N：{self.bakaze!r}")
        if not 1 <= int(self.kyoku) <= 4:
            raise ProtocolError(f"kyoku 必须在 1..4：{self.kyoku}")
        if int(self.honba) < 0 or int(self.kyotaku) < 0:
            raise ProtocolError("本场、供托必须是非负整数")
        if len(self.scores) != 4:
            raise ProtocolError("scores 必须正好 4 项")
        hands = tuple(tuple(normalize_tile(t) for t in hand) for hand in self.tehais)
        if len(hands) != 4:
            raise ProtocolError("tehais 必须正好 4 家")
        for seat, hand in enumerate(hands):
            if len(hand) != 13:
                raise ProtocolError(f"actor {seat} 的起手必须是 13 张，实际 {len(hand)} 张")
        object.__setattr__(self, "tehais", hands)
        object.__setattr__(self, "oya", actor_id(self.oya))
        object.__setattr__(
            self, "scores", tuple(int(x) for x in self.scores))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoundHeader":
        hands = data.get("tehais")
        if hands is None:
            hands = [[UNKNOWN] * 13 for _ in range(4)]
        return cls(
            bakaze=data.get("bakaze", "E"),
            kyoku=data.get("kyoku", 1),
            honba=data.get("honba", 0),
            kyotaku=data.get("kyotaku", 0),
            oya=data.get("oya", 0),
            scores=data.get("scores", (25000, 25000, 25000, 25000)),
            dora_marker=data.get("dora_marker", UNKNOWN),
            tehais=tuple(tuple(h) for h in hands),
        )


@dataclass
class Event:
    """一条牌局动作事实。

    kind 使用 mjai 的动作名。``turn`` 只用于表示原始视觉事件归属第几打，
    不参与 mjai 输出；``source`` 与 ``evidence`` 用于追溯和核对。
    """

    kind: str
    actor: int | None = None
    t: float = 0.0
    frame: int = -1
    pai: str | None = None
    tsumogiri: bool | None = None
    target: int | None = None
    consumed: tuple[str, ...] = ()
    dora_marker: str | None = None
    deltas: tuple[int, int, int, int] | None = None
    ura_markers: tuple[str, ...] | None = None
    #: 视觉上的立直横牌；不属于 mjai 字段，用来补 reach/reach_accepted。
    sideways: bool = False
    conf: float = 1.0
    evidence: str = ""
    source: str = "vision"

    def __post_init__(self) -> None:
        self.kind = KIND_ALIASES.get(self.kind, self.kind)
        if self.kind not in EVENT_KINDS:
            raise ProtocolError(f"未知事件类型：{self.kind!r}")
        if self.actor is not None:
            self.actor = actor_id(self.actor)
        if self.target is not None:
            self.target = actor_id(self.target)
        if self.pai is not None:
            self.pai = normalize_tile(self.pai)
        self.consumed = tuple(normalize_tile(t) for t in self.consumed)
        if self.dora_marker is not None:
            self.dora_marker = normalize_tile(self.dora_marker)
        if self.ura_markers is not None:
            self.ura_markers = tuple(normalize_tile(t) for t in self.ura_markers)
        self.sideways = bool(self.sideways)
        if self.deltas is not None:
            if len(self.deltas) != 4:
                raise ProtocolError("deltas 必须正好 4 项")
            self.deltas = tuple(int(x) for x in self.deltas)
        self.t = float(self.t)
        self.frame = int(self.frame)
        self.conf = float(self.conf)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Event":
        return cls(
            kind=data["kind"],
            actor=data.get("actor"),
            t=data.get("t", 0.0),
            frame=data.get("frame", -1),
            pai=data.get("pai"),
            tsumogiri=data.get("tsumogiri"),
            target=data.get("target"),
            consumed=tuple(data.get("consumed", ())),
            dora_marker=data.get("dora_marker"),
            deltas=tuple(data["deltas"]) if data.get("deltas") is not None else None,
            ura_markers=(tuple(data["ura_markers"])
                         if data.get("ura_markers") is not None else None),
            sideways=bool(data.get("sideways", False)),
            conf=data.get("conf", 1.0),
            evidence=data.get("evidence", ""),
            source=data.get("source", "vision"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "t": round(self.t, 3),
            "conf": round(self.conf, 3),
            "source": self.source,
        }
        for key in ("actor", "frame", "pai", "tsumogiri", "target",
                    "dora_marker", "deltas", "ura_markers", "evidence"):
            value = getattr(self, key)
            if value is None or value == "" or value == -1:
                continue
            out[key] = list(value) if isinstance(value, tuple) else value
        if self.consumed:
            out["consumed"] = list(self.consumed)
        if self.sideways:
            out["sideways"] = True
        return out


def load_session(path: Any) -> tuple[RoundHeader, list[Event]]:
    """读取内部会话 JSON：{"round": {...}, "events": [...]}。"""
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    header = RoundHeader.from_dict(data.get("round", {}))
    events = [Event.from_dict(e) for e in data.get("events", [])]
    return header, events


def iter_events(items: Iterable[Event | Mapping[str, Any]]) -> Iterable[Event]:
    for item in items:
        yield item if isinstance(item, Event) else Event.from_dict(item)
