"""把几路视觉证据融合成统一内部事件流。

输入：
  · own_events     OwnHandTracker 输出的 tsumo/dahai（自家，含摸切/手切）
  · river_events   RiverTracker 输出的四家 dahai（含牌名）
  · opp_events     opp_events.run_events 输出的别家 draw/discard/meld

融合规则：
  · 自家打牌以手牌跟踪结果为主，和牌河同名弃牌按时间一对一配对，去掉重复；
  · 别家打牌用结构事件得到 actor/tsumogiri，用牌河事件补真实牌名；
  · 别家摸牌是屏幕上不公开的信息，统一写 ``?``；
  · 找不到配对的信息保留为阻塞问题或低置信度事件，不编造。

这是离线/半离线融合：调用方给出已经收集好的事件列表。实时版只需要把
同样的逻辑切成有界缓冲窗口。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

from ..protocol.events import SEAT_TO_ACTOR, Event, actor_id


@dataclass
class FusionIssue:
    kind: str
    message: str
    t: float = 0.0
    actor: int | None = None
    blocking: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["t"] = round(float(self.t), 3)
        return d


@dataclass
class FusionResult:
    events: list[Event]
    issues: list[FusionIssue]

    @property
    def blocking_issues(self) -> list[FusionIssue]:
        return [x for x in self.issues if x.blocking]

    def to_dict(self) -> dict:
        return {
            "events": [e.to_dict() for e in self.events],
            "issues": [x.to_dict() for x in self.issues],
        }


@dataclass
class _DiscardFact:
    actor: int
    t: float
    frame: int
    pai: str
    tsumogiri: bool | None
    conf: float
    evidence: str
    source: str
    has_river: bool = False
    sideways: bool = False


_SORT_PRIORITY = {
    # 同一帧里「上家打牌」和「自家摸牌」会共用一个时间戳：现实中总是先
    # 有弃牌再有下一家摸牌，因此同一时刻的 dahai 必须排在 tsumo 之前。
    "dahai": 0,
    "tsumo": 1,
    "chi": 2, "pon": 2, "daiminkan": 2, "ankan": 2, "kakan": 2,
    "reach": 3, "reach_accepted": 4, "dora": 5,
    "hora": 6, "ryukyoku": 6, "end_kyoku": 7, "end_game": 8,
}


def _event_time(ev: Any) -> float:
    return float(getattr(ev, "t", 0.0) or 0.0)


def _align(left: Sequence[Any], right: Sequence[Any], *,
           tolerance: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """单调一对一配对，先最大化配对数，再最小化时间差总和。"""
    n, m = len(left), len(right)
    # dp[i][j] = (最多配对数, 最小总时间差)；choice 用于回溯。
    dp = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    choice = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best = dp[i + 1][j]
            act = "L"
            cand_r = dp[i][j + 1]
            if (cand_r[0], -cand_r[1]) > (best[0], -best[1]):
                best, act = cand_r, "R"
            dist = abs(_event_time(left[i]) - _event_time(right[j]))
            if dist <= tolerance:
                tail = dp[i + 1][j + 1]
                cand = (tail[0] + 1, tail[1] + dist)
                if (cand[0], -cand[1]) > (best[0], -best[1]):
                    best, act = cand, "M"
            dp[i][j] = best
            choice[i][j] = act

    pairs: list[tuple[int, int]] = []
    left_unmatched: list[int] = []
    right_unmatched: list[int] = []
    i = j = 0
    while i < n and j < m:
        act = choice[i][j]
        if act == "M":
            pairs.append((i, j))
            i += 1
            j += 1
        elif act == "L":
            left_unmatched.append(i)
            i += 1
        else:
            right_unmatched.append(j)
            j += 1
    left_unmatched.extend(range(i, n))
    right_unmatched.extend(range(j, m))
    return pairs, left_unmatched, right_unmatched


def _actor_or_none(value: Any) -> int | None:
    if value is None or value == "?":
        return None
    try:
        return actor_id(value)
    except Exception:
        return None


def _event_to_fact(ev: Event, *, has_river: bool) -> _DiscardFact | None:
    if ev.kind != "dahai" or ev.actor is None:
        return None
    return _DiscardFact(
        actor=ev.actor, t=float(ev.t), frame=int(ev.frame),
        pai=ev.pai or "?", tsumogiri=ev.tsumogiri, conf=float(ev.conf),
        evidence=ev.evidence, source=ev.source, has_river=has_river,
        sideways=bool(ev.sideways),
    )


def _raw_to_event(raw: Any) -> Event | None:
    if isinstance(raw, Event):
        return raw
    kind = getattr(raw, "kind", None)
    actor = _actor_or_none(getattr(raw, "seat", None))
    if kind == "draw":
        if actor is None:
            return None
        return Event(
            kind="tsumo", actor=actor, t=_event_time(raw),
            frame=int(getattr(raw, "frame", -1) or -1), pai="?",
            conf=float(getattr(raw, "conf", 0.8) or 0.0),
            evidence=str(getattr(raw, "evidence", "") or ""),
            source="opp_events",
        )
    if kind == "discard":
        if actor is None:
            return None
        return Event(
            kind="dahai", actor=actor, t=_event_time(raw),
            frame=int(getattr(raw, "frame", -1) or -1), pai="?",
            tsumogiri=getattr(raw, "tsumogiri", None),
            conf=float(getattr(raw, "conf", 0.8) or 0.0),
            evidence=str(getattr(raw, "evidence", "") or ""),
            source="opp_events",
        )
    return None


def fuse_events(own_events: Iterable[Event],
                river_events: Iterable[Event],
                opp_events: Iterable[Any] = (), *,
                tolerance: float = 1.0,
                self_tolerance: float | None = None,
                direct_events: Iterable[Event] = ()) -> FusionResult:
    """融合三路事件。详细信息见模块说明。

    ``direct_events`` 是已经由视觉解析器确认的完整协议事件（对家吃碰杠、
    杠后宝牌、补录的开局前弃牌等）：原样进入事件流，不参与配对/去重。
    """
    if tolerance <= 0:
        raise ValueError("tolerance 必须大于 0")
    self_tol = tolerance if self_tolerance is None else float(self_tolerance)
    if self_tol <= 0:
        raise ValueError("self_tolerance 必须大于 0")

    events: list[Event] = []
    issues: list[FusionIssue] = []
    own_facts: list[_DiscardFact] = []
    other_facts: dict[int, list[_DiscardFact]] = {}
    river_facts: dict[int, list[_DiscardFact]] = {}
    # 0) 已确认的完整事件直接进入事件流，不参与任何事实配对。
    events.extend(direct_events)

    # 1) 自家跟踪器已经给出的 tsumo/dahai 直接进入候选。
    for ev in own_events:
        if ev.kind == "dahai":
            fact = _event_to_fact(ev, has_river=False)
            if fact is not None:
                own_facts.append(fact)
        else:
            events.append(ev)

    # 2) 牌河事件按 actor 分类。当前只有 dahai 会被使用。
    for ev in river_events:
        if ev.kind == "dahai":
            fact = _event_to_fact(ev, has_river=True)
            if fact is not None:
                river_facts.setdefault(fact.actor, []).append(fact)
        else:
            events.append(ev)

    # 3) 别家结构事件。
    for raw in opp_events:
        kind = getattr(raw, "kind", None)
        seat = getattr(raw, "seat", None)
        actor = _actor_or_none(seat)
        if kind == "meld":
            issues.append(FusionIssue(
                kind="unresolved_meld", actor=actor, t=_event_time(raw),
                message=("别家副露只有张数/时刻，缺少类型、牌名、target、consumed；"
                         "这条副露不会进入 mjai"),
            ))
            continue
        if kind in ("draw", "discard") and actor is None:
            issues.append(FusionIssue(
                kind="event_without_actor", actor=None, t=_event_time(raw),
                message=f"{kind} 事件座位未知，未写入事件流",
            ))
            continue
        ev = _raw_to_event(raw)
        if ev is None:
            issues.append(FusionIssue(
                kind="unsupported_visual_event", actor=actor, t=_event_time(raw),
                message=f"尚未接入的视觉事件：{kind!r}",
            ))
            continue
        if ev.kind == "dahai":
            fact = _event_to_fact(ev, has_river=False)
            if fact is not None:
                other_facts.setdefault(fact.actor, []).append(fact)
        else:
            events.append(ev)

    # 4) 自家：手牌事件为主，和 self 牌河一对一配对去重。
    own_facts.sort(key=lambda x: x.t)
    river_facts.setdefault(0, [])
    river_facts[0].sort(key=lambda x: x.t)
    # 自家立直宣言牌的牌河出现可能比手牌事件晚 1 秒以上（横牌动画/识别），
    # 用独立容差配对，避免拆成“无牌河”和“无摸切”两条；对手仍用原容差。
    pairs, own_un, river_un = _align(
        own_facts, river_facts[0], tolerance=self_tol)
    for i, j in pairs:
        own, river = own_facts[i], river_facts[0][j]
        if own.pai != "?" and river.pai != "?" and own.pai != river.pai:
            issues.append(FusionIssue(
                kind="self_tile_mismatch", actor=0, t=own.t,
                message=(f"自家手牌跟踪为 {own.pai}，牌河识别为 {river.pai}；"
                         "采用手牌跟踪结果，标记为阻塞"),
            ))
            conf = min(own.conf, river.conf, 0.5)
        else:
            conf = min(own.conf, river.conf)
        # 正常情况下手牌先看到变化（own.t 更早）；手牌区被动画遮挡时会
        # 晚 2 秒以上才确认，而牌河已经先看到弃牌。此时事件时间采用较早
        # 的牌河时刻，避免补出的打牌排到后续别家动作之后。
        # 合并识别的吃碰后第一打、极快摸切按动作先后补了时间偏移。
        # 提前到牌河时刻会把打牌排到对应的鸣牌或摸牌之前。
        use_own_time = (own.t <= river.t
                        or own.source in ("call_stream", "fast_tsumogiri"))
        paired_t = own.t if use_own_time else river.t
        paired_frame = own.frame if use_own_time else river.frame
        events.append(Event(
            kind="dahai", actor=0, t=paired_t, frame=paired_frame, pai=own.pai,
            tsumogiri=own.tsumogiri, conf=conf, source="fusion",
            sideways=river.sideways,
            evidence=f"{own.evidence}；{river.evidence or '牌河配对'}",
        ))
    for i in own_un:
        own = own_facts[i]
        events.append(Event(
            kind="dahai", actor=0, t=own.t, frame=own.frame, pai=own.pai,
            tsumogiri=own.tsumogiri, conf=own.conf, source="fusion",
            evidence=own.evidence,
        ))
        issues.append(FusionIssue(
            kind="self_discard_without_river", actor=0, t=own.t, blocking=False,
            message="自家手牌事件没有配到牌河同名弃牌，仍以手牌跟踪为准",
        ))
    for j in river_un:
        river = river_facts[0][j]
        events.append(Event(
            kind="dahai", actor=0, t=river.t, frame=river.frame, pai=river.pai,
            tsumogiri=None, conf=min(river.conf, 0.4), source="fusion",
            sideways=river.sideways,
            evidence=f"{river.evidence}；缺自家手牌摸切判定",
        ))
        issues.append(FusionIssue(
            kind="self_discard_missing_tsumogiri", actor=0, t=river.t,
            message="牌河看到自家新弃牌，但手牌跟踪没有对应事件；tsumogiri 未知",
        ))

    # 5) 别家：结构事件给 actor/tsumogiri，牌河给 pai。
    for actor in (1, 2, 3):
        struct = sorted(other_facts.get(actor, []), key=lambda x: x.t)
        named = sorted(river_facts.get(actor, []), key=lambda x: x.t)
        pairs, struct_un, named_un = _align(struct, named, tolerance=tolerance)
        for i, j in pairs:
            s, r = struct[i], named[j]
            events.append(Event(
                kind="dahai", actor=actor, t=s.t, frame=s.frame, pai=r.pai,
                tsumogiri=s.tsumogiri, conf=min(s.conf, r.conf), source="fusion",
                sideways=r.sideways,
                evidence=f"{s.evidence}；{r.evidence}",
            ))
            if s.tsumogiri is None:
                issues.append(FusionIssue(
                    kind="opponent_discard_unknown_category", actor=actor, t=s.t,
                    message="别家打牌的结构事件没有给出摸切/手切，事件保留但阻塞导出",
                ))
        for i in struct_un:
            s = struct[i]
            events.append(Event(
                kind="dahai", actor=actor, t=s.t, frame=s.frame,
                pai=s.pai, tsumogiri=s.tsumogiri, conf=min(s.conf, 0.4),
                source="fusion", evidence=s.evidence,
            ))
            issues.append(FusionIssue(
                kind="opponent_discard_without_tile", actor=actor, t=s.t,
                message="别家打牌结构事件没有配到牌河牌名，pai 未知",
            ))
        for j in named_un:
            r = named[j]
            events.append(Event(
                kind="dahai", actor=actor, t=r.t, frame=r.frame, pai=r.pai,
                tsumogiri=None, conf=min(r.conf, 0.4), source="fusion",
                sideways=r.sideways,
                evidence=f"{r.evidence}；缺别家摸切判定",
            ))
            issues.append(FusionIssue(
                kind="opponent_discard_missing_category", actor=actor, t=r.t,
                message="牌河看到别家新弃牌，但结构事件没有对应条目；tsumogiri 未知",
            ))

    events.sort(key=lambda e: (
        round(float(e.t), 6),
        _SORT_PRIORITY.get(e.kind, 9),
        e.actor if e.actor is not None else 9,
    ))
    issues.sort(key=lambda x: (round(float(x.t), 3), x.kind))
    return FusionResult(events=events, issues=issues)
