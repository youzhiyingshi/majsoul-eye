"""离线融合器的增量/稳定前缀封装。

调用方持续把三路事件加入缓冲，再以当前时钟 ``now`` 调用 ``advance()``：

  · 默认只提交时间不晚于 ``now - hold_sec`` 的融合事件；到那时，一个事件在
    ``±tolerance`` 内的所有候选配对事件都已经到达，配对结果已经稳定；
  · ``eager=True`` 时，只要当前融合结果在「安全地平线」之后没有任何待配对
    问题，就把所有已经一致的事件立刻放出（实时链路用，不必白等 hold_sec）；
    一旦该区间存在缺少配对/缺字段的问题，就退回稳定窗口，避免把半配对的
    事件提前送进 Mortal；
  · 已提交事件按语义键去重，重复调用 advance 不会重复输出。

当前保留整局事件并每次重算融合，单局事件量很小（几百条）。等实时链路
验证完成后，再替换成有界窗口实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..protocol.events import Event
from .event_fusion import FusionIssue, FusionResult, fuse_events


@dataclass
class StreamUpdate:
    events: list[Event]
    blocking_issues: list[FusionIssue]
    result: FusionResult


def _event_key(ev: Event) -> tuple:
    return (
        round(float(ev.t), 3), ev.kind, ev.actor, ev.pai,
        ev.tsumogiri, ev.target, tuple(ev.consumed),
        ev.dora_marker, tuple(ev.deltas) if ev.deltas is not None else None,
    )


class StreamingFuser:
    def __init__(self, *, tolerance: float = 1.0,
                 hold_sec: float | None = None,
                 self_tolerance: float | None = None,
                 eager: bool = False,
                 self_missing_grace: float = 1.5):
        if tolerance <= 0:
            raise ValueError("tolerance 必须大于 0")
        if self_tolerance is not None and self_tolerance <= 0:
            raise ValueError("self_tolerance 必须大于 0")
        if self_missing_grace < 0:
            raise ValueError("self_missing_grace 必须 >= 0")
        self.tolerance = float(tolerance)
        self.self_tolerance = (self.tolerance if self_tolerance is None
                               else float(self_tolerance))
        self.hold_sec = (2.0 * self.tolerance if hold_sec is None
                         else float(hold_sec))
        if self.hold_sec < self.tolerance:
            raise ValueError("hold_sec 必须 >= tolerance")
        self.eager = bool(eager)
        # 牌河先看到自家弃牌、手牌区因动画遮挡晚 1~2 秒才确认时，手牌
        # 事件仍可能在稳定窗口之后到达。这类“缺少自家摸切判定”的问题
        # 额外宽限一段时间；宽限期内不越过该问题提交后续事件，等手牌
        # 跟踪器补出事件后自动配对消失。
        self.self_missing_grace = float(self_missing_grace)
        self._own: list[Event] = []
        self._river: list[Event] = []
        self._opp: list[Any] = []
        self._direct: list[Event] = []
        self._emitted: set[tuple] = set()
        self._horizon = float("-inf")

    def reset(self) -> None:
        self._own.clear()
        self._river.clear()
        self._opp.clear()
        self._direct.clear()
        self._emitted.clear()
        self._horizon = float("-inf")

    def add_own(self, events: Iterable[Event]) -> None:
        self._own.extend(events)

    def add_river(self, events: Iterable[Event]) -> None:
        self._river.extend(events)

    def add_opp(self, events: Iterable[Any]) -> None:
        self._opp.extend(events)

    def add_direct(self, events: Iterable[Event]) -> None:
        """加入已确认的完整事件（不参与配对），如已解析的吃碰或补录事件。"""
        self._direct.extend(events)

    @property
    def horizon(self) -> float:
        return self._horizon

    #: 允许额外宽限的“可能被迟到自家事件消解”的问题种类。
    _GRACE_KINDS = frozenset({"self_discard_missing_tsumogiri"})

    def _effective_horizon(self, result: FusionResult, now: float,
                           safe: float) -> float:
        """对可等待的自家缺摸切问题，在 hold 之外多留 grace 秒。"""
        if self.self_missing_grace <= 0:
            return safe
        limit = now - self.hold_sec - self.self_missing_grace
        horizon = safe
        for issue in result.issues:
            if (issue.kind == "self_discard_without_river"
                    and now - float(issue.t) < self.self_tolerance):
                # 自家立直时手牌先变，横牌确认可能晚于 hold。过早提交的
                # 普通弃牌无法在后续补成立直，最多等到自家配对窗口结束。
                horizon = min(horizon, float(issue.t) - 1e-6)
            if (issue.blocking and issue.kind in self._GRACE_KINDS
                    and float(issue.t) > limit):
                horizon = min(horizon, float(issue.t) - 1e-6)
        return horizon

    def _fuse(self) -> FusionResult:
        return fuse_events(self._own, self._river, self._opp,
                           tolerance=self.tolerance,
                           self_tolerance=self.self_tolerance,
                           direct_events=self._direct)

    def _release(self, result: FusionResult, horizon: float) -> StreamUpdate:
        new_events: list[Event] = []
        for ev in result.events:
            if ev.t > horizon + 1e-9:
                break
            key = _event_key(ev)
            if key in self._emitted:
                continue
            self._emitted.add(key)
            new_events.append(ev)
        blocking = [x for x in result.issues
                    if x.blocking and x.t <= horizon + 1e-9]
        self._horizon = max(self._horizon, horizon)
        return StreamUpdate(events=new_events, blocking_issues=blocking,
                            result=result)

    def advance(self, now: float, *, allow_eager: bool = True,
                eager_cap: float | None = None,
                pending_discards: dict[tuple[int, float], str] | None = None) -> StreamUpdate:
        """提交新事件。

        默认提交时间 <= now - hold_sec 的事件；eager 模式下如果全部已有
        事件都能无问题地配对，就提前提交到当前最新事件的时间。
        """
        now = float(now)
        # 融合器要看到“当前全部事件”，才能让边界附近的事件配到另一路的
        # 稍晚事件；输出只放行 horizon 以前的。
        result = self._fuse()
        safe = now - self.hold_sec
        safe = self._effective_horizon(result, now, safe)
        if pending_discards:
            for issue in result.issues:
                if (issue.kind == "opponent_discard_missing_category"
                        and (issue.actor, issue.t) in pending_discards
                        and now - issue.t < self.hold_sec + 0.8):
                    # 只为已排队的这一打多留约三帧。其推断摸牌也必须留在
                    # 窗口内，防止补齐后顺序倒退或已提交下家的动作。
                    limit = issue.t - 0.011
                    safe = min(safe, limit)
                    eager_cap = limit if eager_cap is None else min(eager_cap, limit)
        if not (self.eager and allow_eager):
            return self._release(result, safe)
        candidate = safe
        for ev in result.events:
            if ev.t > now + 1e-9:
                break
            candidate = max(candidate, float(ev.t))
        if eager_cap is not None:
            candidate = min(candidate, float(eager_cap))
        if candidate > safe + 1e-9:
            # 安全地平线之后只要还有配对/字段问题，就不抢跑这一批事件。
            pending = [
                x for x in result.issues
                if safe + 1e-9 < x.t <= candidate + 1e-9
            ]
            if not pending:
                return self._release(result, candidate)
        return self._release(result, safe)

    def flush(self) -> StreamUpdate:
        """对局结束/离线回放收尾：提交缓冲里的全部事件。"""
        return self._release(self._fuse(), float("inf"))
