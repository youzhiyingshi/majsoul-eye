"""实时 Session：把视觉事件流稳定前缀逐条送给本地 Mortal。

当前阶段输入是事件级接口（自家事件、牌河事件、别家结构事件），截图循环
或录像循环在下一层负责产生这些事件。Session 负责：

  · 维护 StreamingFuser 的稳定提交；
  · 有阻塞问题时暂停，不把缺字段事件塞给 Mortal；
  · 只把新增 mjai 事件逐条发给常驻进程；
  · 收集返回的自家建议（dahai / pon / chi / kan / reach / hora 等）。

本地 ``mortal_local_bot.py --ack-all`` 对每条输入事件都给一个应答，其中
不可行动事件为 ``{"type":"none"}``。因此 Session 可以对每条 mjai 事件做
一次确定的 send/read，不需要猜 Mortal 此刻是否能行动。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from ..mortal import MortalError, MortalProcess
from ..paths import REPO_ROOT
from ..protocol import (
    Event,
    MjaiExporter,
    ProtocolError,
    RoundHeader,
    round_to_mjai,
)
from .event_fusion import FusionIssue
from .streaming_fusion import StreamingFuser


def _without_post_call_draws(events: list[Event], previous: Event | None) -> list[Event]:
    """迟到的吃碰已证实，撤销首打前由结构跟踪推断的摸牌。"""
    out = []
    for i, ev in enumerate(events):
        if (previous and previous.kind in ("chi", "pon")
                and ev.kind == "tsumo" and ev.source == "opp_events" and ev.pai == "?"
                and ev.actor == previous.actor and i + 1 < len(events)):
            discard = events[i + 1]
            if (discard.kind == "dahai" and discard.actor == ev.actor
                    and 0 <= discard.t - ev.t <= 0.02):
                continue
        if (previous and previous.kind in ("chi", "pon")
                and ev.kind == "dahai" and ev.actor == previous.actor and ev.tsumogiri):
            ev = replace(ev, tsumogiri=False)
        out.append(ev)
        previous = ev
    return out


def expand_riichi_events(events: list[Event], history: Iterable[Event] = ()) -> list[Event]:
    """横置的立直宣言牌 → 在它前后补 reach / reach_accepted。

    横置牌只能证明“这张弃牌是立直宣言牌”；reach 在 mjai 中位于该打牌
    之前，因此这里把推断事件插回正确顺序。当前没有处理“宣言牌被荣和”
    导致 reach_accepted 不存在的情况。
    """
    # 立直宣言牌被鸣走后，下一张弃牌也会横放。同一局不能再次立直，
    # 已经吃碰明杠的玩家也不能立直。暗杠不破坏门清。
    ineligible = {"chi", "pon", "daiminkan", "kakan", "reach_accepted"}
    excluded = {e.actor for e in history if e.kind in ineligible}
    out: list[Event] = []
    for i, ev in enumerate(events):
        if ev.kind in ineligible:
            excluded.add(ev.actor)
        if ev.kind == "dahai" and ev.sideways and ev.actor in excluded:
            ev = replace(ev, sideways=False)
        if ev.kind == "dahai" and ev.sideways:
            excluded.add(ev.actor)
            has_reach = any(
                x.kind == "reach" and x.actor == ev.actor
                and abs(x.t - ev.t) <= 2.0 for x in out)
            if not has_reach:
                out.append(Event(
                    kind="reach", actor=ev.actor, t=ev.t - 0.005,
                    frame=ev.frame, conf=ev.conf, source="inferred_riichi",
                    evidence="立直宣言牌横置 → 推断 reach"))
            out.append(ev)
            # 宣言牌和下一家摸牌同帧时，立直成立排在摸牌前，时间不能越过它。
            accepted_at = ev.t + 0.005
            if i + 1 < len(events):
                accepted_at = min(accepted_at, events[i + 1].t)
            out.append(Event(
                kind="reach_accepted", actor=ev.actor, t=accepted_at,
                frame=ev.frame, conf=ev.conf, source="inferred_riichi",
                evidence="立直宣言牌已打出 → 推断 reach_accepted"))
        else:
            out.append(ev)
    return out


@dataclass
class SessionUpdate:
    events: list[Event] = field(default_factory=list)
    committed_events: list[Event] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)
    advice: dict[str, Any] | None = None
    blocked: bool = False
    blocking_issues: list[FusionIssue] = field(default_factory=list)
    note: str = ""
    advice_event: Event | None = None


def visible_tile_issue(header, events, player_id=0):
    """按首次可见时刻计数。打过再被鸣的牌、自己的副露和加杠原刻不重复计。"""
    seen = Counter()
    def check(tiles, ev=None):
        for tile in tiles:
            if not tile or tile == "?":
                continue
            base = tile.removesuffix("r")
            seen[base] += 1
            if seen[base] > 4:
                return FusionIssue("visible_tile_overflow",
                                   f"可见牌中出现第 5 张 {base}（含赤牌），请核对牌河、副露和宝牌",
                                   t=ev.t if ev else 0., actor=ev.actor if ev else None)

    issue = check((*header.tehais[player_id], header.dora_marker))
    if issue:
        return issue
    for ev in events:
        if ev.kind == "dora":
            tiles = (ev.dora_marker,)
        elif ev.actor == player_id:
            tiles = (ev.pai,) if ev.kind == "tsumo" else ()
        elif ev.kind in ("dahai", "kakan"):
            tiles = (ev.pai,)
        elif ev.kind in ("chi", "pon", "daiminkan", "ankan"):
            tiles = ev.consumed or ()
        else:
            continue
        issue = check(tiles, ev)
        if issue:
            return issue
    return None


class LiveSession:
    def __init__(self, header: RoundHeader, *,
                 player_id: int = 0,
                 mortal=None,
                 mortal_argv: list[str] | tuple[str, ...] | None = None,
                 ack_all: bool = True,
                 tolerance: float = 1.0,
                 hold_sec: float | None = None,
                 timeout: float = 60.0,
                 self_tolerance: float = 2.0,
                 eager: bool = False):
        if not 0 <= int(player_id) <= 3:
            raise ValueError("player_id 必须是 0..3")
        if self_tolerance <= 0:
            raise ValueError("self_tolerance 必须大于 0")
        if mortal is None and not mortal_argv:
            raise ValueError("需要 mortal 进程对象或 mortal_argv")
        self.header = header
        self.player_id = int(player_id)
        self._ack_all = bool(ack_all)
        self._timeout = float(timeout)
        self._fuser = StreamingFuser(
            tolerance=tolerance, hold_sec=hold_sec,
            self_tolerance=self_tolerance, eager=eager)
        issue = visible_tile_issue(header, (), player_id)
        if issue:
            raise ProtocolError(issue.message)
        self._accepted: list[Event] = []
        self._sent_mjai = 0
        self._last_event_t: float | None = None
        self._blocked = False
        self._blocking_issues: list[FusionIssue] = []
        self._note = ""
        self._owns_proc = mortal is None
        self._proc = mortal if mortal is not None else MortalProcess(mortal_argv)
        self._eager = bool(eager)

        try:
            for ev in round_to_mjai(header):
                self._exchange(ev)
                self._sent_mjai += 1
        except Exception:
            if self._owns_proc:
                self._proc.close()
            raise

    @classmethod
    def start_local(cls, header: RoundHeader, *, player_id: int = 0,
                    tolerance: float = 1.0,
                    timeout: float = 60.0,
                    self_tolerance: float = 2.0) -> "LiveSession":
        launcher = str(REPO_ROOT / "scripts" / "mortal_local.cmd")
        return cls(
            header, player_id=player_id,
            mortal_argv=[launcher, str(player_id), "--ack-all"],
            ack_all=True, tolerance=tolerance, timeout=timeout,
            self_tolerance=self_tolerance,
        )

    def add_own(self, events: Iterable[Event]) -> None:
        self._fuser.add_own(events)

    def add_river(self, events: Iterable[Event]) -> None:
        self._fuser.add_river(events)

    def add_opp(self, events: Iterable[Any]) -> None:
        self._fuser.add_opp(events)

    def add_direct(self, events: Iterable[Event]) -> None:
        """直接送入协议事件（例如已解析的对家吃/碰），不参与两两配对。"""
        self._fuser.add_direct(events)

    def interrupt(self, note: str, issues: list[FusionIssue] | None = None) -> SessionUpdate:
        """外部发现失步（采集停顿、事件缺失等）时暂停本局，等下一局重开。"""
        return self._block(note, list(issues or []))

    @property
    def committed_events(self) -> list[Event]:
        return list(self._accepted)

    @property
    def blocked(self) -> bool:
        return self._blocked

    @property
    def blocking_issues(self) -> list[FusionIssue]:
        return list(self._blocking_issues)

    @property
    def note(self) -> str:
        return self._note

    def _exchange(self, event: dict[str, Any]) -> dict[str, Any] | None:
        self._proc.send(event)
        if not self._ack_all:
            return None
        return self._proc.read_action(self._timeout)

    def _block(self, note: str, issues: list[FusionIssue] | None = None) -> SessionUpdate:
        self._blocked = True
        self._note = note
        if issues is not None:
            self._blocking_issues = list(issues)
        return SessionUpdate(blocked=True, blocking_issues=list(self._blocking_issues),
                             note=note)

    def _commit(self, new_events: list[Event]) -> SessionUpdate:
        if not new_events:
            return SessionUpdate()
        if self._last_event_t is not None:
            first_t = new_events[0].t
            if first_t < self._last_event_t - 1e-6:
                return self._block(
                    f"融合事件时间倒退：已提交到 {self._last_event_t:.3f}，"
                    f"新事件为 {first_t:.3f}")

        new_events = _without_post_call_draws(
            new_events, self._accepted[-1] if self._accepted else None)
        expanded = expand_riichi_events(new_events, self._accepted)
        candidate = self._accepted + expanded
        try:
            issue = visible_tile_issue(self.header, candidate, self.player_id)
            if issue:
                return self._block(issue.message, [issue])
            mjai = MjaiExporter(self.header).build(candidate)
        except ProtocolError as exc:
            return self._block(f"稳定事件无法导出为合法 mjai：{exc}")
        new_mjai = mjai[self._sent_mjai:]
        if len(new_mjai) != len(expanded):
            return self._block("mjai 新增事件数量不符，历史事件可能被回写")
        actions: list[dict[str, Any]] = []
        advice_event = None
        for i, (ev, item) in enumerate(zip(expanded, new_mjai)):
            try:
                reply = self._exchange(item)
            except (MortalError, OSError) as exc:
                # 子进程退出或超时后不能跨过失败事件继续推理。只把已经
                # 应答的前缀写进报告，保留触发异常的事件和原始错误。
                note = f"Mortal 处理 {ev.kind} {ev.pai or ''} 失败：{exc}"
                update = self._block(note, [FusionIssue(
                    kind="mortal_error", message=note, actor=ev.actor, t=ev.t)])
                update.committed_events = expanded[:i]
                return update
            self._accepted.append(ev)
            self._sent_mjai += 1
            # 普通协议回执也叫 none。只有引擎在可鸣牌的窗口明确选择
            # 不鸣时，才把它作为一次“跳过”建议展示。
            if reply and (reply.get("type") not in (None, "none")
                          or reply.get("can_call")):
                actions.append(reply)
                advice_event = ev
        self._last_event_t = max(ev.t for ev in expanded)
        advice = actions[-1] if actions else None
        return SessionUpdate(events=list(new_events),
                             committed_events=list(expanded),
                             actions=actions, advice=advice, advice_event=advice_event)

    def advance(self, now: float, *, allow_eager: bool = True,
                eager_cap: float | None = None,
                pending_discards: dict[tuple[int, float], str] | None = None) -> SessionUpdate:
        if self._blocked:
            return SessionUpdate(blocked=True,
                                 blocking_issues=list(self._blocking_issues),
                                 note=self._note)
        update = self._fuser.advance(
            now, allow_eager=allow_eager and self._eager, eager_cap=eager_cap,
            pending_discards=pending_discards)
        if update.blocking_issues:
            for i, issue in enumerate(update.blocking_issues):
                if issue.kind == "opponent_discard_missing_category":
                    seat = {1: "下家", 2: "对家", 3: "上家"}.get(issue.actor, "别家")
                    reason = (pending_discards or {}).get(
                        (issue.actor, issue.t), "手牌跟踪队列中没有对应出牌")
                    update.blocking_issues[i] = replace(
                        issue, message=f"{seat}弃牌已识别，无法判断摸切或手切。{reason}")
            return self._block(
                f"融合出现阻塞问题（{len(update.blocking_issues)} 条），暂停送入 Mortal",
                update.blocking_issues)
        return self._commit(update.events)

    def flush(self) -> SessionUpdate:
        if self._blocked:
            return SessionUpdate(blocked=True,
                                 blocking_issues=list(self._blocking_issues),
                                 note=self._note)
        update = self._fuser.flush()
        if update.blocking_issues:
            return self._block(
                f"融合出现阻塞问题（{len(update.blocking_issues)} 条），暂停送入 Mortal",
                update.blocking_issues)
        return self._commit(update.events)

    def close(self) -> None:
        if self._owns_proc:
            self._proc.close()

    def __enter__(self) -> "LiveSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
