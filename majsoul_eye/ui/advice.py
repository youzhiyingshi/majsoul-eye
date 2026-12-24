"""把 Session/AutoRound 返回的建议整理成 HUD 能直接显示的状态。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..reporting import infer_single_ron


_BAKAZE_CN = {"E": "东", "S": "南", "W": "西", "N": "北"}
_ACTOR_CN = {0: "自家", 1: "下家", 2: "对家", 3: "上家"}


@dataclass(frozen=True)
class HudState:
    title: str
    headline: str
    detail: str = ""
    history: tuple[str, ...] = ()
    tone: str = "neutral"          # neutral / good / warning / danger
    choices: tuple[tuple[str, str], ...] = ()


def action_headline(action: dict | None) -> str:
    if not action:
        return "等待 Mortal 建议…"
    kind = str(action.get("type", ""))
    pai = action.get("pai")
    if kind == "dahai":
        mode = {"True": "摸切", "False": "手切"}.get(str(action.get("tsumogiri")))
        return f"打 {pai}" + (f"（{mode}）" if mode else "")
    if kind == "reach":
        return f"立直打 {pai}" if pai else "立直"
    if kind in ("chi", "pon"):
        verb = "吃" if kind == "chi" else "碰"
        used = " ".join(action.get("consumed") or [])
        return (f"用 {used} " if used else "") + f"{verb} {pai or ''}".strip()
    if kind in ("kan", "ankan", "kakan", "daiminkan"):
        verb = {"ankan": "暗杠", "kakan": "加杠", "daiminkan": "明杠"}.get(kind, "杠")
        tile = pai or next(iter(action.get("consumed") or ()), "")
        return f"{verb} {tile}".strip()
    if kind == "hora":
        return "和牌"
    if kind == "ryukyoku":
        return "九种九牌"
    if kind == "none":
        return f"跳过 {pai}" if pai else "跳过"
    return f"{kind} {pai or ''}".strip()


def advice_choices(action: dict) -> tuple[tuple[str, str], ...]:
    """显示全部合法动作中排名靠前的相对权重，不对前三重新归一化。"""
    lines = []
    for rank, item in enumerate(action.get("recommendations", [])[:3], 1):
        value = item["weight"] * 100
        percent = "<0.1%" if value < 0.05 else f"{value:.1f}%"
        lines.append((f"{rank}. {action_headline(item)}", percent))
    return tuple(lines)


def ranked_advice(action: dict) -> list[str]:
    return [f"{name}  {weight}" for name, weight in advice_choices(action)]


def action_detail(action: dict | None) -> str:
    if not action:
        return ""
    meta = action.get("meta") or {}
    parts: list[str] = []
    if action.get("type") == "none":
        parts.append("Mortal 选择不鸣牌")
    shanten = meta.get("shanten")
    if shanten is not None:
        parts.append(f"向听 {shanten}")
    ns = meta.get("eval_time_ns")
    if ns:
        parts.append(f"推理 {float(ns) / 1e6:.0f} ms")
    return " · ".join(parts)


class AdvicePresenter:
    """维护“最近一条建议 + 历史 + 阻塞状态”，不依赖任何 GUI 库。"""

    def __init__(self, *, history_size: int = 4):
        self._history: deque[str] = deque(maxlen=max(1, int(history_size)))
        self._round_title = "等待开局"
        self._headline = "等待干净发牌帧"
        self._detail = "请从下一局发牌开始，保持游戏窗口可见"
        self._tone = "neutral"
        self._last_advice: dict | None = None
        self._blocked_detail = ""
        self._prev_header = None
        self._riichi_actors: set[int] = set()
        self._active = False

    def state(self) -> HudState:
        if self._blocked_detail:
            return HudState(
                title="雀魂眼 · 已暂停", headline="本局暂停建议",
                detail=self._blocked_detail, history=tuple(self._history),
                tone="danger")
        title = f"雀魂眼 · {self._round_title}"
        if self._active and self._riichi_actors:
            seats = "、".join(name for actor, name in _ACTOR_CN.items()
                             if actor in self._riichi_actors)
            title += f" · {seats}立直"
        elif self._last_advice is not None:
            title += " · Mortal 建议"
        choices = advice_choices(self._last_advice) if self._last_advice else ()
        if choices:
            return HudState(title, "\n".join(f"{name}  {pct}" for name, pct in choices),
                            tone="good", choices=choices)
        return HudState(
            title=title, headline=self._headline,
            detail=self._detail, history=tuple(self._history),
            tone=self._tone)

    def update(self, update, t: float = 0.0) -> HudState:
        """update 可以是 AutoRoundRuntime 的 AutoUpdate，也可以是测试替身。"""
        t = float(t)
        started = bool(getattr(update, "started", False))
        self._active = bool(getattr(update, "active", started))
        blocked = bool(getattr(update, "blocked", False))
        note = str(getattr(update, "note", "") or "")
        rtu = getattr(update, "runtime_update", None)
        session = getattr(rtu, "session", None) if rtu is not None else None
        committed = getattr(session, "committed_events", None)
        new_events = committed or getattr(session, "events", None) or []

        if started:
            clean = getattr(update, "clean", None)
            header = getattr(clean, "header", None) if clean is not None else None
            self._headline = "等待 Mortal 建议…"
            self._tone = "neutral"
            self._last_advice = None
            self._blocked_detail = ""
            self._history.clear()
            if header is not None:
                self._round_title = (
                    f"{_BAKAZE_CN.get(header.bakaze, header.bakaze)}"
                    f"{header.kyoku}局")
                self._detail = (
                    f"亲家 actor {header.oya} · 分数 {list(header.scores)} · "
                    f"本场 {header.honba} · 供托 {header.kyotaku}")
                if self._prev_header is not None:
                    prev = self._prev_header
                    prev_id = (prev.bakaze, int(prev.kyoku), int(prev.honba),
                               int(prev.kyotaku), int(prev.oya),
                               tuple(prev.scores))
                    cur_id = (header.bakaze, int(header.kyoku),
                              int(header.honba), int(header.kyotaku),
                              int(header.oya), tuple(header.scores))
                    if prev_id != cur_id:
                        deltas = [int(a) - int(b)
                                  for a, b in zip(header.scores, prev.scores)]
                        fmt = [f"+{d}" if d > 0 else str(d)
                               for d in deltas]
                        hint = infer_single_ron(prev, header,
                                                self._riichi_actors)
                        lead = ""
                        if hint is not None:
                            lead = (
                                f"疑似荣和：{_ACTOR_CN.get(hint['winner'], hint['winner'])}"
                                f" 荣和 {_ACTOR_CN.get(hint['loser'], hint['loser'])}"
                                f"（推断） · ")
                        self._headline = "上一局分数结算"
                        self._detail = (
                            lead + "分数变化 " + "/".join(fmt)
                            + f" · 本场 {int(header.honba) - int(prev.honba):+d}"
                            + f" · 供托 {int(header.kyotaku) - int(prev.kyotaku):+d}")
                self._prev_header = header
            else:
                self._round_title = "已开局"
                self._detail = "等待 Mortal 建议…"
            self._riichi_actors.clear()
        for ev in new_events:
            kind = getattr(ev, "kind", None)
            actor = getattr(ev, "actor", None)
            if actor in _ACTOR_CN and (kind == "reach_accepted" or (
                    not committed and kind == "dahai" and getattr(ev, "sideways", False))):
                self._riichi_actors.add(actor)

        if blocked:
            self._blocked_detail = (note or "事件流阻塞") + " · 等待下一局干净发牌"
            self._last_advice = None
            self._tone = "danger"
            return self.state()

        if self._blocked_detail:
            return self.state()

        advice = getattr(update, "advice", None)
        if advice is None and session is not None:
            advice = getattr(session, "advice", None) if session is not None else None

        if not self._active and "本局结束" in note:
            self._last_advice = None
            self._headline = note.split("，等待")[0]
            self._detail = "等待下一局发牌"
            self._tone = "neutral"
        elif advice:
            text = action_headline(advice)
            self._last_advice = dict(advice)
            self._headline = text
            self._detail = action_detail(advice)
            self._tone = "warning" if advice.get("type") == "none" else "good"
            self._history.append(f"t={t:.1f}s {text}")
        elif new_events and self._last_advice is not None:
            # 立直动画会使上一家的打牌确认晚于自家摸牌。此时仍在
            # 等待自家选择弃牌，不能让迟到的对手事件抹掉建议。
            if (self._last_advice.get("type") in ("dahai", "reach", "ankan", "kakan")
                    and all(getattr(ev, "actor", None) != 0 for ev in new_events)
                    and getattr(getattr(getattr(rtu, "signals", None), "own", None),
                                "drawn", None) is not None):
                return self.state()
            # 局面已经出现新的稳定事件，但 Mortal 没有返回新的可行动建议。
            # 旧建议已经被这一事件消费/推翻，不能继续挂在 HUD 上误导玩家。
            self._last_advice = None
            self._headline = "等待 Mortal 建议…"
            self._detail = "局面已变化，等待下一次应答"
            self._tone = "neutral"
        elif note and not self._active:
            self._detail = note
        return self.state()
