"""局内事件 → 日志窗口的文本行。

纯逻辑，不依赖 Tk：``run_advisor`` 的采集线程在每帧处理完成后把
``AutoUpdate`` 交给 :class:`EventLogPresenter`，拿到本帧新增的日志行，
再推入日志窗口（或控制台）。这样日志窗口只负责显示，测试也能直接验证
事件文案与状态机。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .advice import action_headline, ranked_advice

_ACTOR_CN = {0: "自家", 1: "下家", 2: "对家", 3: "上家"}
_BAKAZE_CN = {"E": "东", "S": "南", "W": "西", "N": "北"}

#: 日志行语气，与 log_window 的配色表对应。
LOG_TONES = ("neutral", "muted", "info", "good", "warning", "danger", "advice")


@dataclass(frozen=True)
class LogLine:
    """一条日志：时间（秒）、正文和语气。"""

    t: float
    text: str
    tone: str = "neutral"

    def display(self) -> str:
        return f"{float(self.t):8.1f}s  {self.text}"


def actor_label(actor: Any) -> str:
    if actor is None:
        return ""
    try:
        return _ACTOR_CN.get(int(actor), f"actor {actor}")
    except (TypeError, ValueError):
        return str(actor)


def round_name(header: Any) -> str:
    if header is None:
        return "未知场次"
    return f"{_BAKAZE_CN.get(header.bakaze, header.bakaze)}{int(header.kyoku)}局"


def format_header(header: Any) -> str:
    """开局一行的正文：局数、亲家、本场/供托、分数和宝牌指示。"""
    if header is None:
        return "开局（场况未读取）"
    parts = [
        f"开局 {round_name(header)}",
        f"亲家 {actor_label(getattr(header, 'oya', None)) or '?'}",
        f"本场 {int(header.honba)}",
        f"供托 {int(header.kyotaku)}",
        "分数 " + "/".join(str(int(x)) for x in header.scores),
    ]
    marker = getattr(header, "dora_marker", None)
    if marker and marker != "?":
        parts.append(f"宝牌指示 {marker}")
    return " · ".join(parts)


def format_event(ev: Any) -> tuple[str, str]:
    """把一条内部事件转成 (正文, 语气)。"""
    kind = str(getattr(ev, "kind", "") or "")
    actor = getattr(ev, "actor", None)
    who = actor_label(actor)
    lead = f"{who} " if who else ""
    pai = getattr(ev, "pai", None) or "?"
    consumed = tuple(getattr(ev, "consumed", ()) or ())
    target = getattr(ev, "target", None)

    if kind == "tsumo":
        return f"{lead}摸 {pai}", "neutral"
    if kind == "dahai":
        labels: list[str] = []
        mode = getattr(ev, "tsumogiri", None)
        if mode is not None:
            labels.append("摸切" if bool(mode) else "手切")
        sideways = bool(getattr(ev, "sideways", False))
        if sideways:
            labels.append("横置")
        suffix = f"（{'，'.join(labels)}）" if labels else ""
        return f"{lead}打 {pai}{suffix}", ("warning" if sideways else "neutral")
    if kind == "chi":
        used = f"（{' '.join(consumed)}）" if consumed else ""
        tail = f" ← {actor_label(target)}" if target is not None else ""
        return f"{lead}吃 {pai}{used}{tail}", "info"
    if kind == "pon":
        tail = f" ← {actor_label(target)}" if target is not None else ""
        return f"{lead}碰 {pai}{tail}", "info"
    if kind == "daiminkan":
        tail = f" ← {actor_label(target)}" if target is not None else ""
        return f"{lead}明杠 {pai}{tail}", "info"
    if kind == "ankan":
        return f"{lead}暗杠 {pai}", "info"
    if kind == "kakan":
        return f"{lead}加杠 {pai}", "info"
    if kind == "reach":
        return f"{lead}立直宣言", "warning"
    if kind == "reach_accepted":
        return f"{lead}立直成立", "warning"
    if kind == "dora":
        return f"新宝牌指示牌 {getattr(ev, 'dora_marker', None) or '?'}", "info"
    if kind == "hora":
        if (target is not None and actor is not None
                and int(target) != int(actor)):
            body = f"{lead}荣和 {actor_label(target)}"
        else:
            body = f"{lead}自摸"
        if pai != "?":
            body += f"（{pai}）"
        return body, "good"
    if kind == "ryukyoku":
        return "流局", "warning"
    if kind == "start_kyoku":
        return f"{lead}开局", "info"
    if kind == "end_kyoku":
        return "本局结束", "warning"
    if kind == "end_game":
        return "对局结束", "warning"
    return f"{lead}{kind} {pai}".strip(), "neutral"


def _new_events(session: Any) -> list[Any]:
    """取本帧真正提交给 Mortal 的事件（含展开的立直事件）。"""
    if session is None:
        return []
    committed = getattr(session, "committed_events", None)
    if committed:
        return list(committed)
    return list(getattr(session, "events", []) or [])


class EventLogPresenter:
    """把每帧 ``AutoUpdate`` 转成新增日志行，并跟踪本局是否在运行。"""

    def __init__(self) -> None:
        self._was_active = False

    def reset(self) -> None:
        self._was_active = False

    def update(self, update: Any, t: float = 0.0) -> list[LogLine]:
        lines: list[LogLine] = []
        t = float(t)
        started = bool(getattr(update, "started", False))
        active = bool(getattr(update, "active", False))
        blocked = bool(getattr(update, "blocked", False))
        note = str(getattr(update, "note", "") or "")
        rtu = getattr(update, "runtime_update", None)
        session = getattr(rtu, "session", None) if rtu is not None else None

        if started:
            clean = getattr(update, "clean", None)
            header = getattr(clean, "header", None) if clean is not None else None
            text = format_header(header)
            if getattr(clean, "late", False):
                text += " · 补录开局"
            if note == "detected new round":
                text += " · 自动换局"
            lines.append(LogLine(t, text, "info"))
            own = getattr(clean, "own", None) if clean is not None else None
            tiles = list(getattr(own, "hand_tiles", []) or []) if own is not None else []
            if tiles:
                body = "起手 " + " ".join(str(x) for x in tiles)
                drawn = getattr(own, "drawn", None)
                if drawn is not None:
                    body += f"　摸 {getattr(drawn, 'label', '?')}"
                lines.append(LogLine(t, body, "muted"))

        for ev in _new_events(session):
            body, tone = format_event(ev)
            lines.append(LogLine(float(getattr(ev, "t", t)), body, tone))

        advice = getattr(update, "advice", None)
        if advice:
            action_type = str(advice.get("type", "")) if isinstance(advice, dict) else ""
            ranking = ranked_advice(advice)
            text = "   ".join(ranking) if ranking else action_headline(advice)
            lines.append(LogLine(
                t, f"建议：{text}",
                "warning" if not ranking and action_type == "none" else "advice"))

        if blocked:
            lines.append(LogLine(t, f"本局暂停：{note or '事件流阻塞'}", "danger"))
            issues = (list(getattr(session, "blocking_issues", []) or [])
                      if session is not None else [])
            for issue in issues[:3]:
                message = str(getattr(issue, "message", issue) or "").strip()
                if not message:
                    continue
                kind = str(getattr(issue, "kind", "") or "")
                prefix = f"[{kind}] " if kind and kind not in message else ""
                lines.append(LogLine(
                    float(getattr(issue, "t", t)),
                    f"  · {prefix}{message}", "danger"))
            if len(issues) > 3:
                lines.append(LogLine(
                    t, f"  · 另有 {len(issues) - 3} 条阻塞问题", "danger"))
        elif not active and self._was_active:
            lines.append(LogLine(
                t, f"本局结束：{note}" if note else "本局结束，等待下一局发牌",
                "warning"))

        self._was_active = active
        return lines
