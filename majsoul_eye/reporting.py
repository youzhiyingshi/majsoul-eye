"""回合级运行报告：汇总自动开局、新局切换、建议和阻塞原因。"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any


def _compact_action(action: dict[str, Any]) -> dict[str, Any]:
    meta = action.get("meta") or {}
    return {
        "type": action.get("type"),
        "actor": action.get("actor"),
        "pai": action.get("pai"),
        "tsumogiri": action.get("tsumogiri"),
        "target": action.get("target"),
        "consumed": list(action.get("consumed") or []),
        "recommendations": action.get("recommendations", []),
        "meta": {
            "shanten": meta.get("shanten"),
            "eval_time_ns": meta.get("eval_time_ns"),
            "is_greedy": meta.get("is_greedy"),
        },
    }


def infer_single_ron(prev, cur, riichi_actors) -> dict[str, Any] | None:
    """只从相邻局头推导“单人荣和”，其他结果返回 None。

    用 (新分数 - 旧分数) 加回本局立直者各 1000 点后：
      · 荣和必须恰好一个正数、一个负数，其余两家为 0；
      · 新局供托为 0；
      · 赢家收益与放铳者损失之和，必须等于旧供托 + 本局立直棒数。

    这个模式用于排除自摸、流局、双响/三响；但它仍依赖分数/供托 OCR 和立直
    识别全部正确，结果应视为带“疑似”性质的推断，而不是画面确认。
    """
    riichi = {int(x) for x in riichi_actors or ()}
    prev_scores = [int(x) for x in prev.scores]
    cur_scores = [int(x) for x in cur.scores]
    if len(prev_scores) != 4 or len(cur_scores) != 4:
        return None
    if int(cur.kyotaku) != 0:
        return None
    adjusted = [
        cur_scores[i] - prev_scores[i] + (1000 if i in riichi else 0)
        for i in range(4)
    ]
    positive = [i for i, x in enumerate(adjusted) if x > 0]
    negative = [i for i, x in enumerate(adjusted) if x < 0]
    if len(positive) != 1 or len(negative) != 1:
        return None
    winner, loser = positive[0], negative[0]
    if any(adjusted[i] != 0 for i in range(4)
           if i not in (winner, loser)):
        return None
    if adjusted[winner] + adjusted[loser] != \
            1000 * (int(prev.kyotaku) + len(riichi)):
        return None
    return {
        "kind": "ron",
        "winner": winner,
        "loser": loser,
        "riichi_actors": sorted(riichi),
        "confidence": "inferred",
    }


@dataclass
class RoundReport:
    sessions: list[dict[str, Any]] = field(default_factory=list)
    settlements: list[dict[str, Any]] = field(default_factory=list)
    frames: int = 0
    timings_ms: list[float] = field(default_factory=list)
    _current: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _last_header: Any = field(default=None, init=False, repr=False)
    _riichi_actors: set[int] = field(default_factory=set, init=False, repr=False)

    def add_timing(self, ms: float) -> None:
        self.timings_ms.append(max(0.0, float(ms)))

    def timing_summary(self) -> dict[str, Any]:
        if not self.timings_ms:
            return {}
        vals = sorted(self.timings_ms)
        n = len(vals)
        p95 = vals[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
        p50 = statistics.median(vals)
        return {
            "count": n,
            "mean_ms": round(statistics.fmean(vals), 2),
            "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2),
            "max_ms": round(float(vals[-1]), 2),
        }

    def _close_current(self, t: float, reason: str) -> None:
        if self._current is not None and self._current.get("ended_t") is None:
            self._current["ended_t"] = round(float(t), 3)
            self._current["end_reason"] = reason
        self._current = None

    @staticmethod
    def _header_dict(header) -> dict[str, Any]:
        return {
            "bakaze": header.bakaze,
            "kyoku": int(header.kyoku),
            "honba": int(header.honba),
            "kyotaku": int(header.kyotaku),
            "oya": int(header.oya),
            "scores": list(header.scores),
            "dora_marker": header.dora_marker,
            "own_hand": list(header.tehais[0]),
        }

    def record(self, t: float, auto_update) -> None:
        """记录 AutoRoundRuntime.process() 的一次返回值。"""
        self.frames += 1
        t = float(t)
        started = bool(getattr(auto_update, "started", False))
        blocked = bool(getattr(auto_update, "blocked", False))
        note = str(getattr(auto_update, "note", "") or "")

        if started:
            self._close_current(t, "new_session")
            clean = getattr(auto_update, "clean", None)
            if clean is not None:
                header = clean.header
                if self._last_header is not None:
                    prev = self._last_header
                    prev_id = (prev.bakaze, int(prev.kyoku), int(prev.honba),
                               int(prev.kyotaku), int(prev.oya),
                               tuple(prev.scores))
                    cur_id = (header.bakaze, int(header.kyoku),
                              int(header.honba), int(header.kyotaku),
                              int(header.oya), tuple(header.scores))
                    if prev_id != cur_id:
                        deltas = tuple(
                            int(a) - int(b)
                            for a, b in zip(header.scores, prev.scores))
                        hint = infer_single_ron(prev, header,
                                                self._riichi_actors)
                        self.settlements.append({
                            "t": round(t, 3),
                            "from": {
                                "bakaze": prev.bakaze,
                                "kyoku": int(prev.kyoku),
                                "honba": int(prev.honba),
                                "kyotaku": int(prev.kyotaku),
                                "oya": int(prev.oya),
                                "scores": list(prev.scores),
                            },
                            "to": {
                                "bakaze": header.bakaze,
                                "kyoku": int(header.kyoku),
                                "honba": int(header.honba),
                                "kyotaku": int(header.kyotaku),
                                "oya": int(header.oya),
                                "scores": list(header.scores),
                            },
                            "deltas": list(deltas),
                            "total_delta": sum(deltas),
                            "honba_delta": int(header.honba) - int(prev.honba),
                            "kyotaku_delta": int(header.kyotaku) - int(prev.kyotaku),
                            "outcome_hint": hint,
                        })
                self._last_header = header
                self._riichi_actors.clear()
                rec = {
                    "index": len(self.sessions) + 1,
                    "started_t": round(t, 3),
                    "start_kind": "late" if bool(getattr(
                        clean, "late", False)) else "clean",
                    "ended_t": None,
                    "end_reason": None,
                    "header": self._header_dict(clean.header),
                    "events": [],
                    "committed_events": [],
                    "structure_hints": [],
                    "actions": [],
                    "blocked": [],
                }
                self.sessions.append(rec)
                self._current = rec

        rec = self._current
        rtu = getattr(auto_update, "runtime_update", None)
        if rec is not None and rtu is not None:
            sig = getattr(rtu, "signals", None)
            if sig is not None:
                for ev in list(getattr(sig, "own_events", []) or []) + \
                        list(getattr(sig, "river_events", []) or []):
                    rec["events"].append({
                        "t": round(float(ev.t), 3), "kind": ev.kind,
                        "actor": ev.actor, "pai": ev.pai,
                        "tsumogiri": ev.tsumogiri, "source": ev.source,
                    })
            for hint in list(getattr(rtu, "opp_hints", []) or []):
                rec["structure_hints"].append({
                    "t": round(float(hint.t), 3), "kind": hint.kind,
                    "seat": hint.seat, "tsumogiri": hint.tsumogiri,
                    "conf": round(float(hint.conf), 3),
                    "evidence": hint.evidence,
                })
            session = getattr(rtu, "session", None)
            if session is not None:
                committed = list(getattr(session, "committed_events", []) or [])
                if not committed:
                    committed = list(getattr(session, "events", []) or [])
                accepted_riichi = False
                for ev in committed:
                    kind = getattr(ev, "kind", None)
                    actor = getattr(ev, "actor", None)
                    if kind == "reach_accepted" and actor is not None:
                        accepted_riichi = True
                        self._riichi_actors.add(int(actor))
                    item = {
                        "t": round(float(getattr(ev, "t", t)), 3),
                        "kind": kind,
                        "actor": actor,
                        "pai": getattr(ev, "pai", None),
                        "tsumogiri": getattr(ev, "tsumogiri", None),
                        "target": getattr(ev, "target", None),
                        "consumed": list(getattr(ev, "consumed", ()) or ()),
                        "dora_marker": getattr(ev, "dora_marker", None),
                        "sideways": bool(getattr(ev, "sideways", False)),
                        "source": getattr(ev, "source", None),
                    }
                    rec["committed_events"].append(item)
                if not accepted_riichi:
                    # 兼容不生成展开事件的历史/测试数据。
                    for ev in committed:
                        if (getattr(ev, "kind", None) == "dahai"
                                and getattr(ev, "sideways", False)
                                and getattr(ev, "actor", None) is not None):
                            self._riichi_actors.add(int(ev.actor))
                for action in list(getattr(session, "actions", []) or []):
                    item = _compact_action(action)
                    item["t"] = round(t, 3)
                    rec["actions"].append(item)

        if blocked:
            if rec is not None:
                issues = []
                if rtu is not None:
                    sess = getattr(rtu, "session", None)
                    for issue in list(getattr(sess, "blocking_issues", []) or []):
                        issues.append({
                            "kind": getattr(issue, "kind", None),
                            "actor": getattr(issue, "actor", None),
                            "t": getattr(issue, "t", None),
                            "message": getattr(issue, "message", str(issue)),
                        })
                rec["blocked"].append({
                    "t": round(t, 3), "note": note, "issues": issues,
                })
            self._close_current(t, note or "blocked")
        elif not getattr(auto_update, "active", True) and "本局结束" in note:
            self._close_current(t, note)
        elif note == "detected new round":
            # started=True 分支已经关闭旧会话并开启新会话；这里只更新前一条
            # 记录的结束原因是哪一类，不影响当前新会话。
            if len(self.sessions) >= 2:
                prev = self.sessions[-2]
                if prev.get("end_reason") == "new_session":
                    prev["end_reason"] = "detected_new_round"

    def to_dict(self, *, frames: int | None = None) -> dict[str, Any]:
        return {
            "frames": int(self.frames if frames is None else frames),
            "timing": self.timing_summary(),
            "session_count": len(self.sessions),
            "settlement_count": len(self.settlements),
            "action_count": sum(len(s["actions"]) for s in self.sessions),
            "blocked_count": sum(len(s["blocked"]) for s in self.sessions),
            "sessions": self.sessions,
            "settlements": self.settlements,
        }

    def summary_lines(self) -> list[str]:
        lines = [f"帧数 {self.frames}，Session {len(self.sessions)} 个"]
        ts = self.timing_summary()
        if ts:
            lines.append(
                f"处理耗时：均值 {ts['mean_ms']}ms / P50 {ts['p50_ms']}ms / "
                f"P95 {ts['p95_ms']}ms / 最大 {ts['max_ms']}ms")
        for s in self.sessions:
            h = s["header"]
            end = s.get("end_reason") or "仍在运行"
            lines.append(
                f"  #{s['index']} {h['bakaze']}{h['kyoku']}局 "
                f"亲={h['oya']} 分数={h['scores']} "
                f"事件 {len(s['events'])} 动作 {len(s['actions'])} "
                f"阻塞 {len(s['blocked'])} 结束={end}")
            for action in s["actions"]:
                lines.append(
                    f"      t={action['t']:.2f} {action['type']} "
                    f"pai={action.get('pai')} actor={action.get('actor')}")
            for b in s["blocked"]:
                lines.append(f"      t={b['t']:.2f} 阻塞：{b['note']}")
        for s in self.settlements:
            lines.append(
                f"  结算 {s['from']['bakaze']}{s['from']['kyoku']}局 → "
                f"{s['to']['bakaze']}{s['to']['kyoku']}局："
                f"分数变化={s['deltas']} 合计={s['total_delta']} "
                f"本场+{s['honba_delta']} 供托+{s['kyotaku_delta']}")
            hint = s.get("outcome_hint")
            if hint:
                lines.append(
                    f"      疑似荣和：actor {hint['winner']} ← "
                    f"actor {hint['loser']}（立直者 {hint['riichi_actors']}）")
        return lines
