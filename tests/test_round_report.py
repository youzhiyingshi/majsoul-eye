"""t27 · 整局验证报告的状态汇总。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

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


def main() -> int:
    print("=" * 72)
    print("t27 · 验证报告")
    print("=" * 72)

    from majsoul_eye.protocol import Event, RoundHeader
    from majsoul_eye.reporting import RoundReport, infer_single_ron

    h1 = RoundHeader(dora_marker="1s",
                     tehais=(("1m", "2m", "3m", "4p", "5p", "6p", "7s",
                              "8s", "9s", "E", "E", "F", "F"),) + (("?",) * 13,) * 3)
    h2 = RoundHeader(kyoku=2, oya=1, dora_marker="2s",
                     scores=(35000, 15000, 25000, 25000),
                     tehais=h1.tehais)
    ev = Event("tsumo", actor=0, t=1.0, pai="6s")

    def auto(started=False, blocked=False, clean=None, signals=None,
             actions=None, note=""):
        return SimpleNamespace(
            started=started, blocked=blocked, clean=clean, note=note,
            advice=actions[-1] if actions else None,
            runtime_update=SimpleNamespace(
                signals=SimpleNamespace(own_events=signals or [],
                                        river_events=[]),
                opp_hints=[], session=SimpleNamespace(
                    actions=actions or [], blocked=blocked,
                    advice=actions[-1] if actions else None)))

    r = RoundReport()
    r.record(0.1, auto(started=True, clean=SimpleNamespace(header=h1)))
    act = {"type": "dahai", "actor": 0, "pai": "6s",
           "meta": {"shanten": 1, "eval_time_ns": 1000, "q_values": [1, 2]}}
    r.record(1.0, auto(signals=[ev], actions=[act]))
    r.record(10.0, auto(started=True, clean=SimpleNamespace(header=h2),
                        note="detected new round"))
    r.record(11.0, auto(blocked=True, note="副露阻塞"))
    check("开局与换局共生成两个 Session", lambda: len(r.sessions) == 2)
    check("旧 Session 因自动换局结束",
          lambda: r.sessions[0]["end_reason"] == "detected_new_round"
          and r.sessions[1]["blocked"][0]["note"] == "副露阻塞")
    check("记录事件、动作并压缩 meta",
          lambda: len(r.sessions[0]["events"]) == 1
          and r.sessions[0]["actions"][0]["pai"] == "6s"
          and "q_values" not in r.sessions[0]["actions"][0]["meta"])
    check("新 Session 的局头正确",
          lambda: r.sessions[1]["header"]["kyoku"] == 2
          and r.sessions[1]["header"]["oya"] == 1)
    check("摘要计数正确",
          lambda: r.to_dict()["session_count"] == 2
          and r.to_dict()["action_count"] == 1
          and r.to_dict()["blocked_count"] == 1
          and r.to_dict()["settlement_count"] == 1)
    check("相邻局头生成分数结算",
          lambda: r.settlements[0]["deltas"] == [10000, -10000, 0, 0]
          and r.settlements[0]["total_delta"] == 0)
    check("一正一负的单人荣和模式给出疑似赢家/放铳者",
          lambda: r.settlements[0]["outcome_hint"]["kind"] == "ron"
          and r.settlements[0]["outcome_hint"]["winner"] == 0
          and r.settlements[0]["outcome_hint"]["loser"] == 1)
    for ms in (100.0, 200.0, 300.0):
        r.add_timing(ms)
    ts = r.timing_summary()
    check("处理耗时统计包含均值、P50、P95 和最大值",
          lambda: ts["count"] == 3 and ts["mean_ms"] == 200.0
          and ts["p50_ms"] == 200.0 and ts["p95_ms"] == 300.0
          and ts["max_ms"] == 300.0)

    # 有立直棒和供托时，调整后的分数仍应满足单人荣和恒等式。
    prev_h = RoundHeader(dora_marker="1s", kyotaku=1,
                         scores=(25000, 25000, 25000, 25000),
                         tehais=h1.tehais)
    next_h = RoundHeader(dora_marker="1s", kyoku=2, kyotaku=0,
                         scores=(35000, 17000, 24000, 25000),
                         tehais=h1.tehais)
    check("带立直/供托的单人荣和推断",
          lambda: infer_single_ron(prev_h, next_h, {2}) is not None
          and infer_single_ron(prev_h, next_h, {2})["winner"] == 0
          and infer_single_ron(prev_h, next_h, {2})["loser"] == 1)
    tsumo_like = RoundHeader(dora_marker="1s", kyoku=2, kyotaku=0,
                             scores=(35000, 24000, 24000, 24000),
                             tehais=h1.tehais)
    check("自摸样式的分数变化不会被误判为荣和",
          lambda: infer_single_ron(prev_h, tsumo_like, set()) is None)

    # RoundReport 从 SessionUpdate.events 的横置弃牌中收集立直者。
    report2 = RoundReport()
    def started_obj(header):
        return SimpleNamespace(
            started=True, blocked=False, note="", advice=None,
            clean=SimpleNamespace(header=header),
            runtime_update=SimpleNamespace(
                signals=SimpleNamespace(own_events=[], river_events=[]),
                opp_hints=[],
                session=SimpleNamespace(events=[], actions=[], advice=None,
                                        blocked=False)))
    def riichi_event():
        return SimpleNamespace(
            started=False, blocked=False, note="", advice=None, clean=None,
            runtime_update=SimpleNamespace(
                signals=SimpleNamespace(own_events=[], river_events=[]),
                opp_hints=[],
                session=SimpleNamespace(
                    events=[SimpleNamespace(kind="dahai", actor=2,
                                            sideways=True)],
                    actions=[], advice=None, blocked=False)))
    report2.record(0.0, started_obj(prev_h))
    report2.record(1.0, riichi_event())
    report2.record(2.0, started_obj(next_h))
    check("RoundReport 会汇总横置弃牌并推断出赢家",
          lambda: report2.settlements[0]["outcome_hint"]["winner"] == 0
          and report2.settlements[0]["outcome_hint"]["riichi_actors"] == [2])

    # 最终提交事件（含暗杠/宝牌等直通事件）和阻塞明细也要进入报告。
    report3 = RoundReport()
    report3.record(0.0, started_obj(prev_h))
    committed = [
        SimpleNamespace(kind="ankan", actor=3, pai="W", t=1.0,
                        tsumogiri=None, target=None, dora_marker=None,
                        sideways=False, source="meld_reader"),
        SimpleNamespace(kind="dora", actor=None, pai=None, t=1.01,
                        tsumogiri=None, target=None, dora_marker="5s",
                        sideways=False, source="dora_reader"),
    ]
    issue = SimpleNamespace(kind="opponent_discard_missing_category",
                            actor=1, t=2.0, message="缺摸切判定")
    blocked_update = SimpleNamespace(
        started=False, blocked=True, note="融合阻塞", clean=None, advice=None,
        runtime_update=SimpleNamespace(
            signals=SimpleNamespace(own_events=[], river_events=[]),
            opp_hints=[],
            session=SimpleNamespace(events=[], committed_events=committed,
                                    actions=[], advice=None, blocked=True,
                                    blocking_issues=[issue])))
    report3.record(2.0, blocked_update)
    check("报告记录实际提交的暗杠/宝牌事件",
          lambda: [e["kind"] for e in
                   report3.sessions[0]["committed_events"]] == ["ankan", "dora"]
          and report3.sessions[0]["committed_events"][1]["dora_marker"] == "5s")
    check("阻塞条目带具体问题明细",
          lambda: report3.sessions[0]["blocked"][0]["issues"][0]["kind"]
          == "opponent_discard_missing_category")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
