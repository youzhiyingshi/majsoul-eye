"""t36 · 局内日志：事件文案、日志状态机与日志窗口冒烟。"""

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
    print("t36 · 局内日志")
    print("=" * 72)

    from majsoul_eye.protocol import Event, RoundHeader
    from majsoul_eye.ui.event_log import (
        EventLogPresenter, LogLine, format_event, format_header)

    def ev(kind: str, **kw) -> Event:
        return Event(kind=kind, **kw)

    check("摸牌/打牌文案",
          lambda: format_event(ev("tsumo", actor=0, pai="6m"))[0]
          == "自家 摸 6m"
          and format_event(ev("dahai", actor=3, pai="9p", tsumogiri=True))[0]
          == "上家 打 9p（摸切）"
          and format_event(ev("dahai", actor=1, pai="1s", tsumogiri=False))[0]
          == "下家 打 1s（手切）")
    check("立直横置牌带语气",
          lambda: format_event(ev("dahai", actor=0, pai="4m",
                                  tsumogiri=False, sideways=True))
          == ("自家 打 4m（手切，横置）", "warning"))
    check("吃碰杠文案",
          lambda: format_event(ev("chi", actor=0, pai="3s",
                                  consumed=("4s", "5s"), target=3))[0]
          == "自家 吃 3s（4s 5s） ← 上家"
          and format_event(ev("pon", actor=0, pai="P",
                              consumed=("P", "P"), target=3))[0]
          == "自家 碰 P ← 上家"
          and format_event(ev("daiminkan", actor=1, pai="9m",
                              consumed=("9m",) * 3, target=0))[0]
          == "下家 明杠 9m ← 自家"
          and format_event(ev("ankan", actor=2, pai="W",
                              consumed=("W",) * 4))[0] == "对家 暗杠 W"
          and format_event(ev("kakan", actor=2, pai="W",
                              consumed=("W",) * 3))[0] == "对家 加杠 W")
    check("立直/宝牌/和牌/流局文案",
          lambda: format_event(ev("reach", actor=0))[0] == "自家 立直宣言"
          and format_event(ev("reach_accepted", actor=0))[0] == "自家 立直成立"
          and format_event(ev("dora", dora_marker="4p"))[0]
          == "新宝牌指示牌 4p"
          and format_event(ev("hora", actor=0, target=0))[0] == "自家 自摸"
          and format_event(ev("hora", actor=1, target=3))[0] == "下家 荣和 上家"
          and format_event(ev("ryukyoku"))[0] == "流局")
    check("日志行显示时间",
          lambda: LogLine(3.25, "自家 摸 6m").display() == "     3.2s  自家 摸 6m")

    base = ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F")
    header = RoundHeader(kyoku=1, oya=0, honba=2, kyotaku=1,
                         scores=(25000, 24000, 27000, 24000),
                         tehais=(base,) + (("?",) * 13,) * 3)
    text = format_header(header)
    check("开局场况文案",
          lambda: "东1局" in text and "亲家 自家" in text
          and "本场 2" in text and "供托 1" in text
          and "分数 25000/24000/27000/24000" in text)

    def update(**kw):
        defaults = dict(started=False, active=True, blocked=False, clean=None,
                        advice=None, runtime_update=None, note="")
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    def session_update(*events, advice=None, issues=(), blocked=False):
        return SimpleNamespace(events=list(events),
                               committed_events=list(events),
                               advice=advice, blocking_issues=list(issues),
                               blocked=blocked)

    def texts(lines) -> list[str]:
        return [line.text for line in lines]

    p = EventLogPresenter()
    clean = SimpleNamespace(
        header=header, late=False,
        own=SimpleNamespace(hand_tiles=list(base),
                            drawn=SimpleNamespace(label="6s")))
    lines = p.update(update(
        started=True,
        clean=clean,
        runtime_update=SimpleNamespace(session=session_update(
            ev("tsumo", actor=0, pai="6s", t=0.5)))), t=0.5)
    check("开局写场况、起手和同帧事件",
          lambda: texts(lines)[0].startswith("开局 东1局")
          and "起手 1m 2m 3m" in texts(lines)[1]
          and texts(lines)[1].endswith("摸 6s")
          and texts(lines)[2] == "自家 摸 6s"
          and lines[2].t == 0.5)

    lines = p.update(update(
        advice={"type": "dahai", "pai": "6m", "tsumogiri": False},
        runtime_update=SimpleNamespace(session=session_update(
            ev("dahai", actor=0, pai="6m", tsumogiri=False, t=1.0)))),
        t=1.0)
    check("打牌与 Mortal 建议都进日志",
          lambda: "自家 打 6m（手切）" in texts(lines)
          and "建议：打 6m（手切）" in texts(lines))

    issue = SimpleNamespace(kind="missing_pai", message="缺少牌名",
                            t=2.0)
    lines = p.update(update(
        active=False, blocked=True, note="融合出现阻塞问题（1 条）",
        runtime_update=SimpleNamespace(session=session_update(
            blocked=True, issues=[issue]))), t=2.0)
    check("阻塞写原因与明细",
          lambda: "本局暂停：融合出现阻塞问题（1 条）" in texts(lines)
          and "  · [missing_pai] 缺少牌名" in texts(lines))
    lines = p.update(update(active=False), t=2.5)
    check("阻塞后的等待帧不重复写结束",
          lambda: lines == [])

    p.update(update(started=True, clean=clean), t=4.0)
    lines = p.update(update(active=False, note="自家手牌区异常，本局结束"),
                     t=5.0)
    check("本局结束只写一次",
          lambda: texts(lines) == ["本局结束：自家手牌区异常，本局结束"]
          and p.update(update(active=False), t=5.5) == [])

    committed_only = p.update(update(runtime_update=SimpleNamespace(
        session=SimpleNamespace(
            events=[ev("dahai", actor=0, pai="1m", tsumogiri=True)],
            committed_events=[
                ev("reach", actor=0, t=6.0),
                ev("dahai", actor=0, pai="1m", tsumogiri=True, t=6.0),
                ev("reach_accepted", actor=0, t=6.0)]))), t=6.0)
    check("优先取已提交事件（含展开的立直事件）",
          lambda: texts(committed_only) == [
              "自家 立直宣言", "自家 打 1m（摸切）", "自家 立直成立"])

    def tk_smoke():
        try:
            from majsoul_eye.ui.overlay import _prepare_tcl_env
            _prepare_tcl_env()
            import tkinter as tk
            from majsoul_eye.ui.log_window import LogOverlay
            root = tk.Tk()
        except Exception as exc:
            return f"skip: {exc}"
        try:
            root.withdraw()
            win = LogOverlay(master=root, x=0, y=0, width=360, height=200)
            win.push(LogLine(1.5, "自家 打 6m（手切）", "neutral"))
            win.push(LogLine(2.0, "本局暂停：缺少牌名", "danger"))
            win._poll()
            root.update()
            content = win._text.get("1.0", "end-1c")
            ok = ("自家 打 6m（手切）" in content
                  and "本局暂停：缺少牌名" in content
                  and win._line_count == 2)
            win.clear()
            ok = ok and win._text.get("1.0", "end-1c") == ""
            return ok
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    check("日志窗口收发/清空冒烟", tk_smoke)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
