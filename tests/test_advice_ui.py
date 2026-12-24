"""t28 · 建议文本与 HUD 展示状态。"""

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
    print("t28 · 建议展示")
    print("=" * 72)

    from majsoul_eye.protocol import RoundHeader
    from majsoul_eye.ui.advice import (
        AdvicePresenter, action_detail, action_headline)

    check("打牌摸切文案",
          lambda: action_headline({"type": "dahai", "pai": "6m",
                                   "tsumogiri": True}) == "打 6m（摸切）")
    check("打牌手切文案",
          lambda: action_headline({"type": "dahai", "pai": "9p",
                                   "tsumogiri": False}) == "打 9p（手切）")
    check("副露/立直/和牌文案",
          lambda: action_headline({"type": "pon", "pai": "P"}) == "碰 P"
          and action_headline({"type": "chi", "pai": "3s"}) == "吃 3s"
          and action_headline({"type": "reach"}) == "立直"
          and action_headline({"type": "hora"}) == "和牌")
    check("详情带向听和推理耗时",
          lambda: action_detail({"type": "dahai", "pai": "6m",
                                 "meta": {"shanten": 1,
                                          "eval_time_ns": 150_000_000}})
          == "向听 1 · 推理 150 ms")

    base = ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F")
    header = RoundHeader(kyoku=1, tehais=(base,) + (("?",) * 13,) * 3)
    header2 = RoundHeader(
        kyoku=2, scores=(35000, 15000, 25000, 25000),
        tehais=(base,) + (("?",) * 13,) * 3)

    def update(**kw):
        defaults = dict(started=False, active=True, blocked=False,
                        clean=None, advice=None, runtime_update=None, note="")
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    p = AdvicePresenter(history_size=2)
    check("初始显示等待发牌", lambda: p.state().headline == "等待干净发牌帧")
    s1 = p.update(update(started=True, clean=SimpleNamespace(header=header)))
    check("开局显示局名与亲家",
          lambda: "东1局" in p.state().title and "亲家" in p.state().detail)
    s2 = p.update(update(advice={"type": "dahai", "pai": "6m",
                                 "tsumogiri": False,
                                 "meta": {"shanten": 1}}), t=3.0)
    check("建议更新主文案和语气",
          lambda: p.state().headline == "打 6m（手切）"
          and p.state().tone == "good"
          and "t=3.0s 打 6m（手切）" in p.state().history)
    p.update(update(advice={"type": "pon", "pai": "E"}), t=5.0)
    p.update(update(advice={"type": "reach"}), t=6.0)
    check("历史只保留最近 N 条",
          lambda: len(p.state().history) == 2
          and "碰 E" in p.state().history[0])
    stale_rtu = SimpleNamespace(session=SimpleNamespace(
        events=[SimpleNamespace(kind="dahai", actor=0)],
        actions=[], advice=None))
    p.update(update(runtime_update=stale_rtu,
                    advice=None), t=6.5)
    check("出现新事件但无新建议时清掉过期建议",
          lambda: p.state().headline == "等待 Mortal 建议…"
          and "局面已变化" in p.state().detail
          and "立直" not in p.state().headline)
    s3 = p.update(update(active=False, blocked=True,
                         note="融合出现阻塞问题"), t=7.0)
    check("阻塞后 HUD 显示暂停且不保留旧建议",
          lambda: "暂停" in p.state().title
          and p.state().tone == "danger"
          and "阻塞" in p.state().detail)
    p.update(update(started=True, clean=SimpleNamespace(header=header)))
    check("新局开始清空建议与历史",
          lambda: len(p.state().history) == 0
          and "等待" in p.state().headline)
    p.update(update(started=True, clean=SimpleNamespace(header=header2)))
    check("新局开始时 HUD 显示上一局分数结算",
          lambda: p.state().headline == "上一局分数结算"
          and "+10000" in p.state().detail
          and "-10000" in p.state().detail
          and "疑似荣和" in p.state().detail
          and "东2局" in p.state().title)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
