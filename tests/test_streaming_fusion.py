"""t19 · 流式融合的稳定前缀与阻塞判定。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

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
    print("t19 · 流式融合")
    print("=" * 72)

    from majsoul_eye.protocol import Event
    from majsoul_eye.state.streaming_fusion import StreamingFuser

    f = StreamingFuser(tolerance=0.6, hold_sec=1.2)
    # 别家结构弃牌先到，牌河牌名晚 0.2 秒到；两者都还在容差内。
    f.add_opp([Event("dahai", actor=1, t=1.0, pai="?", tsumogiri=True)])
    f.add_river([Event("dahai", actor=1, t=1.2, pai="9m", conf=0.95)])

    u1 = f.advance(1.8)
    check("稳定窗口未到时不提交", lambda: u1.events == [])
    check("窗口未到时也不误报阻塞", lambda: u1.blocking_issues == [])
    u2 = f.advance(2.5)
    check("窗口到后提交带牌名的别家打牌",
          lambda: len(u2.events) == 1 and u2.events[0].pai == "9m"
          and u2.events[0].actor == 1 and u2.events[0].tsumogiri is True)
    check("配对完成后没有阻塞", lambda: u2.blocking_issues == [])
    u3 = f.advance(3.0)
    check("重复 advance 不重复提交事件", lambda: u3.events == [])

    # 同一条流里没有牌河补名的结构事件：到达稳定窗口后成为阻塞问题。
    f2 = StreamingFuser(tolerance=0.5, hold_sec=1.0)
    f2.add_opp([Event("dahai", actor=2, t=5.0, pai="?", tsumogiri=False)])
    early = f2.advance(5.8)
    check("缺牌名但在容差窗口内先不阻塞",
          lambda: early.events == [] and early.blocking_issues == [])
    late = f2.advance(7.0)
    check("窗口过后缺牌名提交为阻塞事件",
          lambda: len(late.events) == 1 and late.events[0].pai == "?"
          and any(i.kind == "opponent_discard_without_tile"
                  for i in late.blocking_issues))

    # flush 把剩余事件全部提交
    f3 = StreamingFuser(tolerance=0.5)
    f3.add_own([Event("tsumo", actor=0, t=30.0, pai="6s", conf=0.98)])
    before = f3.advance(30.2)
    after = f3.flush()
    check("flush 前仍在缓冲", lambda: before.events == [])
    check("flush 提交剩余稳定事件",
          lambda: len(after.events) == 1 and after.events[0].kind == "tsumo")

    # 自家牌河先到、手牌事件被动画遮挡晚到：hold 之后仍留 grace，不提前阻塞。
    f4 = StreamingFuser(tolerance=1.0, hold_sec=2.0,
                        self_tolerance=3.0, eager=False)
    f4.add_river([Event("dahai", actor=0, t=1.0, pai="E", conf=0.9)])
    held = f4.advance(3.4)   # safe=1.4 > 1.0，原本会阻塞
    check("自家缺摸切判定在 grace 内暂不阻塞",
          lambda: held.blocking_issues == [] and held.events == [])
    f4.add_own([Event("dahai", actor=0, t=3.0, pai="E",
                      tsumogiri=False, conf=0.8)])
    paired = f4.advance(3.5)  # safe=1.5
    check("grace 内手牌事件到达后配对并采用牌河时间",
          lambda: len(paired.events) == 1
          and abs(paired.events[0].t - 1.0) < 1e-6
          and paired.events[0].tsumogiri is False
          and paired.blocking_issues == [])
    f5 = StreamingFuser(tolerance=1.0, hold_sec=2.0,
                        self_tolerance=3.0, eager=False)
    f5.add_river([Event("dahai", actor=0, t=1.0, pai="E", conf=0.9)])
    late_block = f5.advance(4.6)  # 1.0 + 2.0 + 1.5 之后才阻塞
    check("grace 过期后仍未配对则按阻塞处理",
          lambda: any(i.kind == "self_discard_missing_tsumogiri"
                      for i in late_block.blocking_issues))

    f6 = StreamingFuser(eager=True, self_tolerance=3)
    f6.add_own([Event("dahai", actor=0, t=1, pai="8s", tsumogiri=False)])
    check("自家手牌先变时等待立直动画结束", lambda: not f6.advance(3.1).events)
    f6.add_river([Event("dahai", actor=0, t=2.87, pai="8s", sideways=True)])
    out = f6.advance(3.43)
    check("迟到的自家横牌仅提交一次并保留立直",
          lambda: len(out.events) == 1 and out.events[0].sideways and not f6.flush().events)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
