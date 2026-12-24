"""t38 · 连续失败后的运行时重置策略。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    print("=" * 72)
    print("t38 · 失败保护")
    print("=" * 72)
    from majsoul_eye.recovery import FailureGuard

    g = FailureGuard(max_errors=3)
    results = [g.failure(), g.failure(), g.failure()]
    ok = results == [False, False, True] and g.count == 0
    print(f"  {'PASS' if ok else 'FAIL'}  连续失败达到阈值才返回重置信号")
    g.failure()
    g.success()
    ok2 = g.count == 0 and g.failure() is False
    print(f"  {'PASS' if ok2 else 'FAIL'}  成功会清空连续失败计数")
    try:
        FailureGuard(max_errors=0)
        ok3 = False
    except ValueError:
        ok3 = True
    print(f"  {'PASS' if ok3 else 'FAIL'}  非法阈值被拒绝")
    print("=" * 72)
    if ok and ok2 and ok3:
        print("全部通过")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
