"""t12 · Mortal 子进程客户端与整段回放回归。"""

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
    print("t12 · Mortal 子进程客户端")
    print("=" * 72)

    from majsoul_eye.mortal import MortalProcess, MortalTimeout, run_batch
    from majsoul_eye.protocol import events_to_mjai, load_session

    fake = ROOT / "tests" / "fake_mortal.py"
    argv = [sys.executable, str(fake), "0"]
    header, events = load_session(ROOT / "tests" / "fixtures" / "golden_round.json")
    mjai = events_to_mjai(header, events)

    def batch() -> tuple:
        actions, _err, code = run_batch(argv, mjai, timeout=15)
        return actions, code

    actions, code = batch()
    check("整段回放退出码为 0", lambda: code == 0)
    check("整段回放收到 5 条动作（3 次 pass + 2 次自家摸切）",
          lambda: len(actions) == 5)
    check("first 动作是自家第一摸的摸切建议",
          lambda: actions[0] == {"type": "dahai", "actor": 0,
                                 "pai": "6s", "tsumogiri": True})
    check("对家打牌后动作是 none",
          lambda: actions[1] == {"type": "none"})
    check("最后一条是对自家第二摸的处理",
          lambda: actions[-1] == {"type": "dahai", "actor": 0,
                                  "pai": "7p", "tsumogiri": True})

    def persistent() -> bool:
        with MortalProcess(argv, startup_timeout=0.1) as proc:
            proc.send_many(mjai[:2])
            act = proc.ask([{"type": "tsumo", "actor": 0, "pai": "6s"}],
                           timeout=5.0)
            return act == {"type": "dahai", "actor": 0, "pai": "6s",
                           "tsumogiri": True}

    check("常驻进程可 send/ask 并返回动作", persistent)

    def timeout() -> bool:
        with MortalProcess(argv, startup_timeout=0.1) as proc:
            proc.send_many(mjai[:2])
            try:
                proc.read_action(timeout=0.15)
            except MortalTimeout:
                return True
            return False

    check("没有动作时 read_action 超时", timeout)

    def startup_error() -> bool:
        try:
            MortalProcess([sys.executable, "-c", "import sys; sys.exit(7)"],
                          startup_timeout=2.0)
        except Exception as exc:
            return "code=7" in str(exc)
        return False

    check("进程启动即退出时报告退出码", startup_error)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
