"""t37 · 桌面启动入口与环境自检日志行。"""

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
    print("t37 · 桌面启动入口")
    print("=" * 72)

    from scripts.check_setup import summarize
    from scripts.run_advisor import _self_check_lines

    check("自检汇总只把 FAIL 计为失败",
          lambda: summarize([("PASS", "a"), ("WARN", "b"), ("FAIL", "c")])
          == (1, "结果：2 项通过/警告，1 项失败"))
    check("自检汇总没有 FAIL 时失败数为 0",
          lambda: summarize([("PASS", "a"), ("WARN", "b")])[0] == 0)
    check("空结果汇总",
          lambda: summarize([]) == (0, "结果：0 项通过/警告，0 项失败"))

    lines = _self_check_lines(
        [("PASS", "牌面模型可加载"), ("WARN", "未找到雀魂窗口"),
         ("FAIL", "Mortal 握手失败")],
        "结果：2 项通过/警告，1 项失败")
    check("自检结果映射为日志文案与颜色",
          lambda: [line.text for line in lines] == [
              "环境自检", "[PASS] 牌面模型可加载",
              "[WARN] 未找到雀魂窗口", "[FAIL] Mortal 握手失败",
              "结果：2 项通过/警告，1 项失败"]
          and [line.tone for line in lines] == [
              "info", "good", "warning", "danger", "muted"])
    check("自检日志时间统一为 0",
          lambda: all(line.t == 0.0 for line in lines))

    launcher = ROOT / "启动雀魂眼.pyw"
    source = launcher.read_text(encoding="utf-8") if launcher.exists() else ""
    check("桌面启动入口存在、语法有效且带 --self-check",
          lambda: bool(source)
          and "--self-check" in source
          and ".venv" in source
          and bool(compile(source, str(launcher), "exec")))

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
