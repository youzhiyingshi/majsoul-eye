"""t17 · 真实本地 Mortal 的端到端回放（没有安装 .vendor 时跳过）。"""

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
    print("t17 · 本地 Mortal 真实回放")
    print("=" * 72)

    py312 = ROOT / ".vendor" / "python312" / "python.exe"
    model_dir = ROOT / ".vendor" / "mortal-akagi"
    launcher = ROOT / "scripts" / "mortal_local.cmd"
    if not (py312.exists() and (model_dir / "model.py").exists()):
        print("  SKIP  本地 Mortal 运行时未安装（先运行 scripts\\setup_mortal.ps1）")
        print("全部通过（跳过）")
        return 0

    from majsoul_eye.mortal import run_batch
    from majsoul_eye.protocol import MjaiExporter, load_session, validate_mjai_sequence

    header, events = load_session(ROOT / "tests" / "fixtures" / "non_tenpai_round.json")
    mjai = MjaiExporter(header).build(events)
    validate_mjai_sequence(mjai)

    actions, stderr, code = run_batch([str(launcher), "0"], mjai, timeout=300)
    check("本地 Mortal 进程退出码为 0", lambda: code == 0)
    check("本地 Mortal 至少返回一条自家动作",
          lambda: len(actions) >= 1 and actions[0].get("actor") == 0)
    check("动作类型是协议内的合法动作",
          lambda: actions[0].get("type") in
          ("dahai", "reach", "pon", "chi", "kan", "hora", "ryukyoku", "none"))
    check("权重选择信息写到 stderr",
          lambda: "使用权重" in stderr or "mortal" in stderr.lower())
    if actions:
        first = actions[0]
        print(f"        首条动作：{first.get('type')} "
              f"pai={first.get('pai')} meta_keys={sorted((first.get('meta') or {}).keys())}")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
