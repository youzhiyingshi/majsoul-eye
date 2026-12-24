"""scripts/mortal_replay.py —— 校验并回放一份 mjai 日志给本地 Mortal。

示例：
    python scripts\\mjai_export.py --session tests\\fixtures\\golden_round.json --out out\\golden.jsonl
    python scripts\\mortal_replay.py --mjai out\\golden.jsonl
    python scripts\\mortal_replay.py --mjai out\\golden.jsonl --mortal C:\\tools\\mortal.exe --player 0
    python scripts\\mortal_replay.py --session tests\\fixtures\\golden_round.json --mortal C:\\tools\\mortal.exe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.mortal import MortalError, run_batch  # noqa: E402
from majsoul_eye.protocol import (  # noqa: E402
    MjaiExporter,
    ProtocolError,
    load_session,
    validate_mjai_sequence,
)
from majsoul_eye.protocol.mjai import mjai_jsonl, read_mjai_jsonl  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="把 mjai 日志喂给本地 Mortal 并打印动作")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mjai", help="已有 mjai JSONL 文件")
    src.add_argument("--session", help="内部会话 JSON，先转成 mjai")
    ap.add_argument("--out", default=None, help="校验/转换后的 mjai 写出路径")
    ap.add_argument("--mortal", default=None, help="Mortal 可执行文件或包装脚本路径")
    ap.add_argument("--local-mortal", action="store_true",
                    help="使用项目 .vendor 里的本地 Mortal（等价于 scripts\\mortal_local.cmd）")
    ap.add_argument("--player", type=int, default=0, choices=range(4),
                    help="传给 Mortal 的视角 player id（默认 0=自家）")
    ap.add_argument("--mortal-arg", action="append", default=[],
                    help="追加给 Mortal 的参数，可重复")
    ap.add_argument("--actions-out", default=None, help="动作 JSONL 写出路径")
    ap.add_argument("--timeout", type=float, default=60.0, help="整段回放超时秒数")
    args = ap.parse_args()

    try:
        if args.mjai:
            mjai = read_mjai_jsonl(args.mjai)
        else:
            header, events = load_session(args.session)
            mjai = MjaiExporter(header).build(events)
            validate_mjai_sequence(mjai)
    except (OSError, ProtocolError, KeyError, ValueError) as exc:
        print(f"[协议错误] {exc}", file=sys.stderr)
        return 2

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(mjai_jsonl(mjai), encoding="utf-8")

    counts: dict[str, int] = {}
    for ev in mjai:
        counts[ev["type"]] = counts.get(ev["type"], 0) + 1
    summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"mjai 校验通过：{len(mjai)} 条  {summary}")

    if args.local_mortal and args.mortal:
        print("--local-mortal 与 --mortal 二选一", file=sys.stderr)
        return 2
    mortal_path = args.mortal
    if args.local_mortal:
        mortal_path = str(REPO / "scripts" / "mortal_local.cmd")
    if not mortal_path:
        print("没有指定 --mortal，完成协议校验。")
        return 0

    command = [mortal_path, str(args.player), *args.mortal_arg]
    try:
        actions, stderr, code = run_batch(command, mjai, timeout=args.timeout)
    except MortalError as exc:
        print(f"[Mortal 错误] {exc}", file=sys.stderr)
        return 3

    for i, action in enumerate(actions, 1):
        print(f"[{i:03d}] {json.dumps(action, ensure_ascii=False)}")
    if stderr.strip():
        print("--- Mortal stderr ---")
        print(stderr.rstrip())
    if args.actions_out:
        out = Path(args.actions_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n"
                               for a in actions), encoding="utf-8")
        print(f"动作 → {out}")
    if code != 0:
        print(f"[Mortal 错误] 退出码 {code}", file=sys.stderr)
        return 3
    print(f"完成：收到 {len(actions)} 条 Mortal 动作。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
