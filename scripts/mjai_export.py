"""scripts/mjai_export.py —— 内部会话 JSON → mjai JSONL。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.protocol import (  # noqa: E402
    MjaiExporter,
    ProtocolError,
    load_session,
    validate_mjai_sequence,
)
from majsoul_eye.protocol.mjai import mjai_jsonl  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="内部事件会话 → Mortal 可消费的 mjai JSONL")
    ap.add_argument("--session", required=True, help="含 round/events 的内部会话 JSON")
    ap.add_argument("--out", default=None, help="输出的 .jsonl 路径")
    args = ap.parse_args()

    try:
        header, events = load_session(args.session)
        mjai = MjaiExporter(header).build(events)
        validate_mjai_sequence(mjai)
    except (OSError, ProtocolError, KeyError, ValueError) as exc:
        print(f"[协议错误] {exc}", file=sys.stderr)
        return 2

    text = mjai_jsonl(mjai)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"协议校验通过：{len(mjai)} 条 → {out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
