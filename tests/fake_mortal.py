"""供测试使用的极简 mjai 进程，行为类似一个只会摸切的 Mortal。

它不是麻将 AI，只按 mjai 行协议响应，用来验证客户端、回放脚本和事件序列。
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    player = int(sys.argv[1])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        event = json.loads(line)
        kind = event.get("type")
        actor = event.get("actor")
        out = None
        if kind == "tsumo" and actor == player:
            out = {"type": "dahai", "actor": player,
                   "pai": event["pai"], "tsumogiri": True}
        elif kind == "dahai" and actor != player:
            out = {"type": "none"}
        if out is not None:
            print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
