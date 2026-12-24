"""scripts/field_reader.py —— 读取一张对局截图的场况信息。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision.field_reader import FieldReader  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="读取场风/局数/本场/供托/亲家/分数/宝牌")
    ap.add_argument("--img", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    src = Path(args.img)
    if not src.is_absolute():
        src = REPO / src
    img = Image.open(src).convert("RGB")
    obs = FieldReader().read(img)
    print(f"场风={obs.bakaze} 局数={obs.kyoku} 本场={obs.honba} 供托={obs.kyotaku}")
    print(f"亲家 actor={obs.oya} 分数={obs.scores} 宝牌指示牌={obs.dora_marker}")
    for issue in obs.issues:
        print(f"[注意] {issue}")
    if args.json:
        d = asdict(obs)
        print(json.dumps(d, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
