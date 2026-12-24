"""scripts/meld_snapshot.py —— 查看某一家当前副露区的识别快照。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision.meld_reader import read_meld_snapshot  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="副露区快照")
    ap.add_argument("--img", required=True)
    ap.add_argument("--seat", choices=("top", "left", "right"), required=True)
    ap.add_argument("--min-score", type=float, default=0.55)
    args = ap.parse_args()
    src = Path(args.img)
    if not src.is_absolute():
        src = REPO / src
    snap = read_meld_snapshot(Image.open(src).convert("RGB"), args.seat,
                              min_score=args.min_score)
    print(f"{args.seat}: 总牌块 {snap.total}，已知牌 {dict(snap.known_counts)}")
    for t in snap.tiles:
        print(f"  {t.box}  {t.label:3s}  score={t.score:.2f}  "
              f"{'已知' if t.known else '未知/牌背'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
