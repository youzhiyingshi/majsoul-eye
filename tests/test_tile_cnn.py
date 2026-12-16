"""验收脚本 t10 —— 牌面 CNN 在真实牌河槽位上的回归。

    python tests/test_tile_cnn.py
"""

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
    print("t10 · 牌面 CNN 真实牌河回归")
    print("=" * 72)

    model_path = ROOT / "models" / "tile_cls.pt"
    if not model_path.exists():
        print("  SKIP  models/tile_cls.pt 不存在")
        return 0

    from PIL import Image

    from majsoul_eye.vision import river_grid as RG
    from majsoul_eye.vision import tile_cls

    model, labels, _size = tile_cls.load_model(model_path)

    def classify(im):
        return tile_cls.predict(im, model, labels, topk=3)

    shot = ROOT / "out" / "shot14.png"
    if not shot.exists():
        print("  SKIP  out/shot14.png 不存在")
        return 0
    img = Image.open(shot).convert("RGB")
    grids = {}
    for seat in RG.SEATS:
        _canvas, slots = RG.read_river_slots(img, seat, None, 3, classify)
        grids[seat] = {s.order: s for s in slots}

    expected = [
        ("self", 1, "1p"),
        ("self", 2, "1m"),
        ("self", 12, "P"),
        ("top", 0, "S"),
        ("top", 13, "4m"),
        ("right", 2, "4s"),
        ("right", 14, "7p"),
    ]
    for seat, order, label in expected:
        s = grids[seat][order]
        check(f"{seat} #{order:02d} 应为 {label}",
              lambda s=s, label=label: s.label == label and f"{s.label} {s.score:.2f}")

    print("=" * 72)
    if _failures:
        print("FAIL：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
