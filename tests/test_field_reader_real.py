"""t40 · 真实局头帧：场风不能被 OCR 漏掉。"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    print("=" * 72)
    print("t40 · 真实局头场况 OCR")
    print("=" * 72)
    fixture = ROOT / "tests" / "fixtures" / "real_clean_225.png"
    if not fixture.exists():
        print("  SKIP  缺少真实局头夹具")
        return 0
    from majsoul_eye.vision.field_reader import FieldReader

    obs = FieldReader().read(Image.open(fixture).convert("RGB"))
    checks = [
        ("场风读出东", obs.bakaze == "E"),
        ("局数/本场/供托", (obs.kyoku, obs.honba, obs.kyotaku) == (3, 1, 1)),
        ("亲家（真实局头自家庄）", obs.oya == 0),
        ("四家分数",
         obs.scores == (28100, 23700, 23500, 23700)),
        ("开局余牌数为 69", obs.remaining == 69),
        ("没有缺字段", obs.missing() == []),
    ]
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print("=" * 72)
    if all(ok for _, ok in checks):
        print("全部通过")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
