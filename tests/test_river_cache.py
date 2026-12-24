"""t35 · 牌河区域指纹缓存。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PIL import Image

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
        print(f"  PASS  {label}")


def main() -> int:
    print("=" * 72)
    print("t35 · 牌河缓存")
    print("=" * 72)
    src = ROOT / "out" / "shot12.png"
    if not src.exists():
        print("  SKIP  缺少 out/shot12.png")
        return 0
    import majsoul_eye.vision.river_grid as rg
    from majsoul_eye.vision import classifier

    clf = classifier.load_classifier()
    img = Image.open(src).convert("RGB")
    calls = []
    original = rg.read_river_slots

    def counted(*a, **k):
        calls.append(1)
        return original(*a, **k)

    rg.read_river_slots = counted
    try:
        cache = {}
        first = rg.read_river_grid(img, classifier=clf, cache=cache)
        check("首帧为四家牌河各读一次",
              lambda: len(calls) == 4)
        second = rg.read_river_grid(img, classifier=clf, previous=first,
                                    cache=cache)
        check("牌河区域未变化时复用槽位而不重新识别",
              lambda: len(calls) == 4)
        check("缓存前后牌河标签一致",
              lambda: all(
                  [s.label for s in first[seat]]
                  == [s.label for s in second[seat]]
                  for seat in rg.SEATS))
    finally:
        rg.read_river_slots = original
    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
