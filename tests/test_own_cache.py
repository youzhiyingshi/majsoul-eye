"""t36 · 自家手牌区域指纹缓存。"""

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
    print("t36 · 自家手牌缓存")
    print("=" * 72)
    a = ROOT / "out" / "shot12.png"
    b = ROOT / "out" / "shot13.png"
    if not (a.exists() and b.exists()):
        print("  SKIP  缺少 out/shot12.png / out/shot13.png")
        return 0
    from majsoul_eye.state.frame_stream import FrameStream
    from majsoul_eye.vision import classifier
    from majsoul_eye.vision import own_hand

    clf = classifier.load_classifier()
    img1 = Image.open(a).convert("RGB")
    img2 = Image.open(b).convert("RGB")
    calls = []
    original = own_hand.read_own_hand

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    own_hand.read_own_hand = counted
    try:
        fs = FrameStream(classifier=clf)
        fs.process(img1, t=0.0, frame=0)
        first = len(calls)
        fs.process(img1, t=0.1, frame=1)
        second = len(calls)
        check("自家手牌区域未变化时跳过重识别",
              lambda: first == 1 and second == 1)
        fs.process(img2, t=0.2, frame=2)
        check("自家手牌区域变化时重新识别",
              lambda: len(calls) == first + 1)
    finally:
        own_hand.read_own_hand = original

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
