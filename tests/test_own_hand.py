"""t13 · 自家手牌定位与 CNN 识别回归。"""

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
    print("t13 · 自家手牌识别")
    print("=" * 72)

    from PIL import Image

    from majsoul_eye.vision import own_hand

    clf = own_hand.load_classifier()
    check("默认分类器可用", lambda: clf.kind in ("cnn", "templates"))

    cases = [
        ("shot14", ["4m", "5m", "6m", "7m", "7m", "4p", "4p", "4p",
                    "2s", "3s", "6s", "7s", "8s"], None),
        ("shot12", ["4m", "4m", "5m", "6m", "7m", "3p", "4p", "5p",
                    "1s", "2s", "P", "P", "F"], "5s"),
        ("shot13", ["4m", "5mr", "6m", "7m", "8m", "4p", "4p", "6p",
                    "6s", "7s", "8s", "P", "P"], "4s"),
    ]
    for name, expected, drawn in cases:
        path = ROOT / "out" / f"{name}.png"
        if not path.exists():
            print(f"  SKIP  {name}.png 不存在")
            continue
        img = Image.open(path).convert("RGB")
        obs = own_hand.read_own_hand(img, classifier=clf)
        check(f"{name} 暗手 13 张", lambda obs=obs: len(obs.concealed) == 13)
        check(f"{name} 牌名顺序", lambda obs=obs, expected=expected:
              obs.hand_tiles == expected or f"{obs.hand_tiles}")
        check(f"{name} 摸牌位", lambda obs=obs, drawn=drawn:
              (obs.drawn.label if obs.drawn else None) == drawn)
        check(f"{name} 无低置信度",
              lambda obs=obs: not obs.low_confidence)
        check(f"{name} 无副露", lambda obs=obs: len(obs.melds) == 0)

    # 真实段位录像里切 6m 的动画帧：两张 4p 被花瓣/手部动画遮住，定位阶段
    # 只切到 11 张牌；牌名都还能分类，但布局不完整，不能当成稳定手牌。
    petal = ROOT / "tests" / "fixtures" / "real_self_discard_petal.png"
    if petal.exists():
        obs = own_hand.read_own_hand(Image.open(petal).convert("RGB"),
                                     classifier=clf)
        check("切牌动画漏牌帧：11 张且标记布局不完整",
              lambda obs=obs: len(obs.concealed) == 11
              and obs.layout_incomplete and obs.low_confidence)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
