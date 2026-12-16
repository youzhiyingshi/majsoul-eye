"""验收脚本 t07 —— 切图与认牌。

    python tests\t07_tiles.py --stage a   # 只验"切得对不对"（不需要模板库）
    python tests\t07_tiles.py             # 验识别准确率（需要 templates/ 目录）

标准答案在 tests/ground_truth.json，对应 out/shot_blue.png。
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_PATH = ROOT / "out" / "shot_blue.png"
GT_PATH = ROOT / "tests" / "ground_truth.json"
_failures: list[str] = []

STAGE_A = False
if "--stage" in sys.argv:
    _i = sys.argv.index("--stage")
    STAGE_A = _i + 1 < len(sys.argv) and sys.argv[_i + 1].lower() == "a"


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


def _report() -> None:
    print("\n" + "-" * 72)
    if _failures:
        print(f"未通过 {len(_failures)} 项：")
        for f in _failures:
            print(f"  · {f}")
    else:
        print("全部通过")


def main() -> int:
    print("=" * 72)
    print(f"t07 · 切图与认牌验收{'（只验切图）' if STAGE_A else ''}")
    print("=" * 72)

    print("\n[0] 前置文件")
    if not (ROOT / "tiles.py").exists():
        print("  FAIL  tiles.py 不存在")
        print("\n  → 先读 lessons/L07_recognize.md")
        return 1
    print("  PASS  tiles.py 存在")
    if not IMG_PATH.exists():
        print(f"  FAIL  缺少 {IMG_PATH.name}（需要那张 1920x1080 的雀魂截图）")
        return 1
    print(f"  PASS  {IMG_PATH.name} 存在")

    import tiles  # noqa: E402
    from PIL import Image  # noqa: E402

    img = Image.open(IMG_PATH).convert("RGB")

    print("\n[1] 接口")
    for name in ("make_patch", "load_templates", "classify", "read_hand"):
        check(f"有 {name}", lambda n=name: callable(getattr(tiles, n, None)) or False)
    if _failures:
        _report()
        return 1

    patch_size = tuple(getattr(tiles, "PATCH_SIZE", ()))
    check(
        "PATCH_SIZE 是 (48, 64)",
        lambda: (patch_size == (48, 64), str(patch_size))[0],
    )

    print("\n[2] make_patch")
    # 手牌第 1 张的位置（已标定过）：(162, 617)-(224, 705)
    box = (162, 617, 224, 705)
    patch = tiles.make_patch(img, box)
    check("返回 PIL Image", lambda: (isinstance(patch, Image.Image), type(patch).__name__)[0])
    check("尺寸是 PATCH_SIZE", lambda: (patch.size == (48, 64), str(patch.size))[0])
    check("模式是 RGB（不能是灰度！）", lambda: (patch.mode == "RGB", patch.mode)[0])

    print("\n[3] read_hand")
    tpl_dir = ROOT / "material" if (ROOT / "material").exists() else None
    tpl = tiles.load_templates(tpl_dir)
    print(f"        模板库: {len(tpl)} 类")
    labels = tiles.read_hand(img, tpl)
    check("返回 list", lambda: (isinstance(labels, list), type(labels).__name__)[0])
    check("元素都是 str", lambda: all(isinstance(x, str) for x in labels) or False)
    n = len(labels)
    check("张数是 13 或 14", lambda: (n in (13, 14), f"{n} 张")[0])
    print(f"        读出来: {labels}")

    if STAGE_A:
        _report()
        if _failures:
            return 1
        print("\n切图链路通了。接下来做模板库，然后不带 --stage a 再跑一次。")
        return 0

    # ---- 和标准答案比对 --------------------------------------------------- #
    print("\n[4] 和标准答案比对")
    if not GT_PATH.exists():
        print(f"  FAIL  缺少 {GT_PATH.name}")
        _report()
        return 1
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    expected = list(gt["hand_13"])
    if gt.get("drawn"):
        expected = expected + [gt["drawn"]]
    if len(expected) != len(labels):
        print(f"        注意：期望 {len(expected)} 张，实际 {len(labels)} 张，按较短的对齐比对")

    matched = 0
    for i in range(min(len(expected), len(labels))):
        ok = labels[i] == expected[i]
        matched += ok
        mark = "OK " if ok else "BAD"
        print(f"        {mark} #{i:2d}  期望 {expected[i]:>4s}  实际 {labels[i]:>4s}")
    total = max(len(expected), len(labels))
    acc = matched / total if total else 0.0
    print(f"\n        准确率 {matched}/{total} = {acc:.1%}")
    check("14 张全对", lambda: (acc == 1.0, f"{acc:.1%}")[0])

    _report()
    if _failures:
        print("\n  认错的时候先看 out/patches/ 里存的图：")
        print("    · 图是完整的牌但认错 -> 模板库缺这个类别，或者模板不够多")
        print("    · 图本身就不对      -> 回去调 layout.SELF_HAND_13，不是模板的问题")
        return 1
    print("\n全部通过。L07 完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
