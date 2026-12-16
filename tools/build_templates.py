"""build_templates.py —— 从一张已标注的截图里，把每张牌存成模板。

用法：

    python tools\\build_templates.py --img out\\shot_blue.png

它会读 tests/ground_truth.json 里的标签，把对应的 patch 存进 templates/ 目录，
文件名就是标签。同一类有多张时自动加 __0 __1 后缀。

这是"攒模板库"最快的方式：打一局 → 截图 → 标一次 → 跑这个脚本。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tiles  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--gt", default=str(ROOT / "tests" / "ground_truth.json"))
    ap.add_argument("--out", default=str(ROOT / "templates"))
    ap.add_argument("--rivers", action="store_true", help="同时从牌河抽模板（尺寸和手牌不同，建议加上）")
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, "Image.Image"]] = []

    # 手牌：ground_truth 里的 hand_13 + drawn，顺序和 cut_hand 一致
    labels = list(gt["hand_13"])
    patches = [p for _n, p in tiles.cut_hand(img)]
    if len(patches) == len(labels) + 1 and gt.get("drawn"):
        labels = labels + [gt["drawn"]]
    jobs += list(zip(labels, patches))

    # 牌河：ground_truth 里的 self_river / top_river ...
    if args.rivers:
        for which in ("self", "top", "left", "right"):
            key = f"{which}_river"
            if key not in gt:
                continue
            rows = tiles.cut_river(img, which)
            want = gt[key]
            for r, row in enumerate(rows):
                if r >= len(want):
                    break
                for c, (_name, patch) in enumerate(row):
                    if c < len(want[r]):
                        jobs.append((want[r][c], patch))

    counter: dict[str, int] = {}
    saved = 0
    for label, patch in jobs:
        idx = counter.get(label, 0)
        counter[label] = idx + 1
        target = out / (f"{label}.png" if idx == 0 else f"{label}__{idx}.png")
        patch.save(target)
        saved += 1

    print(f"存了 {saved} 张模板 → {out}")
    print(f"覆盖 {len(counter)} 个类别: {sorted(counter)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
