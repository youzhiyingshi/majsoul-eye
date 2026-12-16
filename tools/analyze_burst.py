"""analyze_burst.py —— 分析连拍帧，逐帧打印三家对手手牌的几何状态。

目的：验证「手切 / 摸切」的判据。

⚠️ 手牌张数不是固定的 13 —— 每副露一次少 3 张，每个杠多 1 张：

    0 副露 → 13    1 副露 → 10    2 副露 → 7    3 副露 → 4    4 副露 → 1
    再加上"摸到的那张"（独立位），出牌前总共多 1 张

所以这里**不假设张数**，而是动态地：
    1. 找出所有手牌块
    2. 用相邻距离的**中位数**当常规牌距
    3. 明显拉开（> 1.3 倍）的那一格之后就是**刚摸到的独立牌**
    4. 主体 = 除独立牌以外的那些

判据
----
对比出牌前后，**手牌主体**的坐标集合：

    完全一致  → 摸切（独立牌直接飞向牌河，主体没动）
    整体偏移  → 手切（独立牌并入主体，抽走一张后其余位移）

用法
----
    python tools/analyze_burst.py                  # 分析 out/burst
    python tools/analyze_burst.py --seat right
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detect  # noqa: E402
import extract as E  # noqa: E402
import layout  # noqa: E402

#: 三家对手的手牌大致区域（归一化 Rect）。
#: 故意留得宽松 —— 手牌是**牌背**（红底金纹），副露是米白，
#: 用牌背掩码能天然把两者分开。
HAND_ZONES = {
    "top": (0.20, 0.000, 0.62, 0.105),
    "left": (0.015, 0.180, 0.170, 0.930),
    "right": (0.830, 0.180, 0.985, 0.930),
}

#: 一副露少 3 张，一杠多 1 张。用来校验张数是否合理。
def expected_hand(melds: int, kans: int = 0) -> int:
    return 13 - 3 * melds + kans


def hand_blocks(img: Image.Image, zone, back_color) -> list[detect.Box]:
    x0 = int(zone[0] * img.width)
    y0 = int(zone[1] * img.height)
    x1 = int(min(1.0, zone[0] + zone[2]) * img.width)
    y1 = int(min(1.0, zone[1] + zone[3]) * img.height)
    crop = img.crop((x0, y0, x1, y1))
    mask = E.tileback_mask_color(crop, back_color)
    if mask is None:
        return []
    boxes = detect.find_blocks(crop, layout.Rect(0, 0, 1, 1), mask=mask, ref_width=img.width)
    return [detect.Box(b.x0 + x0, b.y0 + y0, b.x1 + x0, b.y1 + y0) for b in boxes]


def describe(boxes, axis: str):
    """返回 dict：张数 / 常规牌距 / 最大间隙 / 独立牌位置 / 主体坐标。

    **不假设张数**：主体 = 除"被间隙分开的独立牌"以外的所有块。
    """
    if not boxes:
        return dict(n=0, pitch=0.0, gap=0.0, has_drawn=False, body=[])

    key = (lambda b: b.x0) if axis == "x" else (lambda b: b.y0)
    s = sorted(boxes, key=key)
    pts = [key(b) for b in s]
    gaps = [b - a for a, b in zip(pts, pts[1:])]
    med = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
    mx = max(gaps) if gaps else 0.0

    # 只有 2 张牌时（四副露，手牌 1 + 摸牌 1）没有"中位牌距"可用，
    # 改用牌自身的尺寸当基准。
    if len(gaps) == 1:
        size = s[0].height if axis == "y" else s[0].width
        med = float(size)

    # 最大间隙明显大于常规牌距 → 间隙的一侧是刚摸到的独立牌。
    # 独立牌可能在两端（不同座位朝向不同），所以取**张数多的那一侧**当主体。
    has_drawn = bool(gaps) and med > 0 and mx > med * 1.3
    if has_drawn:
        idx = gaps.index(mx) + 1
        before, after = pts[:idx], pts[idx:]
        body = before if len(before) >= len(after) else after
    else:
        body = pts
    return dict(n=len(boxes), pitch=med, gap=mx, has_drawn=has_drawn, body=body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "out" / "burst"))
    ap.add_argument("--seat", default=None, choices=["top", "left", "right"])
    args = ap.parse_args()

    d = Path(args.dir)
    frames = sorted(d.glob("frame_*.png"))
    if not frames:
        print(f"{d} 里没有 frame_*.png，先跑 tools\\burst.py")
        return 1

    seats = [args.seat] if args.seat else ["top", "left", "right"]
    print(f"{len(frames)} 帧，分析 {', '.join(seats)}")
    print("（张数会随副露变化：0副露13 / 1副露10 / 2副露7 / 3副露4 / 4副露1）\n")

    last: dict[str, dict] = {}
    for f in frames:
        img = Image.open(f).convert("RGB")
        back = E.sample_tileback_color(img)
        cells = []
        for seat in seats:
            axis = "x" if seat == "top" else "y"
            st = describe(hand_blocks(img, HAND_ZONES[seat], back), axis)
            tag = "独立牌在" if st["has_drawn"] else "      "
            verdict = ""
            prev = last.get(seat)
            if prev and prev["body"] and st["body"] and prev["n"] > st["n"]:
                same = (len(prev["body"]) == len(st["body"]) and
                        all(abs(a - b) < 4 for a, b in zip(prev["body"], st["body"])))
                verdict = "→ 摸切" if same else "→ 手切"
            last[seat] = st
            cells.append(f"{seat}:{st['n']:2d}张 {tag} gap={st['gap']:5.1f} {verdict}")
        print(f"{f.stem}  " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
