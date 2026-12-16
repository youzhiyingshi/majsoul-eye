"""dump_rivers.py —— 把四家牌河的每一张牌切出来存盘，并按出牌顺序编号。

输出：
    out/rivers/<seat>/01.png … NN.png     ← 按出牌顺序编号
    out/rivers/sheet_<seat>.png           ← 对照表（带编号 + 识别结果）

编号规则（出牌顺序）
-------------------
每家牌河都是"6 张一排，往远离自己的方向叠"，所以：

    自家（下方）：第 1 行在屏幕**最下**，行内从左到右
    上家（上方）：第 1 行在屏幕**最上**，行内从左到右
    左家 / 右家：6 张一排沿**竖直**方向排（侧家的"横向"在屏幕上就是竖的）

左家/右家的第 1 排在哪一端、排内从哪一头开始 —— 这两点我按常见布局猜的，
如果和你的认知不符，看对照表直接告诉我，改一行就行。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detect  # noqa: E402
import layout  # noqa: E402
import tiles  # noqa: E402

SEATS = {
    # (ROI 名, 分组轴, 行是否反向, 行内是否反向)
    # 出牌顺序（用户确认）：
    #   自家（下）：左上角第一张 -> 行从上往下，行内从左到右
    #   对家（上）：右下角第一张 -> 行从下往上，行内从右到左
    #   上家（左）：右上角第一张 -> 行从右往左，行内从上到下
    #   下家（右）：左下角第一张 -> 行从左往右，行内从下到上
    "self": ("SELF_RIVER_ROI", "y", False, False),
    "top": ("TOP_RIVER_ROI", "y", True, True),
    "left": ("LEFT_RIVER_ROI", "x", True, False),
    "right": ("RIGHT_RIVER_ROI", "x", False, True),
}


def boxes_in_rows(roi_boxes, axis: str, want: int = 3):
    """把牌块整理成 want 行，每行按"沿玩家视线方向"排序。

    侧家的 6 张一排是沿 y 排的，所以先把坐标交换再按 y 聚类，
    聚完再换回来 —— 这样四种座位用同一套逻辑。
    """
    if axis == "y":
        return detect.group_rows(roi_boxes, want_rows=want)

    # 交换 x/y 之后按 y 聚类 = 按原图的 x 聚类
    swapped = [detect.Box(b.y0, b.x0, b.y1, b.x1) for b in roi_boxes]
    rows = detect.group_rows(swapped, want_rows=want)
    out = []
    for row in rows:
        back = [detect.Box(b.y0, b.x0, b.y1, b.x1) for b in row]
        out.append(sorted(back, key=lambda b: b.y0))   # 行内按 y 从上到下
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", default=str(ROOT / "out" / "shot_blue.png"))
    ap.add_argument("--out", default=str(ROOT / "out" / "rivers"))
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    tpl = tiles.load_templates(ROOT / "material")
    out_root = Path(args.out)
    print(f"图像 {img.size}；模板 {len(tpl)} 类 → {out_root}\n")

    for seat, (roi_name, axis, rev_rows, rev_cols) in SEATS.items():
        roi = getattr(layout, roi_name)
        boxes = detect.find_blocks(img, roi)
        if len(boxes) >= 3:
            areas = sorted(b.width * b.height for b in boxes)
            med = areas[len(areas) // 2]
            boxes = [b for b in boxes if b.width * b.height >= med * 0.45]

        rows = boxes_in_rows(boxes, axis, want=3)
        if rev_rows:
            rows = rows[::-1]

        seat_dir = out_root / seat
        seat_dir.mkdir(parents=True, exist_ok=True)
        for f in seat_dir.glob("*.png"):
            f.unlink()

        # 侧家的牌在画面上是横着渲染的，但"往哪边转正好"不确定。
        # 两个方向各跑一遍，取平均置信度高的那个 —— 让数据自己决定。
        rot_sign = 0
        if axes := [b.aspect for b in boxes]:
            if sum(1 for a in axes if a > 1.1) > len(axes) * 0.6:
                best = None
                for sign in (-90, 90):
                    scores = []
                    for box in boxes:
                        p = tiles.make_patch(img, box).rotate(sign, expand=True).resize(
                            tiles.PATCH_SIZE, Image.LANCZOS)
                        r = tiles.classify(p, tpl, topk=1)
                        scores.append(r[0][1] if r else 0.0)
                    mean = sum(scores) / len(scores)
                    if best is None or mean > best[0]:
                        best = (mean, sign)
                rot_sign = best[1]
                print(f"  [{seat}] 横置牌占多数，旋转 {rot_sign}°（平均分 {best[0]:.3f}）")

        items = []
        seq = 0
        table = []
        max_cols = max((len(r) for r in rows), default=1)
        for r, row in enumerate(rows):
            line = []
            ordered = row[::-1] if rev_cols else row
            for c, box in enumerate(ordered):
                seq += 1
                patch = tiles.make_patch(img, box)
                if rot_sign:
                    patch = patch.rotate(rot_sign, expand=True).resize(tiles.PATCH_SIZE, Image.LANCZOS)
                ranked = tiles.classify(patch, tpl, topk=1)
                lab = ranked[0][0] if ranked else "?"
                sc = ranked[0][1] if ranked else 0.0
                patch.save(seat_dir / f"{seq:02d}.png")
                items.append((f"{seq:02d}={lab}", patch))
                line.append(f"{lab}({sc:.2f})")
            for _ in range(max_cols - len(ordered)):
                items.append(("", Image.new("RGB", tiles.PATCH_SIZE, (40, 40, 46))))
            table.append(line)

        tiles.contact_sheet(items, out_root / f"sheet_{seat}.png", cols=max_cols, scale=2)
        print(f"=== {seat} ===  共 {seq} 张  → {seat_dir}, sheet_{seat}.png")
        for r, line in enumerate(table):
            print(f"  第{r}排: " + "  ".join(line))
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
