"""detect.py —— 从画面里"找"牌，而不是"按网格切"。

核心思路
--------
雀魂的牌面是米白色（亮、低彩度），桌布/背景是彩色或有花纹的。
所以：

    牌 = 一块"米白色"的连通区域

牌面上的黑色字符只是这块区域里的"洞"，不会把牌断开；
牌与牌之间是真暗带，会断开。于是连通域标记天然就把每张牌分开了。

这比"标定网格 + 等分切"稳得多：
    · 立直横置的牌 -> 它就是个更宽的块，自动适应
    · 牌河还空着   -> 没有块就是没有牌
    · 透视变形     -> 每张牌自己一个框，不用纠正

但仍然需要"粗 ROI"限定搜索范围 —— 满屏都是牌形物体（对手手牌、牌山、UI）。

性能
----
连通域标记用"行游程 + 并查集"，复杂度是 O(游程数) 而不是 O(像素数)，
一个牌河区域大约 5~15 ms。
"""

from __future__ import annotations

#: 填充率上限。0 = 关闭 —— 白板填充率接近 1.0，开着只会误伤白板。
FILL_MAX = 0.0

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import layout  # noqa: E402

# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
LUM_MIN = 135       # 牌面亮度下限（0-255）
CHROMA_MAX = 45     # 牌面彩度上限（max(R,G,B) - min(R,G,B)）

MIN_AREA = 300      # 一块至少这么大才算牌（滤掉噪点、笔画碎片）
MAX_AREA = 6000     # 超过这个大小的是桌面/UI 面板，不是牌
W_RANGE = (22, 80)  # 牌块宽度范围
H_RANGE = (18, 110) # 牌块高度范围
# 上面这些是"1280 宽画面"下的取值。实际处理时按 img.width / 1280 等比缩放，
# 这样同一套参数在 1280 / 1920 / 2560 上都能用。


@dataclass(frozen=True)
class Box:
    """一个牌块，像素坐标，右/下是开区间（方便直接切片）。"""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    @property
    def aspect(self) -> float:
        """宽/高。正常牌约 0.6~0.8；立直横置的牌会 > 1.1。"""
        return self.width / self.height if self.height else 0.0

    def crop(self, img: Image.Image) -> Image.Image:
        return img.crop((self.x0, self.y0, self.x1, self.y1))

    def __str__(self) -> str:
        return f"({self.x0},{self.y0})-({self.x1},{self.y1}) {self.width}x{self.height}"


# --------------------------------------------------------------------------- #
# 掩码
# --------------------------------------------------------------------------- #
def tile_mask(img: Image.Image) -> np.ndarray:
    """返回 (H, W) 布尔数组：True = 像牌面。

    判据是"牌长什么样"，不是"桌布是什么颜色" ——
    这样换桌布不用改代码。
    """
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    lum = a.mean(axis=2)
    chroma = a.max(axis=2) - a.min(axis=2)
    return (lum > LUM_MIN) & (chroma < CHROMA_MAX)


# --------------------------------------------------------------------------- #
# 连通域（行游程 + 并查集）
# --------------------------------------------------------------------------- #
def tileback_mask(img: Image.Image) -> np.ndarray:
    """牌背（暗杠两端那种盖着的牌）的掩码。

    雀魂的牌背是红底金纹，实测主色约 (170,40,55)，和"米白牌面"完全是两回事。
    正常牌面用 tile_mask 找，牌背必须用这个单独找 —— 否则暗杠只能切到中间亮的两张。
    """
    import numpy as np

    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return (r > 120) & (r < 235) & (g < 95) & (b < 100) & (r - g > 60) & (r - b > 55)


def quad_mask(quad_px, width: int, height: int):
    """把四边形（8 个像素数）栅格化成布尔掩码。

    为什么需要：副露区是**贴着牌画的斜框**，用外接矩形会把框外的玩家头像
    一起圈进来。按四边形做掩码，框外的东西天然被排除。

    做法是逐行扫描：凸四边形每一行和边最多两个交点，把中间填上即可。O(H)。
    """
    import numpy as np

    pts = [(quad_px[0], quad_px[1]), (quad_px[2], quad_px[3]),
           (quad_px[4], quad_px[5]), (quad_px[6], quad_px[7])]
    mask = np.zeros((height, width), dtype=bool)
    for y in range(height):
        ys = y + 0.5
        xs = []
        for i in range(4):
            (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % 4]
            if (y1 <= ys < y2) or (y2 <= ys < y1):
                xs.append(x1 + (ys - y1) / (y2 - y1) * (x2 - x1))
        if len(xs) >= 2:
            mask[y, max(0, int(min(xs))):min(width, int(max(xs)) + 1)] = True
    return mask


def _runs_of_row(row: np.ndarray) -> list[tuple[int, int]]:
    """一行里所有连续 True 的 (起点, 终点) 闭区间。"""
    if not row.any():
        return []
    d = np.diff(row.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1))
    if row[0]:
        starts.insert(0, 0)
    if row[-1]:
        ends.append(len(row) - 1)
    return list(zip(starts, ends))


# --------------------------------------------------------------------------- #
# 形态学：腐蚀 / 膨胀（4 邻接结构元）
# --------------------------------------------------------------------------- #
# 为什么需要：牌与牌之间的缝只有 1~2 像素，掩码阈值稍一宽松就会"搭桥"，
# 两张（甚至四张）牌被连成一块。先腐蚀 1 像素把桥切断，再膨胀回来保住尺寸，
# 这个组合叫"开运算"。
def erode4(m: np.ndarray) -> np.ndarray:
    r = m.copy()
    r[1:, :] &= m[:-1, :]
    r[:-1, :] &= m[1:, :]
    r[:, 1:] &= m[:, :-1]
    r[:, :-1] &= m[:, 1:]
    return r


def dilate4(m: np.ndarray) -> np.ndarray:
    r = m.copy()
    r[1:, :] |= m[:-1, :]
    r[:-1, :] |= m[1:, :]
    r[:, 1:] |= m[:, :-1]
    r[:, :-1] |= m[:, 1:]
    return r


def open4(m: np.ndarray, iterations: int = 1) -> np.ndarray:
    """开运算 = 先腐蚀再膨胀。断开细桥，尺寸基本不变。"""
    for _ in range(iterations):
        m = erode4(m)
    for _ in range(iterations):
        m = dilate4(m)
    return m


def label_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4 邻接连通域。返回 [(x0, y0, x1, y1, area)]，坐标是闭区间。

    用 4 邻接而不是 8 邻接：8 邻接会把"只在角上碰到"的两块也算连通，
    在牌这种密集网格里会造成大量误合并。
    """
    h, _w = mask.shape
    parent: list[int] = []
    runs: list[tuple[int, int, int]] = []       # (y, c0, c1)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    prev: list[tuple[int, int, int]] = []       # (c0, c1, run_id)
    for y in range(h):
        cur: list[tuple[int, int, int]] = []
        for c0, c1 in _runs_of_row(mask[y]):
            rid = len(runs)
            runs.append((y, c0, c1))
            parent.append(rid)
            for p0, p1, pid in prev:
                if p1 >= c0 and p0 <= c1:      # 4 邻接：要求真正的列重叠
                    union(rid, pid)
            cur.append((c0, c1, rid))
        prev = cur

    # 按根归并，直接从游程算 bbox 和面积，不做像素级操作
    groups: dict[int, list[int]] = {}
    for rid in range(len(runs)):
        groups.setdefault(find(rid), []).append(rid)

    out: list[tuple[int, int, int, int, int]] = []
    for members in groups.values():
        x0 = y0 = 1 << 30
        x1 = y1 = -1
        area = 0
        for rid in members:
            y, c0, c1 = runs[rid]
            area += c1 - c0 + 1
            x0 = min(x0, c0)
            x1 = max(x1, c1)
            y0 = min(y0, y)
            y1 = max(y1, y)
        out.append((x0, y0, x1, y1, area))
    return out


# --------------------------------------------------------------------------- #
# 找牌
# --------------------------------------------------------------------------- #
def find_blocks(
    img: Image.Image,
    roi: "layout.Rect | None" = None,
    *,
    min_area: int | None = None,
    max_area: int | None = None,
    w_range: tuple[int, int] | None = None,
    h_range: tuple[int, int] | None = None,
    mask: np.ndarray | None = None,
    ref_width: int | None = None,
) -> list[Box]:
    """在 roi 范围内找出所有牌块。roi 为 None 时搜全图。

    三个要点：

    1. **掩码在 ROI 上就地算**，不是先算全图再裁 —— 全图 85ms，四个 ROI 只要 10ms。
    2. **过滤参数按画面宽度等比缩放** —— 1280 宽下牌约 40px，1920 宽下约 60px，
       写死绝对值会导致换分辨率就全被过滤掉。
    3. `ref_width`：传入的 img 是**裁过的局部图**时，用它指明原始画面宽度。
       否则缩放系数会按局部宽度算，尺寸阈值全错（实测所有牌都被过滤掉）。
    """
    W = ref_width if ref_width else img.size[0]
    k = W / 1280.0                      # 相对 1280 宽的缩放系数
    min_area = MIN_AREA * k * k if min_area is None else min_area
    max_area = MAX_AREA * k * k if max_area is None else max_area
    wr = (W_RANGE[0] * k, W_RANGE[1] * k) if w_range is None else w_range
    hr = (H_RANGE[0] * k, H_RANGE[1] * k) if h_range is None else h_range

    if roi is None:
        ox, oy = 0, 0
        sub = tile_mask(img) if mask is None else mask
    else:
        ox, oy, x1, y1 = roi.to_pixels(*img.size)
        if mask is None:
            sub = tile_mask(img.crop((ox, oy, x1, y1)))
        else:
            sub = mask[oy:y1, ox:x1]

    sub = open4(sub, 1)     # 断开 1~2 像素的细桥，防止多张牌粘成一块

    boxes: list[Box] = []
    for x0, y0, x1, y1, area in label_components(sub):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if not (min_area <= area <= max_area):
            continue
        if not (wr[0] <= w <= wr[1] and hr[0] <= h <= hr[1]):
            continue
        # 填充率过滤：**已经不用了**。
        # 白板是一张几乎没有图案的牌，填充率高到 0.995~0.996，
        # 任何阈值都拦不住它、只会误伤白板（实测手里两张白板全被丢）。
        # 现在靠 ROI 四边形 + 米白占比 + 最少 3 张 这些判据已经够，
        # 保留这行只是留个开关。
        if FILL_MAX > 0 and area / (w * h) > FILL_MAX:
            continue
        boxes.append(Box(ox + x0, oy + y0, ox + x1 + 1, oy + y1 + 1))
    return boxes


def group_rows(boxes: list[Box], tol: float | None = None, want_rows: int | None = None) -> list[list[Box]]:
    """按 y 中心把牌块聚成行，行内按 x 排序。

    坑：牌河在画面上是**斜的**（桌面本身有旋转），所以同一行的牌 y 并不相等。
    直接按 y 聚类会把两行混在一起。

    做法：先估一个斜率 slope，把坐标换成 y - slope*x 再聚类。
    slope 用搜索确定 —— 取"行内离散度最小、且行数正好等于 want_rows"的那个。
    """
    import numpy as np

    if not boxes:
        return []
    if tol is None:
        tol = max(6.0, float(np.median([b.height for b in boxes])) * 0.55)

    xs = np.array([b.center[0] for b in boxes], dtype=np.float64)
    ys = np.array([b.center[1] for b in boxes], dtype=np.float64)

    def cluster(adj: np.ndarray) -> list[list[int]]:
        order = list(np.argsort(adj))
        groups = [[order[0]]]
        for i in order[1:]:
            if adj[i] - adj[groups[-1][-1]] <= tol:
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def wcss(adj: np.ndarray, groups: list[list[int]]) -> float:
        return float(sum(adj[g].var() * len(g) for g in groups if len(g) > 1))

    slopes = np.arange(-0.12, 0.121, 0.01)
    exact = None      # 行数正好等于 want_rows 的最优解
    closest = None    # 行数最接近 want_rows 的次优解（兜底）
    for s in slopes:
        adj = ys - s * xs
        groups = cluster(adj)
        cost = wcss(adj, groups)
        if want_rows is not None:
            gap = abs(len(groups) - want_rows)
            key = (gap, cost)
            if closest is None or key < closest[0]:
                closest = (key, groups)
            if gap == 0 and (exact is None or cost < exact[0]):
                exact = (cost, groups)
        elif closest is None or cost < closest[0][1]:
            closest = ((0, cost), groups)

    if exact is not None:
        groups = exact[1]
    elif closest is not None:
        groups = closest[1]
    else:
        groups = cluster(ys)

    return [sorted((boxes[i] for i in g), key=lambda b: b.x0) for g in groups]


def find_river(img: Image.Image, roi: "layout.Rect", mask: np.ndarray | None = None):
    """找一条牌河的所有牌，返回 (rows, boxes)。

    rows: 按行分组的列表，行内从左到右。
    """
    boxes = find_blocks(img, roi, mask=mask)

    # 去掉面积明显偏小的碎片（通常是 ROI 边缘蹭到的别的 UI 元素）。
    # 用中位数做基准，比写死面积阈值可靠 —— 牌的大小随分辨率/座位变化。
    if len(boxes) >= 3:
        areas = sorted(b.width * b.height for b in boxes)
        med = areas[len(areas) // 2]
        boxes = [b for b in boxes if b.width * b.height >= med * 0.45]

    want = 6 if ("LEFT" in str(roi) or "RIGHT" in str(roi)) else 3   # 侧家 3列x6行，上下家 6列x3行
    rows = group_rows(boxes, want_rows=want)
    # 行内如果块数异常多，说明有粘连或噪点，交给调用方自己判断
    return rows, boxes


# --------------------------------------------------------------------------- #
# 命令行：在自己截的图上跑一遍，看数量对不对
# --------------------------------------------------------------------------- #
def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="找牌块")
    ap.add_argument("--img", required=True, help="截图路径")
    ap.add_argument("--out", default=str(ROOT / "out" / "detect.png"))
    args = ap.parse_args()

    raw = Image.open(args.img).convert("RGB")
    img = raw          # 检测在原分辨率上做 —— 下采样会把牌与牌之间的细缝糊掉
    mask = tile_mask(img)
    print(f"图像 {raw.size} → {img.size}；牌面像素占比 {mask.mean():.1%}\n")

    canvas = img.copy()
    from PIL import ImageDraw

    pen = ImageDraw.Draw(canvas)
    regions = [
        ("SELF_RIVER", getattr(layout, "SELF_RIVER_ROI", None), "#ff9f1c"),
        ("TOP_RIVER", getattr(layout, "TOP_RIVER_ROI", None), "#ffd166"),
        ("LEFT_RIVER", getattr(layout, "LEFT_RIVER_ROI", None), "#4d9de0"),
        ("RIGHT_RIVER", getattr(layout, "RIGHT_RIVER_ROI", None), "#b46bff"),
    ]
    total = 0
    for name, roi, color in regions:
        if roi is None:
            print(f"{name}: layout 里没有定义，跳过")
            continue
        l, t, r, b = roi.to_pixels(*img.size)
        pen.rectangle([l, t, r - 1, b - 1], outline=color, width=1)
        rows, boxes = find_river(img, roi, mask)
        total += len(boxes)
        counts = " ".join(f"{len(r)}" for r in rows)
        print(f"{name:11s} ROI({l},{t})-({r},{b})  {len(boxes):2d} 张  各行数量: {counts}")
        for bx in boxes:
            pen.rectangle([bx.x0, bx.y0, bx.x1 - 1, bx.y1 - 1], outline="#00ff88", width=1)

    print(f"\n合计 {total} 张")
    canvas.save(args.out)
    print(f"已存 {args.out} —— 打开它，用眼睛数一遍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
