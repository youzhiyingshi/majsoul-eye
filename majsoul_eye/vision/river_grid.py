"""river_grid.py —— 四家牌河的透视矫正 + 6×3 固定槽位识别。

牌河不是任意摆放的目标，而是固定网格：
    · 每行 6 张，最多 3 行；
    · 上家/下家在屏幕上竖排，拍平后转 90°；
    · 每个座位有固定的槽位中心和槽位尺寸。

所以流程不是“先找每张牌的框再认”，而是：
    抓图 → 用该座位的 RIVER_AREA 四边形拍平到固定画布
         → 按槽位中心裁图 → 判断槽位是否有牌 → 分类牌面

画布固定为 576×384（6×3 个 96×128 的槽位）。槽位中心用四个网格角点
双线性插值得到，已按 1920×1080 的雀魂画面标定。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..paths import ASSETS_TILES
from . import layout, tiles

SEATS = ("self", "top", "left", "right")
COLS = 6
ROWS = 4
CANON_W = 576
CANON_H = 384
CELL_W = CANON_W // COLS
CELL_H = CANON_H // ROWS

#: 拍平时的输出尺寸。上下家直接是 6×4；侧家先拍成 4×6，再转 90°。
#: 正常对局前三排就够，第四排只在极端长局/多次鸣牌时出现。
_RECT_SIZE = {
    "self": (CANON_W, CANON_H),
    "top": (CANON_W, CANON_H),
    "left": (ROWS * CELL_H, COLS * CELL_W),
    "right": (ROWS * CELL_H, COLS * CELL_W),
}

#: 拍平后的旋转。PIL 正数 = 逆时针。
_ROTATE = {"self": 0, "top": 0, "left": 90, "right": -90}

#: 牌面朝向：top 的牌河是对手视角，拍平后牌面上下颠倒，分类前转 180°。
#: left/right 在拍平时已经转正，这里不需要再转。
_UPRIGHT_ROTATE = {"self": 0, "top": 180, "left": 0, "right": 0}

#: 槽位网格的四个角心：左上(0,0)、右上(5,0)、左下(0,3)、右下(5,3)。
#: 坐标是拍平并旋转后的 576×384 画布坐标。
#: 前三个基准行是从屏幕实测的；第四排从行距外推而来。
_CORNERS = {
    "self": ((73, 58), (474, 63), (46, 308.5), (538.5, 303)),
    "top": ((105.5, 29.5), (458, 57.5), (92, 334), (485, 335)),
    "left": ((82, 63), (433, 63), (88, 316.5), (434.5, 316.5)),
    "right": ((116, 60), (474, 52), (101, 327), (486, 322)),
}

#: 目视微调（拍平画布像素）。槽位框整体平移，不改变格距。
_GRID_SHIFT = {
    "self": (0, 0),
    "top": (0, -4),
    "left": (-4, 0),
    "right": (4, 0),
}

#: 每个座位、每一行的牌面裁剪尺寸（拍平画布像素）。
#: 牌河有透视：同一座位靠下的行，拍平后牌面更大；按行给尺寸，整张牌
#: 都在框内，同时不会把相邻牌的大半张带进来。
CROP_SIZE_ROWS = {
    "self": ((78, 80), (82, 87), (84, 94), (86, 96)),
    "top": ((88, 86), (88, 86), (78, 88), (80, 114)),
    "left": ((74, 90), (76, 92), (70, 92), (72, 92)),
    "right": ((76, 92), (78, 95), (86, 98), (88, 98)),
}

#: 槽位里有牌的最低白色牌面占比。空槽位实测约 0.1~0.28，有牌约 0.4~0.8。
OCCUPANCY_MIN = 0.35

#: 低于这个 top-1 分数的结果在核对表中标记出来，但不丢弃。
LOW_CONF = 0.55

#: 只有正常竖牌识别不稳时，才检查是否其实是立直横置牌。
SIDEWAYS_CHECK_BELOW = 0.70
SIDEWAYS_MIN_SCORE = 0.80


@dataclass
class RiverSlot:
    seat: str
    order: int                 # 该座位的第几张弃牌，从 0 开始
    row: int
    col: int
    box: tuple[int, int, int, int]
    image: Image.Image
    occupancy: float
    ranked: list[tuple[str, float]] = None
    sideways: bool = False

    @property
    def occupied(self) -> bool:
        return self.occupancy >= OCCUPANCY_MIN

    @property
    def label(self) -> str:
        if not self.ranked:
            return "?"
        return self.ranked[0][0]

    @property
    def score(self) -> float:
        if not self.ranked:
            return 0.0
        return self.ranked[0][1]

    @property
    def low_conf(self) -> bool:
        return self.occupied and self.score < LOW_CONF


def canonical_size(seat: str) -> tuple[int, int]:
    return CANON_W, CANON_H


def rectify_river(img: Image.Image, seat: str) -> Image.Image:
    """把某一家的牌河四边形拍平并转到 6 列 ×4 行、牌面朝上。"""
    if seat not in SEATS:
        raise ValueError(f"未知座位：{seat}")
    area = getattr(layout, f"{seat.upper()}_RIVER_AREA")
    out = layout.rectify(img.convert("RGB"), area, _RECT_SIZE[seat])
    rotate = _ROTATE[seat]
    if rotate:
        out = out.rotate(rotate, expand=True)
    return out


def slot_center(seat: str, col: int, row: int) -> tuple[float, float]:
    """槽位中心的画布坐标（双线性插值，容纳四家的透视差异）。"""
    if not (0 <= col < COLS and 0 <= row < ROWS):
        raise ValueError(f"槽位越界：col={col}, row={row}")
    (x00, y00), (x50, y50), (x02, y02), (x52, y52) = _CORNERS[seat]
    u = col / (COLS - 1)
    v = row / (ROWS - 1)
    x = ((1 - u) * (1 - v) * x00 + u * (1 - v) * x50
         + (1 - u) * v * x02 + u * v * x52)
    y = ((1 - u) * (1 - v) * y00 + u * (1 - v) * y50
         + (1 - u) * v * y02 + u * v * y52)
    dx, dy = _GRID_SHIFT[seat]
    return float(x + dx), float(y + dy)


def slot_box(seat: str, col: int, row: int) -> tuple[int, int, int, int]:
    """槽位裁剪框，画布坐标。"""
    cw, ch = CROP_SIZE_ROWS[seat][row]
    cx, cy = slot_center(seat, col, row)
    x0 = int(round(cx - cw / 2))
    y0 = int(round(cy - ch / 2))
    return (max(0, x0), max(0, y0),
            min(CANON_W, x0 + cw), min(CANON_H, y0 + ch))


def discard_order(seat: str) -> list[tuple[int, int]]:
    """该座位从第 1 张到第 24 张对应的 (col, row)。

    四家在拍平画布上的行内方向：
        self  第 1 行在最上面，行内左→右
        top   第 1 行在最下面，行内右→左（即画布上从右下往左上长）
        left  第 1 行在最上面，行内左→右
        right 第 1 行在最上面，行内左→右
    """
    out: list[tuple[int, int]] = []
    rows = range(ROWS - 1, -1, -1) if seat == "top" else range(ROWS)
    for r in rows:
        cs = range(COLS - 1, -1, -1) if seat == "top" else range(COLS)
        out.extend((c, r) for c in cs)
    return out


def tile_face_mask(crop: Image.Image) -> np.ndarray:
    """浅色牌面区域的像素掩码。蓝背景、红牌脚、阴影不计入。"""
    a = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    return ((r > 135) & (g > 130) & (b > 120)
            & ((mx - mn) < 70) & (np.abs(r - b) < 55))


def slot_occupancy(crop: Image.Image) -> float:
    return float(tile_face_mask(crop).mean())


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4 邻域连通域，返回 (x0, y0, x1, y1, 像素数)。"""
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    out = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            x0 = x1 = x
            y0 = y1 = y
            n = 0
            while stack:
                yy, xx = stack.pop()
                n += 1
                if xx < x0: x0 = xx
                if xx > x1: x1 = xx
                if yy < y0: y0 = yy
                if yy > y1: y1 = yy
                if yy > 0 and mask[yy - 1, xx] and not seen[yy - 1, xx]:
                    seen[yy - 1, xx] = True; stack.append((yy - 1, xx))
                if yy + 1 < h and mask[yy + 1, xx] and not seen[yy + 1, xx]:
                    seen[yy + 1, xx] = True; stack.append((yy + 1, xx))
                if xx > 0 and mask[yy, xx - 1] and not seen[yy, xx - 1]:
                    seen[yy, xx - 1] = True; stack.append((yy, xx - 1))
                if xx + 1 < w and mask[yy, xx + 1] and not seen[yy, xx + 1]:
                    seen[yy, xx + 1] = True; stack.append((yy, xx + 1))
            out.append((x0, y0, x1 + 1, y1 + 1, n))
    return out


def sideways_crop(canvas: Image.Image, seat: str, col: int, row: int):
    """检测槽位里是不是横置的立直宣言牌。

    横置牌占的横向空间更大，用比普通槽位宽约 1.9 倍的窗口找居中的
    白色牌面连通域；宽明显大于高时，返回紧密裁剪的横牌，否则返回 None。
    """
    cw, ch = CROP_SIZE_ROWS[seat][row]
    cx, cy = slot_center(seat, col, row)
    wide_w = int(round(cw * 1.9))
    x0 = int(round(cx - wide_w / 2))
    y0 = int(round(cy - ch / 2))
    wide = canvas.crop((max(0, x0), max(0, y0),
                        min(CANON_W, x0 + wide_w), min(CANON_H, y0 + ch)))
    if _UPRIGHT_ROTATE[seat]:
        wide = wide.rotate(_UPRIGHT_ROTATE[seat], expand=True)
    mask = tile_face_mask(wide)
    comps = _components(mask)
    if not comps:
        return None
    ww, wh = wide.size
    out = []
    for x0, y0, x1, y1, area in comps:
        if area < ww * wh * 0.06:
            continue
        bw, bh = x1 - x0, y1 - y0
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        if abs(bx - ww / 2) > ww * 0.28 or abs(by - wh / 2) > wh * 0.38:
            continue
        aspect = bw / max(1, bh)
        out.append((abs(bx - ww / 2), aspect, x0, y0, x1, y1))
    if not out:
        return None
    _dist, aspect, x0, y0, x1, y1 = min(out)
    if aspect < 1.15:
        return None
    pad = 2
    return wide.crop((max(0, x0 - pad), max(0, y0 - pad),
                      min(ww, x1 + pad), min(wh, y1 + pad)))


def read_river_slots(
    img: Image.Image,
    seat: str,
    templates: list[tiles.Template] | None = None,
    topk: int = 3,
    classifier=None,
) -> tuple[Image.Image, list[RiverSlot]]:
    """返回 (拍平画布, 按弃牌顺序排列的 24 个槽位)。

    classifier 是可选的回调：输入一张朝上的槽位图，返回 [(标签, 分数), ...]。
    不传时退回模板匹配。
    """
    if templates is None and classifier is None:
        templates = tiles.load_templates(ASSETS_TILES)
    canvas = rectify_river(img, seat)
    order = discard_order(seat)
    slots: list[RiverSlot] = []

    def classify_one(im):
        if classifier is not None:
            return list(classifier(im))
        if templates:
            return list(tiles.classify(im, templates, topk=topk))
        return []

    for idx, (col, row) in enumerate(order):
        box = slot_box(seat, col, row)
        crop = canvas.crop(box)
        occ = slot_occupancy(crop)
        upright = crop.rotate(_UPRIGHT_ROTATE[seat], expand=True) \
            if _UPRIGHT_ROTATE[seat] else crop
        ranked: list[tuple[str, float]] = []
        sideways = False
        if occ >= OCCUPANCY_MIN:
            ranked = classify_one(upright)
            if not ranked or ranked[0][1] < SIDEWAYS_CHECK_BELOW:
                side = sideways_crop(canvas, seat, col, row)
                if side is not None:
                    best = None
                    for ang in (90, -90):
                        cand = side.rotate(ang, expand=True)
                        r = classify_one(cand)
                        if r and (best is None or r[0][1] > best[0][0][1]):
                            best = (r, cand)
                    if best is not None:
                        upright_score = ranked[0][1] if ranked else 0.0
                        if (best[0][0][1] > SIDEWAYS_MIN_SCORE
                                and best[0][0][1] > upright_score + 0.15):
                            ranked, upright = best[0], best[1]
                            sideways = True
        slots.append(RiverSlot(seat, idx, row, col, box, upright, occ, ranked,
                               sideways=sideways))
    return canvas, slots


def read_river_grid(
    img: Image.Image,
    templates: list[tiles.Template] | None = None,
    topk: int = 3,
    classifier=None,
) -> dict[str, list[RiverSlot]]:
    """读四家牌河，返回每家按出牌顺序排列的槽位。"""
    return {seat: read_river_slots(img, seat, templates, topk, classifier)[1]
            for seat in SEATS}
