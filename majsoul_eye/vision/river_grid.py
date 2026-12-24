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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from ..paths import ASSETS_TILES
from . import layout, tiles
from .classifier import TileClassifier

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
SIDEWAYS_CHECK_BELOW = 0.95
SIDEWAYS_MIN_SCORE = 0.55

#: 牌河区域缓存的缩略图尺寸和允许的平均像素差。视频压缩噪声远低于此值，
#: 而新增/被鸣走的牌会让该区域的缩略图产生明显差异。
_SIG_SIZE = (24, 24)
# 一格牌河牌的占/空差异在签名上约 1.0~1.3；阈值必须低于它，否则遮挡帧
# 的回读结果会被缓存黏住，随后恢复时被跟踪器当成“同一槽位又打出一张”。
_SIG_MAX_MAD = 0.5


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
    upright_image: Image.Image | None = None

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


def _river_signature(img: Image.Image, seat: str) -> np.ndarray:
    """牌河区域的低分辨率灰度指纹，用于判断这一家牌河画面是否变化。"""
    area = getattr(layout, f"{seat.upper()}_RIVER_AREA")
    x0, y0, x1, y1 = area.as_rect().to_pixels(*img.size)
    crop = img.crop((max(0, x0), max(0, y0),
                     min(img.width, x1), min(img.height, y1)))
    return np.asarray(
        crop.convert("L").resize(_SIG_SIZE, Image.Resampling.BILINEAR),
        dtype=np.int16)


def rectify_river(img: Image.Image, seat: str) -> Image.Image:
    """把某一家的牌河四边形拍平并转到 6 列 ×4 行、牌面朝上。"""
    if seat not in SEATS:
        raise ValueError(f"未知座位：{seat}")
    area = getattr(layout, f"{seat.upper()}_RIVER_AREA")
    out = layout.rectify(img, area, _RECT_SIZE[seat])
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
    rgb = crop if crop.mode == "RGB" else crop.convert("RGB")
    if not rgb.width or not rgb.height:
        return np.zeros((rgb.height, rgb.width), dtype=bool)
    r, g, b = cv2.split(np.asarray(rgb))
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    return ((r > 135) & (g > 130) & (b > 120)
            & ((mx - mn) < 70) & (cv2.absdiff(r, b) < 55))


def slot_occupancy(crop: Image.Image) -> float:
    return float(tile_face_mask(crop).mean())


def highlight_mask(a: np.ndarray) -> np.ndarray:
    """鼠标悬停时，同名牌的浅蓝色牌面。输入为有符号 RGB 数组。"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r > 109) & (g > 143) & (b > 171)
            & (b - r > 55) & (b - r < 88)
            & (g - r > 35) & (g - r < 56))


def _restore_highlight(crop: Image.Image) -> Image.Image | None:
    """只在原本判空的格内检查。"""
    a = np.asarray(crop, dtype=np.int16)
    if highlight_mask(a).mean() < 0.28:
        return None
    # 实测高亮牌面约 (134, 182, 209)，还原至普通牌面的中性灰白。
    return Image.fromarray(np.clip(a * (1.64, 1.21, 1.05), 0, 255).astype(np.uint8))


def has_four_dots(crop: Image.Image) -> bool:
    """透视压缩的四筒。四个黑色圆环应大小相近，两行两列且中心留白。"""
    a = np.asarray(crop.convert("L"))
    h, w = a.shape
    for threshold in (110, 130):
        dots = []
        for x0, y0, x1, y1, area in _components(a < threshold):
            if (0.14*w <= x1-x0 <= 0.40*w and 0.13*h <= y1-y0 <= 0.38*h
                    and area >= w*h*0.014):
                dots.append(((x0+x1)/2, (y0+y1)/2, area))
        if len(dots) != 4:
            continue
        dots.sort(key=lambda v: v[1])
        tl, tr = sorted(dots[:2])
        bl, br = sorted(dots[2:])
        if (min(d[2] for d in dots) < 0.50*max(d[2] for d in dots)
                or max(abs(tl[1]-tr[1]), abs(bl[1]-br[1])) > h*0.08
                or min(bl[1]-tl[1], br[1]-tr[1]) < h*0.20
                or min(tr[0]-tl[0], br[0]-bl[0]) < w*0.22
                or max(abs(tl[0]-bl[0]), abs(tr[0]-br[0])) > w*0.16):
            continue
        x, y = (round(sum(d[k] for d in dots)/4) for k in (0, 1))
        if a[y-h//16:y+h//16, x-w//16:x+w//16].mean() > 165:
            return True
    return False


def _four_instead_of_five(crop: Image.Image) -> bool:
    """四筒只有四个角环。普通五筒中央有红色筒纹，赤五不进入此分支。"""
    if not has_four_dots(crop):
        return False
    w, h = crop.size
    center = crop.crop((w//4, h//4, 3*w//4, 3*h//4))
    red, green, blue = np.asarray(center, dtype=np.int16).transpose(2, 0, 1)
    return np.count_nonzero((red-green > 35) & (red-blue > 35)) < 5


def _upright_nine(crop: Image.Image) -> bool:
    """对家竖放九筒有一列红筒纹，两侧各一列黑筒纹。横牌的红纹是横排。"""
    rgb = np.asarray(crop, dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r-g > 40) & (r-b > 35)
    h, w = red.shape
    ys, xs = np.where(red)
    if len(xs) < .035*w*h:
        return False
    x0, x1 = np.percentile(xs, [3, 97]).astype(int)
    y0, y1 = np.percentile(ys, [3, 97]).astype(int)
    if not (.35*w < (x0+x1)/2 < .7*w and .10*w < x1-x0 < .29*w
            and .36*h < y1-y0 < .68*h):
        return False
    dark = (r < 145) & (g < 145) & (b < 145)
    for band in np.array_split(np.arange(y0, y1+1), 3):
        if (red[band, x0:x1+1].mean() < .28
                or dark[band, :x0-3].mean() < .16
                or dark[band, x1+4:].mean() < .16):
            return False
    return True


def _two_wide_dot_rows(crop: Image.Image, threshold: int = 125) -> bool:
    """四筒上下两排各有两个并排的圆点。"""
    ink = np.asarray(crop.convert("L")) < threshold
    h, w = ink.shape
    ink[:h // 8] = False
    ink[-(h // 8):] = False
    ink[:, ink.sum(axis=0) > h * 0.55] = False  # 排除牌边
    for band in (ink[:int(h * 0.45)], ink[int(h * 0.55):]):
        if np.count_nonzero(band.sum(axis=0) > h * 0.065) < w * 0.56:
            return False
    return ink[int(h * 0.44):int(h * 0.56)].mean() < 0.12


def _glowing_tile_edge(crop: Image.Image) -> bool:
    """侧家出牌特效溢入空槽，槽中仍露出前一张贯穿上下的橙色牌脚。"""
    a = np.asarray(crop, dtype=np.int16)
    w = crop.width
    r, g, b = a[:, w // 4:3 * w // 4].transpose(2, 0, 1)
    edge = (r > 160) & (r - g > 25) & (g - b > 50)
    return np.count_nonzero(edge.mean(axis=0) > 0.7) >= 3


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4 邻域连通域，返回 (x0, y0, x1, y1, 像素数)。"""
    if not mask.size:
        return []
    # SAUF preserves the row-major order of the original flood fill.
    _, _, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        np.ascontiguousarray(mask, dtype=np.uint8), 4, cv2.CV_32S, cv2.CCL_SAUF)
    return [(x, y, x + w, y + h, n) for x, y, w, h, n in stats[1:].tolist()]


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
        # 可鸣牌的发光边框会连接相邻牌，几乎铺满整个加宽窗口。
        # 真横牌的短边明显小于竖牌高度。
        if bw >= ww * 0.85 and bh >= wh * 0.88:
            continue
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        if abs(bx - ww / 2) > ww * 0.28 or abs(by - wh / 2) > wh * 0.38:
            continue
        aspect = bw / max(1, bh)
        out.append((abs(bx - ww / 2), aspect, x0, y0, x1, y1))
    if not out:
        return None
    _dist, aspect, x0, y0, x1, y1 = min(out)
    if aspect < 1.0:
        return None
    if seat == "top" and aspect >= 1.30:
        # 可碰时浅绿色发光边会连到竖牌侧面，形成有大片桌布的假横框。
        bright = np.asarray(wide)[y0:y1, x0:x1, :3].min(axis=2) > 175
        if np.mean(bright.mean(axis=0) > 0.25) < 0.72:
            return None
    # 牌侧的灰色厚边也会被浅色掩码选中。对家的横置五万因此从
    # 96×62 变成 98×89，侧家的竖牌则会被横向加宽。用亮牌面复核
    # 接近正方形的连通域，排除文字间的零星亮点和灰边。
    if aspect < 1.30:
        face = np.asarray(wide)[y0:y1, x0:x1, :3].min(axis=2) > 190
        xs = np.flatnonzero(face.mean(axis=0) > 0.12)
        ys = np.flatnonzero(face.mean(axis=1) > 0.12)
        if (xs.size < (x1 - x0) * 0.60 or ys.size < (y1 - y0) * 0.50
                or xs[-1] - xs[0] + 1 < 1.20 * (ys[-1] - ys[0] + 1)):
            return None
        x0, x1 = x0 + int(xs[0]), x0 + int(xs[-1]) + 1
        y0, y1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
    pad = 2
    return wide.crop((max(0, x0 - pad), max(0, y0 - pad),
                      min(ww, x1 + pad), min(wh, y1 + pad)))


# Pillow 透视变换释放 GIL。最多两个线程，只并行变化的牌河，CNN 仍串行。
_RECTIFIER = ThreadPoolExecutor(max_workers=2, thread_name_prefix="river")


def read_river_slots(
    img: Image.Image,
    seat: str,
    templates: list[tiles.Template] | None = None,
    topk: int = 3,
    classifier=None,
    previous: list[RiverSlot] | None = None,
    *, canvas: Image.Image | None = None, previous_canvas: Image.Image | None = None,
    recheck: int | None = None,
) -> tuple[Image.Image, list[RiverSlot]]:
    """返回 (拍平画布, 按弃牌顺序排列的 24 个槽位)。

    classifier 是可选的回调：输入一张朝上的槽位图，返回 [(标签, 分数), ...]。
    不传时退回模板匹配。
    """
    if templates is None and classifier is None:
        templates = tiles.load_templates(ASSETS_TILES)
    if canvas is None:
        canvas = rectify_river(img, seat)
    diff_mask = None
    if previous_canvas is not None and previous is not None:
        diff_mask = np.asarray(ImageChops.difference(canvas, previous_canvas))
    order = discard_order(seat)
    slots: list[RiverSlot] = []

    def classify_one(im):
        if classifier is not None:
            return list(classifier(im))
        if templates:
            return list(tiles.classify(im, templates, topk=topk))
        return []

    prepared, missing = [], []
    for idx, (col, row) in enumerate(order):
        box = slot_box(seat, col, row)
        # 逐像素相同的槽位（包括空槽）跳过裁切、掩码和旋转；有变化仍走完整检查。
        if idx != recheck and diff_mask is not None and idx < len(previous):
            x, y, right, bottom = box
            if cv2.norm(diff_mask[y:bottom, x:right], cv2.NORM_INF) == 0:
                prepared.append(None)
                continue
        crop = canvas.crop(box)
        occ = slot_occupancy(crop)
        if occ < OCCUPANCY_MIN:
            restored = _restore_highlight(crop)
            if restored is not None:
                crop = restored
                occ = slot_occupancy(crop)
        upright = crop.rotate(_UPRIGHT_ROTATE[seat], expand=True) \
            if _UPRIGHT_ROTATE[seat] else crop
        upright_base = upright
        ranked: list[tuple[str, float]] = []
        sideways = False
        reused = False
        if idx != recheck and occ >= OCCUPANCY_MIN and previous is not None and idx < len(previous):
            prev = previous[idx]
            ref_image = prev.upright_image if prev.upright_image is not None else (
                None if prev.sideways else prev.image)
            if prev.occupied and ref_image is not None \
                    and ref_image.size == upright.size:
                diff = float(np.abs(
                    np.asarray(upright, dtype=np.int16)
                    - np.asarray(ref_image, dtype=np.int16)).mean())
                if diff <= 2.0:
                    ranked = list(prev.ranked or [])
                    sideways = bool(prev.sideways)
                    reused = True
        if occ >= OCCUPANCY_MIN and not reused:
            missing.append(upright)
        prepared.append((box, upright_base, occ, ranked, sideways, reused))

    # 只批量识别首次竖放候选。横牌、发光和低置信度复核仍按原规则进行。
    if isinstance(classifier, TileClassifier):
        results = iter(classifier.classify_many(missing))
    else:
        results = map(classify_one, missing)
    for idx, (col, row) in enumerate(order):
        if prepared[idx] is None:
            slots.append(previous[idx])
            continue
        box, upright_base, occ, ranked, sideways, reused = prepared[idx]
        upright = upright_base
        if occ >= OCCUPANCY_MIN and not reused:
            ranked = next(results)
            if (seat == "self" and col == 5 and row >= 2 and ranked
                    and ranked[0][1] < LOW_CONF and occ < 0.60):
                # 第三排右端受透视影响，固定网格可能只裁到左半张牌。
                # 依白色牌面右沿向左校正，复核结果须与原候选相符。
                mask = tile_face_mask(upright)
                cols = np.flatnonzero(mask.mean(axis=0) > 0.50)
                if cols.size and cols[-1] < upright.width * 0.70:
                    shift = min(upright.width // 2, upright.width - 1 - int(cols[-1]))
                    x0, y0, x1, y1 = box
                    aligned = canvas.crop((x0 - shift, y0, x1 - shift, y1))
                    retry = classify_one(aligned)
                    if (retry and retry[0][1] >= 0.75
                            and retry[0][0] in {lab for lab, _ in ranked[:3]}):
                        ranked, upright = retry, aligned
            if (seat in ("left", "right") and OCCUPANCY_MIN <= occ < 0.55
                    and ranked and ranked[0][1] < LOW_CONF and _glowing_tile_edge(upright)):
                slots.append(RiverSlot(seat, idx, row, col, box, upright, 0.0, []))
                continue
            # 下家立直横牌拉宽本行。原格可能同时切到前一张的右半部分。
            # 仅在两次向右偏移识别一致、且新牌名也在原候选中时采用。
            if (seat == "right" and ranked and ranked[0][1] < LOW_CONF
                    and any(s.row == row and s.sideways for s in slots)):
                x0, y0, x1, y1 = box
                offsets = (round(upright.width*.21), round(upright.width*.30))
                if x1 + offsets[1] <= canvas.width:
                    crops = [canvas.crop((x0+dx, y0, x1+dx, y1)) for dx in offsets]
                    first, second = (classifier.classify_many(crops)
                                     if isinstance(classifier, TileClassifier)
                                     else map(classify_one, crops))
                    if (first and second and first[0][0] == second[0][0]
                            and min(first[0][1], second[0][1]) >= .70
                            and first[0][0] in {lab for lab, _ in ranked[:3]}):
                        ranked, upright = max(zip((first, second), crops),
                                              key=lambda pair: pair[0][0][1])
            if (ranked and ((ranked[0][0] in ("2p", "F") and ranked[0][1] < 0.85
                             and has_four_dots(upright))
                            or (ranked[0][0] == "5p" and ranked[0][1] < LOW_CONF
                                and _four_instead_of_five(upright)))):
                ranked = [("4p", float(ranked[0][1]))] + [
                    item for item in ranked[1:] if item[0] != "4p"]
            elif (ranked and ranked[0][0] == "2p" and ranked[0][1] < LOW_CONF
                    and (_two_wide_dot_rows(upright)
                         or (idx == recheck and _two_wide_dot_rows(upright, 150)))):
                # 透视使同排两个筒连在一起。提高对比度后二次分类也
                # 支持四筒时才换牌名，保留这次分类的实际置信度。
                retry = classify_one(upright.point(lambda v: (v - 125) * 5 + 125))
                if retry and retry[0][0] == "4p":
                    ranked = retry
            elif (ranked and ranked[0][0] in ("1p", "F") and ranked[0][1] < LOW_CONF
                  and seat in ("left", "right") and _two_wide_dot_rows(upright, 150)):
                # 发光时黑色筒纹变浅，牌脚和边框又容易被当作字牌笔画。
                # 去掉边缘后让分类器复核，不能仅凭宽度改牌名。
                w, h = upright.size
                inner = (w // 12, h // 10, w - w // 12, h - h // 10)
                face = Image.new("RGB", upright.size, "white")
                face.paste(upright.crop(inner).convert("L").point(
                    lambda v: (v - 150) * 6 + 128), inner)
                retry = classify_one(face)
                if retry and retry[0][0] == "4p" and retry[0][1] >= 0.35:
                    ranked = retry
            # 四筒旋转后仍是两行两列，按竖牌分类也可能十分确定。
            four_dots = bool(ranked and ranked[0][0] == "4p")
            check_rotation = not ranked or ranked[0][1] < SIDEWAYS_CHECK_BELOW
            # 白板无方向纹理，横放时按竖牌分类也有接近 1 的置信度。
            blank = bool(ranked and ranked[0][0] == "P")
            nine = (seat == "top" and ranked and ranked[0][0] in ("6p", "9p")
                    and _upright_nine(upright))
            if nine:
                ranked = [("9p", ranked[0][1])] + [v for v in ranked[1:] if v[0] != "9p"]
            elif check_rotation or four_dots or blank:
                side = sideways_crop(canvas, seat, col, row)
                if (side is not None and blank and not check_rotation
                        and side.width >= 1.35 * side.height
                        and side.width >= 1.10 * upright.width):
                    rotated = side.rotate(90, expand=True)
                    retry = classify_one(rotated)
                    if retry and retry[0][0] == "P" and retry[0][1] >= 0.9:
                        sideways, upright = True, rotated
                elif (side is not None and four_dots and ranked[0][1] >= LOW_CONF
                        and side.width >= 1.35 * side.height and has_four_dots(side)):
                    # 用完整横牌复核四个筒纹，保留原牌名和分数。旋转后的
                    # 紧裁图有时会把上下相邻的筒纹粘在一起，误认成二筒。
                    sideways = True
                    upright = side.rotate(90, expand=True)
                elif side is not None and check_rotation:
                    best = None
                    for ang in (90, -90):
                        cand = side.rotate(ang, expand=True)
                        r = classify_one(cand)
                        if r and (best is None or r[0][1] > best[0][0][1]):
                            best = (r, cand)
                    if best is not None:
                        r = best[0]
                        top1 = r[0][1] if r else 0.0
                        margin = top1 - (r[1][1] if len(r) > 1 else 0.0)
                        # 横牌形状已由 sideways_crop 证实；旋转后的牌名即使
                        # 绝对置信度不如竖直误读（0.66 对误认 F 的 0.78），
                        # 只要候选本身明确（与第二名拉开间隔）就应采用。
                        if top1 >= SIDEWAYS_MIN_SCORE and margin >= 0.12:
                            ranked, upright = best[0], best[1]
                            sideways = True
        slots.append(RiverSlot(seat, idx, row, col, box, upright, occ, ranked,
                               sideways=sideways, upright_image=upright_base))
    return canvas, slots


def read_river_grid(
    img: Image.Image,
    templates: list[tiles.Template] | None = None,
    topk: int = 3,
    classifier=None,
    previous: dict[str, list[RiverSlot]] | None = None,
    cache: dict | None = None,
    recheck: dict[str, int] | None = None,
) -> dict[str, list[RiverSlot]]:
    """读四家牌河，返回每家按出牌顺序排列的槽位。

    ``previous`` 是上一帧的结果时，画面没有变化的占用槽位直接复用上次
    的分类，只为新增/变化的槽位运行 CNN。空槽位恢复正常后第一次仍会
    重新分类。
    """
    prev = previous or {}
    recheck = recheck or {}
    out: dict[str, list[RiverSlot]] = {}
    changed = {}
    for seat in SEATS:
        signature = _river_signature(img, seat) if cache is not None else None
        cached = cache.get(seat) if cache is not None else None
        if cached is not None and prev.get(seat) is cached[1] and len(cached) == 4:
            old_sig, slots, old_canvas, age = cached
            if (seat not in recheck and age < 60 and signature.shape == old_sig.shape
                    and float(np.abs(signature - old_sig).mean()) <= _SIG_MAX_MAD):
                cache[seat] = (old_sig, slots, old_canvas, age + 1)
                out[seat] = slots
                continue
            if age >= 60:
                old_canvas = None
        else:
            old_canvas = None
        changed[seat] = signature, old_canvas

    parallel = cache is not None and len(changed) > 1
    jobs = {seat: _RECTIFIER.submit(rectify_river, img, seat)
            for seat in changed} if parallel else {}
    for seat, (signature, old_canvas) in changed.items():
        canvas, slots = read_river_slots(
            img, seat, templates, topk, classifier, previous=prev.get(seat),
            canvas=jobs[seat].result() if parallel else None,
            previous_canvas=old_canvas, recheck=recheck.get(seat))
        out[seat] = slots
        if cache is not None:
            cache[seat] = (signature, slots, canvas, 0)
    return {seat: out[seat] for seat in SEATS}
