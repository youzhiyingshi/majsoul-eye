"""extract.py —— 把局面里所有需要的信息切成图片，不做识别。

产出（默认 out/extract/）：
    hand/           自家手牌 13 张 + 摸牌（分开）
    melds/<座位>/   副露，每张牌单独一张，按顺序编号；横置的那张记在 manifest 里
    rivers/<座位>/  牌河，每张牌单独一张，按出牌顺序编号；立直宣言牌记在 manifest 里
    dora/           宝牌指示牌，每张一张
    info/           分数、场次、本场、立直棒、自风（整块截图，不做切分）
    manifest.json   每张图的来源、是否横置、所属组

几个专门处理的坑：
  · 四家的牌朝向不同：自家/对家是竖的，上家/下家是横的（旋转 90°）
  · 立直宣言牌 / 鸣牌那张是"转过来"的，方向和该座位常规朝向差 90°
  · 暗杠：4 张里只有中间 2 张亮着，两端是牌背 → 要把整组框出来
  · 别家门清时，副露区里可能扫到牌背的高光白条 → 用形状过滤掉
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from ..paths import REPO_ROOT
from . import detect, layout

ROOT = REPO_ROOT
OUT_DIR = ROOT / "out" / "extract"

#: 每个座位：牌河区域名、副露区域名、牌河的"宽"沿哪个轴、行/列是否反向、
#: 常规牌是"竖"还是"横"（决定怎么判断立直横置）
SEATS = {
    "self": dict(river="SELF_RIVER_AREA", meld="SELF_MELD_AREA",
                 axis="y", rev_rows=False, rev_cols=False, normal="portrait",
                 meld_axis="x"),
    "top": dict(river="TOP_RIVER_AREA", meld="TOP_MELD_AREA",
                axis="y", rev_rows=True, rev_cols=True, normal="portrait",
                meld_axis="x"),
    "left": dict(river="LEFT_RIVER_AREA", meld="LEFT_MELD_AREA",
                 axis="x", rev_rows=True, rev_cols=False, normal="landscape",
                 meld_axis="y"),
    "right": dict(river="RIGHT_RIVER_AREA", meld="RIGHT_MELD_AREA",
                  axis="x", rev_rows=False, rev_cols=True, normal="landscape",
                  meld_axis="y"),
}

#: 牌的宽高比合理范围。超出这个范围的多半是牌背高光条、UI 边框之类。
ASPECT_RANGE = (0.35, 3.2)

#: 屏幕底部整条（自家手牌 + 自家副露都在这一带）。
#: 手牌和副露是两部分但位置会互相挤，所以统一在这条带里找牌，再按大小分区。
SELF_BOTTOM_ROI = layout.Rect(0.10, 0.82, 0.85, 0.19)

#: 每个座位的副露**朝外**方向：暗杠盖着的那张在这个方向上，比亮着的牌更靠外。
#: 自家副露在手牌左边 ⇒ 往外是左；对家在最上 ⇒ 往外是右（他自己视角的远端正对我们右侧）
MELD_OUTWARD = {"self": "left", "top": "right", "left": "up", "right": "down"}


def sample_tileback_color(img: Image.Image):
    """从**宝牌区**取牌背的主色。

    雀魂可以换牌背皮肤，写死成某个 RGB 迟早失效。
    左上角宝牌/供托面板里那几张红色图标用的就是当前牌背的配色，
    所以直接从那里采样 —— 换皮肤也跟着变。
    """
    import numpy as np

    x0, y0, x1, y1 = _area_box(img, layout.DORA_AREA)[0].to_pixels(*img.size)
    a = np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mask = (r > 110) & (r < 240) & (g < 115) & (b < 115) & (r - g > 45) & (r - b > 40)
    if int(mask.sum()) < 60:
        return None
    px = a[mask]
    return tuple(int(v) for v in np.median(px, axis=0))


def tileback_mask_color(img: Image.Image, color, tol: int = 48):
    """按采样到的牌背主色生成掩码。"""
    import cv2
    import numpy as np

    if color is None:
        return None
    if not img.width or not img.height:
        return np.zeros((img.height, img.width), dtype=bool)
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    lo = tuple(int(c) - tol for c in color)
    hi = tuple(int(c) + tol for c in color)
    return cv2.inRange(np.asarray(rgb), lo, hi) != 0


@dataclass
class Piece:
    file: str
    x: int
    y: int
    w: int
    h: int
    rotated: bool = False
    group: int = 0
    note: str = ""


def _cream_ratio(img: Image.Image, box: detect.Box) -> float:
    """框里"米白牌面像素"的占比。

    牌面是米白底 + 彩色笔画，所以米白占比一般在 0.5 以上；
    玩家头像、牌背（红）、UI 面板都远低于这个值 —— 用它把误检滤掉。
    """
    crop = img.crop((box.x0, box.y0, box.x1, box.y1))
    mask = detect.tile_mask(crop)
    return float(mask.mean()) if mask.size else 0.0


def _ink_ratio(img: Image.Image, box: detect.Box) -> float:
    """框里"笔画像素"的占比（彩色 or 深色）。

    用来滤掉**纯白空块** —— 牌背朝上时是一整块米白，没有任何笔画。
    真实的牌都有字/图案，笔画占比一般在 3% 以上。
    """
    import numpy as np

    a = np.asarray(img.crop((box.x0, box.y0, box.x1, box.y1)).convert("RGB"), dtype=np.int16)
    lum = a.mean(axis=2)
    chroma = a.max(axis=2) - a.min(axis=2)
    ink = (chroma > 40) | (lum < 110)
    return float(ink.mean()) if ink.size else 0.0


def _area_box(img: Image.Image, area):
    """区域（Rect 或 Quad）→ (外接矩形, 可选的多边形掩码)。"""
    W, H = img.size
    if isinstance(area, layout.Quad):
        p = area.to_pixels(W, H)
        xs = [p[0], p[2], p[4], p[6]]
        ys = [p[1], p[3], p[5], p[7]]
        bbox = layout.Rect(min(xs) / W, min(ys) / H,
                           (max(xs) - min(xs)) / W, (max(ys) - min(ys)) / H)
        return bbox, detect.quad_mask(p, W, H)
    return area, None


def _blocks(img: Image.Image, area_name: str, cream_min: float = 0.45,
            ink_min: float = 0.0, with_backs: bool = False) -> list[detect.Box]:
    area = getattr(layout, area_name)
    return _blocks_rect(img, area, cream_min, ink_min, with_backs)


def _find_in(img: Image.Image, area):
    """在区域里找牌块 —— **先裁图再算掩码**。

    性能要点：`tile_mask` 是逐像素运算，在全图 1920x1080（2 兆像素）上跑一次
    要 80~100ms。以前每个区域都在全图上算一遍，光这一项就吃掉 1.5 秒。
    先裁到区域（通常只有全图的 1/5 左右），再算掩码，快好几倍。
    """
    bbox, quad = _area_box(img, area)
    x0, y0, x1, y1 = bbox.to_pixels(*img.size)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []

    crop = img.crop((x0, y0, x1, y1))
    mask = detect.tile_mask(crop)
    if quad is not None:
        mask = mask & quad[y0:y1, x0:x1]

    found = detect.find_blocks(crop, layout.Rect(0, 0, 1, 1), mask=mask, ref_width=img.width)
    return [detect.Box(b.x0 + x0, b.y0 + y0, b.x1 + x0, b.y1 + y0) for b in found]


def _blocks_rect(img: Image.Image, area, cream_min: float = 0.45,
                 ink_min: float = 0.0, with_backs: bool = False) -> list[detect.Box]:
    boxes = _find_in(img, area)
    if len(boxes) >= 3:
        areas = sorted(b.width * b.height for b in boxes)
        med = areas[len(areas) // 2]
        boxes = [b for b in boxes if b.width * b.height >= med * 0.35]
    # 形状过滤：又细又长的多半是牌背高光 / UI 线
    boxes = [b for b in boxes
             if ASPECT_RANGE[0] <= b.width / max(1, b.height) <= ASPECT_RANGE[1]
             and b.width >= 20 and b.height >= 20]
    # 内容过滤：必须"大部分是米白牌面"，否则是头像/牌背/面板
    boxes = [b for b in boxes if _cream_ratio(img, b) >= cream_min]

    # 暗杠两端是**盖着的牌**（红底金纹），米白判据一定扫不到。
    # 单独用牌背颜色再找一遍补上，否则一组杠只切到中间亮的两张。
    if with_backs:
        bbox, quad = _area_box(img, area)
        back_full = detect.tileback_mask(img)
        if quad is not None:
            back_full = back_full & quad
        backs = detect.find_blocks(img, bbox, mask=back_full)
        if backs:
            ref = sorted(b.width * b.height for b in boxes)[len(boxes) // 2] if boxes else 0
            backs = [b for b in backs
                     if 20 <= b.width and 20 <= b.height
                     and ASPECT_RANGE[0] <= b.width / max(1, b.height) <= ASPECT_RANGE[1]
                     and (ref == 0 or b.width * b.height >= ref * 0.30)]
            boxes = boxes + backs

    # 注意：**默认不做"笔画占比"过滤** —— 白板是一张几乎空白的牌，
    # 按笔画过滤会把白板一起滤掉（实测对家 4 张白板全丢）。
    # 真正的暗牌（牌背朝上）是深红色，已经被上面的 cream 判据挡掉了。
    if ink_min > 0:
        boxes = [b for b in boxes if _ink_ratio(img, b) >= ink_min]
    return boxes


def _rows(boxes: list[detect.Box], axis: str, want: int = 3) -> list[list[detect.Box]]:
    if axis == "y":
        return detect.group_rows(boxes, want_rows=want)
    swapped = [detect.Box(b.y0, b.x0, b.y1, b.x1) for b in boxes]
    rows = detect.group_rows(swapped, want_rows=want)
    return [sorted((detect.Box(b.y0, b.x0, b.y1, b.x1) for b in row), key=lambda b: b.y0)
            for row in rows]


def _is_rotated(box: detect.Box, median_ratio: float) -> bool:
    """和"该座位大多数牌"的宽高比中位数比，偏离 30% 以上就算横置。

    不能用绝对判断（w>h），因为侧家的牌本来横躺、上下家的牌本来竖着，
    而且不同座位牌的大小也不一样。
    """
    if median_ratio <= 0 or box.height == 0:
        return False
    ratio = box.width / box.height
    return ratio > median_ratio * 1.3 or ratio < median_ratio / 1.3


def _median_ratio(boxes: list[detect.Box]) -> float:
    if not boxes:
        return 1.0
    rs = sorted(b.width / max(1, b.height) for b in boxes)
    return rs[len(rs) // 2]


def _overlaps(a: detect.Box, others: list[detect.Box], tol: int = 4) -> bool:
    """a 和 others 里任意一个有明显重叠就算撞上。"""
    for b in others:
        ix = min(a.x1, b.x1) - max(a.x0, b.x0)
        iy = min(a.y1, b.y1) - max(a.y0, b.y0)
        if ix > tol and iy > tol:
            return True
    return False


def _save(img: Image.Image, box, path: Path, rotate: bool) -> None:
    """把一块牌原样裁出来保存。

    **不做任何旋转/缩放** —— 牌在原图里是什么朝向，存下来就是什么朝向。
    后面识图时要靠"这张牌是竖的还是横的"来判断是不是鸣牌/立直那张，
    所以原始朝向必须保留下来。`rotate` 只作为 manifest 里的元信息记录。
    """
    img.crop((box.x0, box.y0, box.x1, box.y1)).save(path)


def extract_river(img: Image.Image, seat: str, out: Path) -> list[Piece]:
    cfg = SEATS[seat]
    d = out / "rivers" / seat
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()

    boxes = _blocks(img, cfg["river"])
    rows = _rows(boxes, cfg["axis"], want=3)
    if cfg["rev_rows"]:
        rows = rows[::-1]

    pieces: list[Piece] = []
    seq = 0
    for row in rows:
        ordered = row[::-1] if cfg["rev_cols"] else row
        for box in ordered:
            seq += 1
            name = f"{seq:02d}.png"
            _save(img, box, d / name, rotate=False)
            pieces.append(Piece(
                file=f"rivers/{seat}/{name}", x=box.x0, y=box.y0,
                w=box.width, h=box.height, rotated=False,
                note="",
            ))
    return pieces


def _cluster_melds(boxes: list[detect.Box], axis: str) -> list[list[detect.Box]]:
    """把副露按"挨得近"分组，每组 3~4 张。"""
    if not boxes:
        return []
    key = (lambda b: b.center[1]) if axis == "y" else (lambda b: b.center[0])
    ordered = sorted(boxes, key=key)
    gaps = [key(b) - key(a) for a, b in zip(ordered, ordered[1:])]
    gap_thr = (sorted(gaps)[len(gaps) // 2] * 1.9) if gaps else 1e9

    groups: list[list[detect.Box]] = [[ordered[0]]]
    for a, b in zip(ordered, ordered[1:]):
        if key(b) - key(a) > gap_thr:
            groups.append([b])
        else:
            groups[-1].append(b)
    return groups


def _extend_for_kan(boxes: list[detect.Box], axis: str = "x"):
    """返回 (牌位列表, 是否暗杠)。

    副露区只找到 **2 张**亮牌时判为**暗杠**，两端各补一个牌位。

    为什么用"2 张"判定（而不是看牌背颜色）：
        吃 / 碰 / 明杠 → 亮着 3 张（明杠是 1 背 + 3 面）
        暗杠           → 亮着 2 张（两端各盖 1 张）
    所以"恰好 2 张"就是暗杠。补牌位只用**邻居的牌距**（纯几何），
    和牌背长什么样无关 —— 雀魂能换牌背皮肤，靠颜色认一定不可靠。
    """
    if len(boxes) != 2:
        return boxes, False
    a, b = sorted(boxes, key=lambda k: k.x0 if axis == "x" else k.y0)
    if axis == "x":
        pitch = b.center[0] - a.center[0]
        if pitch <= 4:
            return boxes, False
        return [detect.Box(int(a.x0 - pitch), a.y0, int(a.x1 - pitch), a.y1),
                a, b,
                detect.Box(int(b.x0 + pitch), b.y0, int(b.x1 + pitch), b.y1)], True
    pitch = b.center[1] - a.center[1]
    if pitch <= 4:
        return boxes, False
    return [detect.Box(a.x0, int(a.y0 - pitch), a.x1, int(a.y1 - pitch)),
            a, b,
            detect.Box(b.x0, int(b.y0 + pitch), b.x1, int(b.y1 + pitch))], True


def _keep_main_run(boxes, axis: str, factor: float = 4.0):
    """丢掉**离群块**：和最近邻居都隔得老远的，多半不是这副露的牌。

    典型来源是**别家手牌侧面的白色厚度**被误检成牌 —— 侧着看会露出一条
    33px 宽的白边，米白占比照样达标，但离副露排很远（实测 350px+）。

    ⚠️ 不能用"切段取最长"：暗杠的牌背夹在中间，亮牌之间本来就会空出
    2 个牌位（实测 111~150px），切段会把一条完整的副露排切碎
    （上家四暗杠就是这么从 16 张变成 4 张的）。
    改用"和最近邻居的距离"判断：正常相邻 33~54px、离群 350px+，区分度很大。
    """
    if len(boxes) <= 3:
        return boxes
    horiz = axis == "x"
    s = sorted(boxes, key=(lambda b: b.x0) if horiz else (lambda b: b.y0))
    key = (lambda b: b.center[0]) if horiz else (lambda b: b.center[1])
    sizes = [(b.width if horiz else b.height) for b in s]
    med = sorted(sizes)[len(sizes) // 2]
    thr = med * factor

    keep = []
    for i, b in enumerate(s):
        prev_d = abs(key(b) - key(s[i - 1])) if i > 0 else 1e9
        next_d = abs(key(s[i + 1]) - key(b)) if i < len(s) - 1 else 1e9
        if min(prev_d, next_d) <= thr:
            keep.append(b)
    return keep


def extract_melds(img: Image.Image, seat: str, out: Path | None,
                  hand_boxes: list[detect.Box] | None = None,
                  subdir: str | None = None, *, save: bool = True) -> list[Piece]:
    """副露：**永远只有一排**（加杠那种叠放的情况以后单独处理）。

    牌背颜色从宝牌区采样，所以换皮肤也能认。扫描时会往"朝外"方向
    多找一个牌位 —— 暗杠盖着的那张比亮着的牌更靠外，ROI 卡太紧会切掉。

    `save=False` 时只**数**不落盘，返回的 Piece 里 file 为空。
    这条是给实时链路用的：每一帧都要知道"这家现在几副露"，
    存 PNG 会拖垮帧率（实测 3 家 × 8Hz 就是每秒 90 个文件）。
    """
    cfg = SEATS[seat]
    rel = subdir or f"melds/{seat}"
    d = out / rel if (save and out is not None) else None
    if d is not None:
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.png"):
            f.unlink()

    back_color = sample_tileback_color(img)
    boxes = _blocks(img, cfg["meld"], with_backs=False)
    # 自家的副露区和手牌区重叠 —— 把已经算作手牌的框剔掉，否则会把手的牌当成副露
    if hand_boxes:
        boxes = [b for b in boxes if not _overlaps(b, hand_boxes)]
    if not boxes:
        return []

    # 一个副露最少有 **2 张亮牌**：
    #   吃 / 碰 / 明杠 → 3 张亮
    #   暗杠          → 2 张亮 + 2 张背
    # 亮牌不足 2 张说明这块根本不是副露，而是别家**盖着的手牌**
    # （门清时整排都是红牌背，颜色和暗杠的牌背一样，光看颜色分不出来）。
    # _blocks 已按 0.45 的牌面占比过滤过。
    if len(boxes) < 2:
        return []

    axis = cfg["meld_axis"]
    key = (lambda b: b.center[0]) if axis == "x" else (lambda b: b.center[1])
    ordered = sorted(boxes, key=key)
    ordered = _keep_main_run(ordered, axis)

    # 暗杠可能夹在副露排中间（吃/碰 + 暗杠 + 碰 这种混合），
    # 只在两端找是不够的 —— 整排的**包围盒**里所有牌背都要找出来，
    # 再和亮牌按位置合并。
    ordered = _merge_backs(img, ordered, cfg["meld_axis"], back_color)

    pieces: list[Piece] = []
    # 暗杠只翻出中间两张同牌明牌、两端牌背没被补出来时，这里只有 2 块。
    # 不能像旧版那样把 <3 一律丢掉：那会让实时副露快照永远看不到“只有两张
    # 明牌的暗杠”，也让 resolve_opponent_ankan_pair 的兜底永远走不到。
    # 别家手牌的白色棱边会混进来，但那由 hand_boxes（实时链路按手牌稳定
    # 范围传入）剔除；单独调用本函数时保留 2 块，交给上层用牌名/增量判断。
    # 只有 1 块肯定不够一组副露。
    if len(ordered) < 2:
        return []
    for i, box in enumerate(ordered):
        name = f"{i:02d}.png"
        if save and d is not None:
            _save(img, box, d / name, rotate=False)
        is_back = _cream_ratio(img, box) < 0.45
        pieces.append(Piece(file=("" if not (save and d is not None) else f"{rel}/{name}"),
                            x=box.x0, y=box.y0,
                            w=box.width, h=box.height, rotated=False,
                            group=i // 3,
                            note="牌背（盖着的）" if is_back else ""))
    return pieces


def _merge_backs(img: Image.Image, ordered, axis: str, color):
    """沿副露排布轴**逐格递推**，把盖着的牌补进来。

    为什么不能用包围盒 + 全局牌距：
    侧家的副露是**斜向透视**的竖排，越靠近观察者牌越大（实测 57px → 103px），
    牌距也跟着变大。用一个全局中位数去套，中间那些格子全对不上，
    实测 16 张只切到 9 张。
    所以这里改成：相邻两张之间按**局部间距**均分出几个格子，逐格验颜色；
    两端也按**端头那张自己的尺寸**往外递推。
    """
    if color is None or not ordered:
        return ordered

    horiz = axis == "x"
    ordered = sorted(ordered, key=(lambda b: b.x0) if horiz else (lambda b: b.y0))

    # 只在**这一排的包围盒 + 余量**里算牌背掩码。
    # tileback_mask_color 是全图逐像素运算（2 兆像素约 60~80ms），
    # 每个副露区在全图上算一遍就吃掉 200ms+；裁到局部只要十几毫秒。
    pad = int(max(max(b.width, b.height) for b in ordered) * 2.2) + 8
    cx0 = max(0, min(b.x0 for b in ordered) - pad)
    cy0 = max(0, min(b.y0 for b in ordered) - pad)
    cx1 = min(img.width, max(b.x1 for b in ordered) + pad)
    cy1 = min(img.height, max(b.y1 for b in ordered) + pad)
    crop = img.crop((cx0, cy0, cx1, cy1))
    mask = tileback_mask_color(crop, color)
    if mask is None:
        return ordered

    def is_back(box) -> bool:
        lx0, ly0 = int(box.x0 - cx0), int(box.y0 - cy0)
        lx1, ly1 = int(box.x1 - cx0), int(box.y1 - cy0)
        if lx0 < 0 or ly0 < 0 or lx1 > mask.shape[1] or ly1 > mask.shape[0]:
            return False
        sub = mask[ly0:ly1, lx0:lx1]
        return sub.size > 0 and float(sub.mean()) >= 0.20

    def size_of(box) -> float:
        return box.width if horiz else box.height

    def shift(box, d) -> detect.Box:
        dx, dy = (d, 0) if horiz else (0, d)
        return detect.Box(int(box.x0 + dx), int(box.y0 + dy),
                          int(box.x1 + dx), int(box.y1 + dy))

    out = [ordered[0]]
    for a, b in zip(ordered, ordered[1:]):
        gap = ((b.center[0] - a.center[0]) if horiz else (b.center[1] - a.center[1]))
        slot = (size_of(a) + size_of(b)) / 2
        k = int(round(gap / slot)) - 1 if slot > 4 else 0
        for i in range(1, max(0, k) + 1):
            t = i / (k + 1)
            cx = a.center[0] + (b.center[0] - a.center[0]) * t
            cy = a.center[1] + (b.center[1] - a.center[1]) * t
            w = int(size_of(a) + (size_of(b) - size_of(a)) * t)
            if horiz:
                cand = detect.Box(int(cx - w / 2), a.y0, int(cx + w / 2), a.y1)
            else:
                cand = detect.Box(a.x0, int(cy - w / 2), a.x1, int(cy + w / 2))
            if is_back(cand):
                out.append(cand)
        out.append(b)

    # 两端往外递推。步长用**端头的实测牌距**而不是牌高 ——
    # 侧家斜排时牌在轴上会互相压住，牌距明显小于牌高（实测 36 vs 42），
    # 用牌高当步长会越走越偏，端头那张牌背就找不到。
    def local_pitch(a, b) -> float:
        return abs((b.center[0] - a.center[0]) if horiz else (b.center[1] - a.center[1]))

    for end_idx, sign in ((0, -1), (-1, +1)):
        if len(out) >= 2:
            pair = (out[0], out[1]) if sign < 0 else (out[-1], out[-2])
            step = local_pitch(*pair)
        else:
            step = size_of(out[end_idx]) * 0.86
        ref = out[end_idx]
        for _ in range(2):
            cand = shift(ref, sign * step)
            if not is_back(cand):
                break
            nxt = local_pitch(cand, ref)
            if nxt > 4:
                step = nxt
            if sign < 0:
                out.insert(0, cand)
            else:
                out.append(cand)
            ref = cand

    return sorted(out, key=(lambda b: b.x0) if horiz else (lambda b: b.y0))


def locate_own_hand(img: Image.Image):
    """定位自家手牌区，不写任何文件。

    返回 ``(big, drawn_idx, meld_boxes)``：
      · big        手牌区里较大的一堆（含摸牌位）
      · drawn_idx  big 中哪一张是独立摸牌；没有则为 None
      · meld_boxes 较小的一堆，已合并暗杠牌背

    实时链路每帧都会调用这里，所以先和磁盘落图拆开。规则沿用原来的
    高度分区 + 摸牌位间距判据，保证离线切图和在线识别一致。
    """
    boxes = _blocks_rect(img, SELF_BOTTOM_ROI, with_backs=False)
    boxes = sorted(boxes, key=lambda b: b.x0)
    if not boxes:
        return [], None, []

    heights = sorted(b.height for b in boxes)
    big = [b for b in boxes]
    small: list[detect.Box] = []
    if heights[0] > 0 and heights[-1] / heights[0] > 1.4:
        thr = (heights[0] + heights[-1]) / 2
        big = [b for b in boxes if b.height > thr]
        small = [b for b in boxes if b.height <= thr]

    # 花色图案（例如一筒中央的大圆、白板内部纹理）可能被切成一个高度较小
    # 的块，被后续的高度分区误当成副露。副露牌位于手牌之外，不会以中心
    # 落在某张手牌框内部；先剔除这类“牌内装饰块”。
    if small and big:
        small = [
            s for s in small
            if not any(
                b.x0 <= (s.x0 + s.x1) / 2 <= b.x1
                and b.y0 <= (s.y0 + s.y1) / 2 <= b.y1
                for b in big)
        ]

    # 摸到的那张 = 和前面**明显拉开一段距离**的最后一张。
    # 没拉开就说明现在没摸牌（不是自己的回合，或者刚打完），
    # 那就全部算手牌 —— 不能默认"最后一张一定是摸的"。
    #
    # 阈值实测：正常牌距 92px，摸牌拉开到 122px（1.33 倍）。
    # 所以倍数取 1.20、再要求绝对多出 12px 以上，两个条件都满足才算摸牌。
    # （只用 1.35 会漏掉 122/92=1.33 这种，只用倍数又会被 1~2px 的抖动误触发。）
    drawn_idx = None
    if len(big) >= 2:
        pitch = [b.x0 - a.x0 for a, b in zip(big, big[1:])]
        med_pitch = sorted(pitch)[len(pitch) // 2]
        if (med_pitch > 0 and pitch[-1] > med_pitch * 1.20
                and pitch[-1] - med_pitch >= 12):
            drawn_idx = len(big) - 1

    # 副露那堆在切图前先合并牌背（暗杠两端）。
    small = _merge_backs(img, small, "x", sample_tileback_color(img))
    # 默认橙色牌背与宝牌栏采样到的深红色可能不同。仅当两张明牌的
    # 左右各有一张橙色牌背时，才补成完整的暗杠。
    if len(small) == 2:
        full = _merge_backs(img, small, "x", (255, 161, 43))
        if len(full) == 4 and full[1:3] == small:
            small = full
    return big, drawn_idx, small


def extract_hand(img: Image.Image, out: Path) -> list[Piece]:
    """自家手牌 —— 分三类存放：

        hand/concealed/00..12.png   手里的牌
        hand/drawn.png              摸到的那 1 张
        hand/melds/                 副露的牌（由 extract_self_melds 填）

    ⚠️ 不能用固定 13 格去切：有副露时手牌只有几张，会整体右移，
    固定格子会切到空气或者串到副露上。改成**先找到所有牌，再按大小分区**：
    雀魂里手牌画得比副露大（实测手牌 89x141、副露 75x86），
    高度差 1.4 倍以上就拆成两堆。
    """
    d = out / "hand" / "concealed"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()
    (out / "hand" / "melds").mkdir(parents=True, exist_ok=True)

    big, drawn_idx, small = locate_own_hand(img)
    if not big:
        return [], []

    pieces: list[Piece] = []
    for i, b in enumerate(big):
        if i == drawn_idx:
            target = out / "hand" / "drawn.png"
            img.crop((b.x0, b.y0, b.x1, b.y1)).save(target)
            pieces.append(Piece(file="hand/drawn.png", x=b.x0, y=b.y0,
                                w=b.width, h=b.height, note="摸到的牌"))
        else:
            name = f"{i:02d}.png"
            img.crop((b.x0, b.y0, b.x1, b.y1)).save(d / name)
            pieces.append(Piece(file=f"hand/concealed/{name}", x=b.x0, y=b.y0,
                                w=b.width, h=b.height))

    # 没摸牌时把上一次留下的 drawn.png 删掉，免得下游读到过期文件
    stale = out / "hand" / "drawn.png"
    if drawn_idx is None and stale.exists():
        stale.unlink()

    meld_pieces = extract_self_melds(img, out, small)
    return pieces, meld_pieces


def extract_self_melds(img: Image.Image, out: Path, boxes: list[detect.Box],
                       is_kan: bool = False) -> list[Piece]:
    """自家副露：直接接收 extract_hand 分出来的"小牌"那堆。"""
    rel = "hand/melds"
    d = out / rel
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()
    # 副露最少 3 张（吃/碰 3、杠 4）。不足 3 张的多半是手牌边缘被误分到小牌那堆。
    if len(boxes) < 3:
        return []

    pieces: list[Piece] = []
    for i, b in enumerate(boxes):
        name = f"{i:02d}.png"
        img.crop((b.x0, b.y0, b.x1, b.y1)).save(d / name)
        pieces.append(Piece(file=f"{rel}/{name}", x=b.x0, y=b.y0,
                            w=b.width, h=b.height, group=i // 3,
                            note="牌背（暗杠两端，盖着的）" if is_kan and i in (0, len(boxes) - 1) else ""))
    return pieces


def tiles_occupancy(img: Image.Image) -> float:
    x0, y0, x1, y1 = layout.SELF_DRAWN.to_pixels(*img.size)
    mask = detect.tile_mask(img.crop((x0, y0, x1, y1)))
    return float(mask.mean()) if mask.size else 0.0


def locate_dora(img: Image.Image) -> list[detect.Box]:
    """只定位（不写图）宝牌区的牌面块，按从左到右排序。"""
    return sorted(_blocks(img, "DORA_AREA"), key=lambda b: b.x0)


def extract_dora(img: Image.Image, out: Path) -> list[Piece]:
    d = out / "dora"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()

    boxes = locate_dora(img)
    pieces = []
    for i, box in enumerate(boxes, 1):
        name = f"{i:02d}.png"
        img.crop((box.x0, box.y0, box.x1, box.y1)).save(d / name)
        pieces.append(Piece(file=f"dora/{name}", x=box.x0, y=box.y0, w=box.width, h=box.height))
    return pieces


INFO_ITEMS = {
    "score_self": "SELF_SCORE_AREA",
    "score_top": "TOP_SCORE_AREA",
    "score_left": "LEFT_SCORE_AREA",
    "score_right": "RIGHT_SCORE_AREA",
    "round": "ROUND_AREA",
    "seat_wind": "SEAT_WIND_AREA",
    "honba": "HONBA_AREA",
    "riichi_stick": "RIICHI_STICK_AREA",
}


def extract_info(img: Image.Image, out: Path) -> list[Piece]:
    d = out / "info"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()

    W, H = img.size
    pieces = []
    for name, area_name in INFO_ITEMS.items():
        bbox, _ = _area_box(img, getattr(layout, area_name))
        x0, y0, x1, y1 = bbox.to_pixels(W, H)
        img.crop((x0, y0, x1, y1)).save(d / f"{name}.png")
        pieces.append(Piece(file=f"info/{name}.png", x=x0, y=y0, w=x1 - x0, h=y1 - y0))
    return pieces


def extract_all(img: Image.Image, out: Path = OUT_DIR) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[Piece]] = {}
    result["hand"], self_melds = extract_hand(img, out)
    hand_boxes = [detect.Box(p.x, p.y, p.x + p.w, p.y + p.h) for p in result["hand"]]
    for seat in SEATS:
        result[f"river_{seat}"] = extract_river(img, seat, out)
    result["meld_self"] = self_melds
    for seat in SEATS:
        if seat == "self":
            continue          # 自家的副露已经在 extract_hand 里按"大小分区"切好了
        result[f"meld_{seat}"] = extract_melds(img, seat, out, hand_boxes)
    result["dora"] = extract_dora(img, out)
    result["info"] = extract_info(img, out)

    manifest = {k: [asdict(p) for p in v] for k, v in result.items()}
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
    return result


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="把局面切成图片（不做识别）")
    ap.add_argument("--img", default=str(ROOT / "out" / "shot.png"))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    print(f"图像 {img.size}")
    res = extract_all(img, Path(args.out))

    for key, pieces in res.items():
        rot = sum(1 for p in pieces if p.rotated)
        extra = f"，其中 {rot} 张横置" if rot else ""
        print(f"  {key:14s} {len(pieces):2d} 张{extra}")
    print(f"\n全部输出到 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
