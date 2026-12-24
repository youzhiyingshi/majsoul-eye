"""副露区读取：把某一家已经亮出的副露牌拍成可比较的快照。

用途是给对家/上下家的鸣牌识别提供“鸣牌前后多了哪些明牌”的证据。
当前只负责读快照和做基本配对；真实的鸣牌类型判定还需要与牌河移除记录
以及手牌区收缩一起使用。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import extract, layout
from .river_grid import has_four_dots, highlight_mask
from .classifier import TileClassifier, load_classifier

#: 低于这个分类置信度的牌在快照里记为未知，避免把错误牌名当成新增牌。
KNOWN_MIN_SCORE = 0.55
# 左右两家的副露是斜向透视，真实牌名置信度可能只有 0.45~0.55。
SIDE_KNOWN_MIN_SCORE = 0.45

#: 各座位牌面在屏幕上的基准旋转角度，以及候选顺序（叫牌会再横置 90°）。
_ROTATION_ORDER = {
    "self": (0, 90, 270, 180),
    "right": (270, 0, 180, 90),
    "top": (180, 90, 270, 0),
    "left": (90, 0, 180, 270),
}
#: 副露区里“正常竖放”的牌朝向；被叫来的那张会再横置 90°。
_BASE_ROTATION = {"self": 0, "right": 270, "top": 180, "left": 90}
_EARLY_ACCEPT = 0.85
_BASE_TRUST_SCORE = 0.70
#: 同一家副露牌里，被叫来的牌相对本座基准多横置 90°，屏幕裁切框的
#: 宽高比会明显偏离同组其它牌。用中位宽高比的 1.35 倍作为判据。
_CALLED_RATIO_DEVIATION = 1.35


@dataclass
class MeldTile:
    label: str
    score: float
    box: tuple[int, int, int, int]
    known: bool
    back: bool = False


@dataclass
class MeldSnapshot:
    seat: str
    tiles: list[MeldTile]

    @property
    def total(self) -> int:
        """副露区所有可检测到的牌块数（含盖着的牌背）。"""
        return len(self.tiles)

    @property
    def known_counts(self) -> Counter:
        return Counter(t.label for t in self.tiles if t.known)

    @property
    def known_total(self) -> int:
        return sum(self.known_counts.values())

    @property
    def back_count(self) -> int:
        """盖着的牌背数量；暗杠/加杠的新组会包含牌背。"""
        return sum(1 for t in self.tiles if t.back)

    def added_since(self, prev: "MeldSnapshot") -> tuple[Counter, int]:
        """返回 (新增的已知牌名计数, 总牌块增量)。

        总牌块增量用来区分 3 张的吃碰和 4 张的杠；未知/牌背仍计入总增量，
        但不进入已知牌名计数。
        """
        # 旧牌块位置稳定时剔除整个旧组，避免旧横牌从未知变为已知后混入新组。
        if prev.total and self.total == prev.total + 3 and self.seat == prev.seat:
            def aligned(old, new):
                x, y, r, b = old.box
                u, v, w, h = new.box
                return (min(r-x, b-y) >= 10 and abs(x+r-u-w) <= 16
                        and abs(y+b-v-h) <= 16)
            if all(aligned(a, b) for a, b in zip(prev.tiles, self.tiles)):
                return Counter(t.label for t in self.tiles[prev.total:] if t.known), 3
        return (self.known_counts - prev.known_counts,
                self.total - prev.total)

    @classmethod
    def from_labels(cls, seat: str, labels: list[str], *,
                    total: int | None = None) -> "MeldSnapshot":
        """测试/调试用：直接由牌名构造快照。"""
        tiles = [MeldTile(label=lab, score=1.0, box=(0, 0, 1, 1),
                          known=lab != "?", back=lab == "?")
                 for lab in labels]
        if total is not None and total > len(tiles):
            tiles.extend(MeldTile("?", 0.0, (0, 0, 1, 1), False, True)
                         for _ in range(total - len(tiles)))
        return cls(seat, tiles)


def _base(tile: str) -> str:
    return tile[:2] if len(tile) == 3 and tile.endswith("r") else tile


def _restore_meld_faces(im: Image.Image, seat: str) -> None:
    """在分块前恢复被悬停染蓝的牌面，保留邻近正常牌与牌背。"""
    area = getattr(layout, extract.SEATS[seat]["meld"])
    box = area.as_rect().to_pixels(*im.size)
    a = np.array(im.crop(box), dtype=np.int16)
    blue = highlight_mask(a)
    if blue.sum() < im.width * im.height * 0.0001:
        return
    a[blue] = np.clip(a[blue] * (1.64, 1.21, 1.05), 0, 255)
    im.paste(Image.fromarray(a.astype(np.uint8)), box)


def read_meld_snapshot(img: Image.Image, seat: str, *,
                       classifier: TileClassifier | None = None,
                       min_score: float = KNOWN_MIN_SCORE,
                       hand_boxes=None) -> MeldSnapshot:
    """读取某家的副露区快照。

    ``hand_boxes`` 是当前该家手牌在画面里的包围盒（detect.Box 列表或
    (x0, y0, x1, y1) 元组）。副露区是标定的最大范围，会与别家的手牌区
    重叠；实时链路里手牌牌背/侧面的白色棱边比副露早出现，若不在副露区
    里剔除，快照增量和暗杠判断都会被这些“假副露牌”污染。传 None 时保持
    旧行为（只适合静态图或已知没有手牌重叠的座位）。
    """
    clf = classifier or load_classifier()
    im = img.convert("RGB")
    _restore_meld_faces(im, seat)
    boxes = None
    if hand_boxes:
        from .detect import Box

        boxes = []
        for item in hand_boxes:
            if item is None:
                continue
            if isinstance(item, Box):
                boxes.append(item)
            else:
                x0, y0, x1, y1 = (int(v) for v in item)
                boxes.append(Box(x0, y0, x1, y1))
    pieces = extract.extract_melds(im, seat, None, hand_boxes=boxes, save=False)
    ratios = sorted(
        p.w / max(1, p.h) for p in pieces
        if not (p.note and "牌背" in p.note))
    # 少于 3 个明牌块时无法用中位宽高比区分横置牌（例如暗杠只剩两张
    # 明牌 + 两张牌背），保持原来的基准朝向逻辑。
    median_ratio = ratios[len(ratios) // 2] if len(ratios) >= 3 else 0.0
    tiles: list[MeldTile] = []
    for p in pieces:
        box = (int(p.x), int(p.y), int(p.x + p.w), int(p.y + p.h))
        if p.note and "牌背" in p.note:
            tiles.append(MeldTile("?", 0.0, box, known=False, back=True))
            continue
        crop = im.crop(box)
        order = _ROTATION_ORDER.get(seat, (0, 90, 180, 270))
        base_angle = _BASE_ROTATION.get(seat, order[0])

        def _rank(angle):
            inp = crop if angle == 0 else crop.rotate(
                angle, expand=True, resample=Image.Resampling.BICUBIC)
            return list(clf(inp, topk=2))

        ratio = p.w / max(1, p.h)
        called_rotated = (
            median_ratio > 0
            and (ratio > median_ratio * _CALLED_RATIO_DEVIATION
                 or ratio < median_ratio / _CALLED_RATIO_DEVIATION))
        ranked_base = [] if called_rotated else _rank(base_angle)
        best_label, best_score = "?", 0.0
        if called_rotated:
            # 被叫来的那张牌相对本座基准多转 90°；基准角度读出的高置信度
            # 结果也是错的（实测右家横置 4p 在 270° 被读成 2p 0.75）。
            # 只在基准 ±90° 里取最高，不把基准角度的错误读数参与竞争。
            for angle in ((base_angle + 90) % 360,
                          (base_angle - 90) % 360):
                ranked = _rank(angle)
                if not ranked:
                    continue
                label, score = ranked[0][0], float(ranked[0][1])
                if score > best_score:
                    best_label, best_score = label, score
        elif ranked_base:
            best_label = ranked_base[0][0]
            best_score = float(ranked_base[0][1])
            # 侧家平放牌的框可能带入下方牌侧，尤其紧邻横牌时。
            # 按透视斜率重新取上部牌面，仅接受与基准方向同名的复核。
            if (seat in ("right", "left") and ratio > 1.5
                    and best_score < SIDE_KNOWN_MIN_SCORE):
                h = round(crop.height * 0.70)
                dx = round(0.30 * h)
                slope, x0 = (0.30, 0) if seat == "right" else (-0.30, dx)
                face = crop.transform((crop.width - dx, h), Image.Transform.AFFINE,
                                      (1, slope, x0, 0, 1, 0), Image.Resampling.BILINEAR)
                retry = list(clf(face.rotate(base_angle, expand=True), topk=2))
                if retry and retry[0][0] == best_label:
                    best_score = max(best_score, float(retry[0][1]))
        # 基准朝向通常才是非鸣牌的正常摆法。只在基准读数不可信时才让
        # 其他角度参与竞争；否则错误角度偶尔会给出更高但错误的置信度
        # （实测右家 6s 在 0° 被误认成 8s 的 0.96，高于 270° 的正确 6s 0.75）。
        if not called_rotated and best_score < _BASE_TRUST_SCORE:
            for angle in order:
                if angle == base_angle:
                    continue
                ranked = _rank(angle)
                if not ranked:
                    continue
                label, score = ranked[0][0], float(ranked[0][1])
                if score > best_score:
                    best_label, best_score = label, score
                if best_score >= _EARLY_ACCEPT:
                    break
        if best_score <= 0.0:
            tiles.append(MeldTile("?", 0.0, box, known=False))
            continue
        label, score = best_label, best_score
        if label == "2p" and seat in ("left", "right") and has_four_dots(crop):
            label = "4p"
        threshold = (SIDE_KNOWN_MIN_SCORE if seat in ("left", "right")
                     else min_score)
        known = score >= max(threshold, 0.0) if threshold else score >= min_score
        tiles.append(MeldTile(label if known else "?", score, box,
                              known=known, back=False))
    return MeldSnapshot(seat=seat, tiles=tiles)
