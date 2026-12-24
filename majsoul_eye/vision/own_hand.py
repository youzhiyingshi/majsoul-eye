"""自家手牌识别：定位 → 裁牌 → 分类，不落盘。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import blake2b

import numpy as np
from PIL import Image

from . import extract
from .classifier import TileClassifier, load_classifier

#: 低于这个置信度的牌标记 low_conf，调用方可以暂停使用或继续观察多帧。
LOW_CONF = 0.55

#: 自家副露区里被鸣来的那张牌会横放，裁出来的框宽明显大于高（实测
#: 77×86 的竖牌 vs 97×67 的横牌）。竖牌只在基准朝向置信度过低时才尝试
#: 其他角度，避免把正向的 4s/6s 误转成 8s。
_SIDEWAYS_RATIO = 1.10
_SIDEWAYS_ANGLES = (270, 90, 180)
_UPRIGHT_FALLBACK_ANGLES = (90, 270, 180)
_EARLY_ACCEPT = 0.85


@dataclass
class TileObservation:
    label: str
    score: float
    ranked: list[tuple[str, float]]
    box: tuple[int, int, int, int]
    drawn: bool = False
    back: bool = False
    signature: str = ""

    @property
    def low_conf(self) -> bool:
        return self.score < LOW_CONF or self.back

    def to_dict(self) -> dict:
        out = asdict(self)
        out.pop("signature", None)
        out["low_conf"] = self.low_conf
        return out


@dataclass
class OwnHandObservation:
    concealed: list[TileObservation]
    drawn: TileObservation | None
    melds: list[TileObservation]
    #: 手牌区识别结果在数量/间距上不完整（例如切牌动画中漏掉两张牌）。
    #: 这类观测的牌名置信度可能很高，但整体布局不可信，不能当作稳定状态提交。
    layout_incomplete: bool = False

    @property
    def center_obscured(self) -> bool:
        """立直动画挡住手牌中间，两端仍可见正常大小的手牌。"""
        if not self.layout_incomplete or self.melds or not 2 <= len(self.concealed) < 10:
            return False
        left, right = self.concealed[0].box, self.concealed[-1].box
        return (min(left[3] - left[1], right[3] - right[1]) >= 105
                and right[0] - left[0] >= 10 * (left[2] - left[0]) > 0)

    @property
    def revealed(self) -> bool:
        """自摸摊牌时整排都变成小牌，不能再用手牌区推断鸣牌。"""
        return (self.layout_incomplete and len(self.concealed) >= 10
                and all(0 < t.box[3] - t.box[1] < 105 for t in self.concealed))

    @property
    def hand_tiles(self) -> list[str]:
        """按屏幕从左到右给出 13 张（或副露后的更少张）暗手。"""
        return [t.label for t in self.concealed]

    @property
    def all_tiles(self) -> list[str]:
        """暗手 + 独立摸牌，按屏幕顺序。"""
        return self.hand_tiles + ([self.drawn.label] if self.drawn else [])

    @property
    def low_confidence(self) -> bool:
        tiles = self.concealed + ([self.drawn] if self.drawn else [])
        return self.layout_incomplete or any(t.low_conf for t in tiles)

    def to_dict(self) -> dict:
        return {
            "concealed": [t.to_dict() for t in self.concealed],
            "drawn": self.drawn.to_dict() if self.drawn else None,
            "melds": [t.to_dict() for t in self.melds],
            "hand_tiles": self.hand_tiles,
            "all_tiles": self.all_tiles,
            "layout_incomplete": self.layout_incomplete,
            "low_confidence": self.low_confidence,
        }


def _layout_incomplete(big, drawn_idx, meld_boxes) -> bool:
    """判断手牌区布局是否明显缺牌/多块。

    正常牌局里，不看自己的回合时可见牌数最少是 13 张；带独立摸牌位时
    至少 14 张（每个杠会再多 1 张，但不会变少）。切牌动画或花瓣/手部遮挡
    会让定位阶段漏掉一两张牌，此时牌名分类器仍可能给出高置信度，必须由
    布局数量来兜底，否则会被误当成“暗手少 2~3 张 → 自家副露”。

    另外，暗手/摸牌位是一个等距横排，摸牌位只比普通牌距多约 1.33 倍；
    若中间出现约两倍牌距的空洞，说明有牌块漏检。
    """
    total = len(big) + len(meld_boxes)
    has_drawn = 1 if drawn_idx is not None else 0
    if total < 13 + has_drawn:
        return True
    # 牌面弹起时，末尾的一两张暗牌可能被切进副露区。单独一两块
    # 无法组成吃碰杠，不能靠它们补足暗手张数。
    if 0 < len(meld_boxes) < 3 and len(big) < 13 + has_drawn:
        return True
    # 四杠最多 17/18 张；再多就是重复框/装饰块混入了。
    if total > 18:
        return True
    xs = sorted(int(b.x0) for b in big)
    if len(xs) >= 3:
        gaps = sorted(b - a for a, b in zip(xs, xs[1:]))
        median = gaps[len(gaps) // 2]
        if median > 0 and any(g > median * 1.6 for g in gaps):
            return True
    return False


def _signature(crop: Image.Image) -> str:
    return blake2b(crop.tobytes(), digest_size=8).hexdigest()


def _observe_hand(img, boxes, drawn_idx, classifier, cache):
    # 先筛掉已缓存的牌。摸牌时通常只需要识别一张，理牌时才有多张。
    prepared, missing = [], []
    for box in boxes:
        coords = (int(box.x0), int(box.y0), int(box.x1), int(box.y1))
        crop = img.crop(coords)
        sig = _signature(crop)
        prev = cache.get(sig)
        if prev is None or prev.back:
            missing.append(crop)
            prev = None
        prepared.append((coords, sig, prev))
    if isinstance(classifier, TileClassifier):
        results = iter(classifier.classify_many(missing, topk=3))
    else:
        results = (classifier(crop, topk=3) for crop in missing)
    for i, (coords, sig, prev) in enumerate(prepared):
        ranked = list(prev.ranked if prev is not None else next(results))
        label, score = ranked[0] if ranked else ("?", 0.0)
        yield TileObservation(label=label, score=float(score), ranked=ranked,
                              box=coords, drawn=i == drawn_idx, back=False, signature=sig)


def _observe_meld(img: Image.Image, box, classifier: TileClassifier, *,
                  back: bool = False,
                  cache: dict[str, TileObservation] | None = None
                  ) -> TileObservation:
    """识别一张自家副露牌，兼容被鸣来的横放牌。

    鸣来的那张牌在副露区是横着摆的，直接按正向分类会得到低置信度的错牌
    （实测横放 4m 被读成 C、横放赤 5s 被读成 5mr）。这里按裁切框的宽高比
    判断是否横放；横放时尝试旋转角度取置信度最高者。竖放牌维持原行为，
    只有基准读数很低时才回退尝试其他角度。
    """
    crop = img.crop((box.x0, box.y0, box.x1, box.y1))
    sig = _signature(crop)
    prev = cache.get(sig) if cache is not None else None
    if prev is not None and prev.back == back:
        ranked = list(prev.ranked)
        label = prev.label
        score = prev.score
    elif back:
        ranked = []
        label = "?"
        score = 0.0
    else:
        ranked = list(classifier(crop, topk=3))
        label = ranked[0][0] if ranked else "?"
        score = float(ranked[0][1]) if ranked else 0.0
        sideways = box.width > box.height * _SIDEWAYS_RATIO
        angles = (_SIDEWAYS_ANGLES if sideways
                  else _UPRIGHT_FALLBACK_ANGLES if score < LOW_CONF else ())
        for angle in angles:
            rotated = crop.rotate(angle, expand=True,
                                  resample=Image.Resampling.BICUBIC)
            cand = list(classifier(rotated, topk=3))
            if cand and float(cand[0][1]) > score:
                ranked, label, score = cand, cand[0][0], float(cand[0][1])
            if sideways and score >= _EARLY_ACCEPT:
                break
    return TileObservation(
        label=label, score=score, ranked=ranked,
        box=(int(box.x0), int(box.y0), int(box.x1), int(box.y1)),
        drawn=False, back=back, signature=sig,
    )


def _disabled_tile(img, big, meld_boxes, classifier):
    """吃碰后食替禁打的牌变灰。仅在正常大小的手牌行中找一张暗下去的牌。"""
    if (len(meld_boxes) not in (3, 6, 9) or len(big) + len(meld_boxes) != 13
            or not big or big[0].height < 110):
        return None
    width = int(np.median([b.width for b in big]))
    pitch = round(img.width * 92.3 / 1920)
    gaps = [b.x0 - pitch for b in big
            if all(abs(a.x0 - (b.x0 - pitch)) > pitch * 0.5 for a in big)]
    gaps.append(big[-1].x0 + pitch)
    y = int(np.median([b.y0 for b in big]))
    height = int(np.median([b.height for b in big]))
    for x in gaps:
        if x < img.width * 0.12 or x + width > meld_boxes[0].x0:
            continue
        box = (x, y, x + width, y + height)
        crop = img.crop(box)
        pixels = np.asarray(crop)
        dim = ((pixels.min(axis=2) >= 115) & (pixels.max(axis=2) <= 151)
               & (np.ptp(pixels, axis=2) < 18))
        if dim.mean() < 0.45 or min(dim[:22].mean(), dim[-22:].mean()) < 0.35:
            continue
        ranked = list(classifier(crop.point(lambda v: min(255, round(v * 1.65))), topk=3))
        if ranked and ranked[0][1] >= LOW_CONF:
            return TileObservation(ranked[0][0], float(ranked[0][1]), ranked, box)
    return None


def read_own_hand(img: Image.Image, *,
                  classifier: TileClassifier | None = None,
                  model_path=None, templates_only: bool = False,
                  previous: OwnHandObservation | None = None) -> OwnHandObservation:
    """识别当前画面的自家手牌。

    ``drawn`` 只表示独立摆出的摸牌；没摸牌时它为 None。暗手上的牌与
    摸牌使用同一个分类器，副露里盖着的牌背记为 ``?``。
    """
    clf = classifier or load_classifier(model_path, templates_only=templates_only)
    big, drawn_idx, meld_boxes = extract.locate_own_hand(img)
    layout_incomplete = _layout_incomplete(big, drawn_idx, meld_boxes)
    cache: dict[str, TileObservation] = {}
    if previous is not None:
        for t in previous.concealed:
            if t.signature:
                cache[t.signature] = t
        if previous.drawn is not None and previous.drawn.signature:
            cache[previous.drawn.signature] = previous.drawn
        for t in previous.melds:
            if t.signature:
                cache[t.signature] = t

    concealed: list[TileObservation] = []
    drawn: TileObservation | None = None
    for tile in _observe_hand(img, big, drawn_idx, clf, cache):
        if tile.drawn:
            drawn = tile
        else:
            concealed.append(tile)

    if drawn is None:
        disabled = _disabled_tile(img, big, meld_boxes, clf)
        if disabled is not None:
            concealed.append(disabled)
            concealed.sort(key=lambda tile: tile.box[0])
            layout_incomplete = _layout_incomplete(
                [extract.detect.Box(*tile.box) for tile in concealed], None, meld_boxes)

    melds: list[TileObservation] = []
    for box in meld_boxes:
        back = extract._cream_ratio(img, box) < 0.45
        melds.append(_observe_meld(img, box, clf, back=back, cache=cache))

    return OwnHandObservation(concealed=concealed, drawn=drawn, melds=melds,
                              layout_incomplete=layout_incomplete)
