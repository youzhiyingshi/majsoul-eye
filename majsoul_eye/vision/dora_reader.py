"""读取场上所有已经翻开的宝牌指示牌（初始 + 杠后新增）。"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from . import extract
from .classifier import TileClassifier, load_classifier


KNOWN_MIN_SCORE = 0.55


@dataclass(frozen=True)
class DoraObservation:
    markers: tuple[str | None, ...]
    scores: tuple[float, ...]
    boxes: tuple[tuple[int, int, int, int], ...]

    @property
    def count(self) -> int:
        return len(self.markers)

    @property
    def ready(self) -> bool:
        return bool(self.markers) and all(m is not None for m in self.markers)

    @property
    def labels(self) -> tuple[str, ...]:
        if not self.ready:
            return ()
        return tuple(m for m in self.markers if m is not None)


def read_dora_observation(img: Image.Image, *,
                          classifier: TileClassifier | None = None,
                          min_score: float = KNOWN_MIN_SCORE) -> DoraObservation:
    clf = classifier or load_classifier()
    im = img.convert("RGB")
    boxes = extract.locate_dora(im)
    markers: list[str | None] = []
    scores: list[float] = []
    coords: list[tuple[int, int, int, int]] = []
    for b in boxes:
        box = (int(b.x0), int(b.y0), int(b.x1), int(b.y1))
        coords.append(box)
        ranked = list(clf(im.crop(box), topk=1))
        if not ranked:
            markers.append(None)
            scores.append(0.0)
            continue
        label, score = ranked[0][0], float(ranked[0][1])
        if score >= min_score:
            markers.append(label)
            scores.append(score)
        else:
            markers.append(None)
            scores.append(score)
    return DoraObservation(tuple(markers), tuple(scores), tuple(coords))
