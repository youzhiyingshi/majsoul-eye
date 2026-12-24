"""跟踪宝牌指示牌翻牌，产出新增指示牌列表（供 dora 事件使用）。"""

from __future__ import annotations

from typing import Iterable

from PIL import Image

from ..vision.dora_reader import DoraObservation, read_dora_observation


class DoraTracker:
    """只按“从左到右、前缀一致、数量增加”认定新翻开的指示牌。

    识别不稳定（中途数量变少、前缀不一致或存在未知牌）时保守忽略本次变化，
    等下一帧稳定后再判断。初始基准可以来自局头，也可以由第一帧稳定读数建立。
    """

    def __init__(self, initial: Iterable[str] = ()):
        self.markers: tuple[str, ...] = tuple(initial)

    def reset(self, initial: Iterable[str] = ()) -> None:
        self.markers = tuple(initial)

    def update_observation(self, obs: DoraObservation) -> tuple[str, ...]:
        if not obs.ready:
            return ()
        labels = obs.labels
        if not self.markers:
            self.markers = labels
            return ()
        if len(labels) <= len(self.markers):
            if len(labels) == len(self.markers) and labels != self.markers:
                # 读数跳变，保守不产生新宝牌，等下次稳定读数重新对齐。
                self.markers = labels
            return ()
        if labels[:len(self.markers)] != self.markers:
            self.markers = labels
            return ()
        new = labels[len(self.markers):]
        self.markers = labels
        return new

    def update(self, img: Image.Image, *, classifier=None) -> tuple[str, ...]:
        return self.update_observation(
            read_dora_observation(img, classifier=classifier))
