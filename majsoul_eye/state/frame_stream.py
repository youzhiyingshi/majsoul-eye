"""整帧视觉 → 自家/牌河增量事件。

这个类把三块逐帧视觉能力按时间顺序串起来：

    frame
      ├─ vision.own_hand.read_own_hand → OwnHandTracker
      ├─ vision.river_grid.read_river_grid → RiverTracker
      └─（可选）vision.field_reader.FieldReader

输出是内部 ``Event`` 列表，可继续送到 StreamingFuser / LiveSession。别家
摸切/手切和副露还需要单独的别家结构跟踪器，不在这里伪装成已知事件。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..protocol.events import Event
from ..vision import layout
from ..vision import own_hand, river_grid
from ..vision.classifier import TileClassifier, load_classifier
from .own_events import OwnHandTracker
from .river_tracker import RiverTracker

_OWN_SIG_SIZE = (64, 12)
# 一张牌的牌面差异在该签名上约为 1.0；阈值必须低于它，否则会复用旧手牌。
_OWN_SIG_MAX_MAD = 0.6


def _own_signature(img: Image.Image) -> np.ndarray:
    """自家手牌 + 副露区域的低分辨率灰度指纹。"""
    hand = layout.SELF_HAND_AREA.as_rect()
    meld = layout.SELF_MELD_AREA.as_rect()
    x0 = min(hand.x, meld.x)
    y0 = min(hand.y, meld.y)
    x1 = max(hand.x + hand.w, meld.x + meld.w)
    y1 = max(hand.y + hand.h, meld.y + meld.h)
    w, h = img.size
    crop = img.crop((max(0, round(x0 * w)), max(0, round(y0 * h)),
                     min(w, round(x1 * w)), min(h, round(y1 * h))))
    return np.asarray(
        crop.convert("L").resize(_OWN_SIG_SIZE, Image.Resampling.BILINEAR),
        dtype=np.int16)


@dataclass
class FrameSignals:
    own: own_hand.OwnHandObservation
    grids: dict
    own_events: list[Event]
    river_events: list[Event]
    field: object | None = None
    t: float = 0.0
    frame: int = -1
    gap_discard: Event | None = None
    multiple_river_jumps: bool = False
    draw_pending: bool = False
    motion_pending: bool = False
    draw_status: str | None = None
    hand_cache_hit: bool = False
    pending_river_t: float | None = None


class FrameStream:
    def __init__(self, *, classifier: TileClassifier | None = None,
                 own_min_stable_frames: int = 2,
                 own_min_stable_sec: float = 0.25,
                 river_min_stable_frames: int = 2,
                 river_min_stable_sec: float = 0.15,
                 field_reader=None,
                 read_field: bool = False, fast_draw: bool = False):
        self.clf = classifier or load_classifier()
        self.own_tracker = OwnHandTracker(min_stable_frames=own_min_stable_frames,
                                          min_stable_sec=own_min_stable_sec,
                                          fast_draw=fast_draw)
        self.river_tracker = RiverTracker(min_stable_frames=river_min_stable_frames,
                                          min_stable_sec=river_min_stable_sec,
                                          fast_draw=fast_draw)
        self._field_reader = field_reader
        self._read_field = bool(read_field)
        self._prev_grids = None
        self._prev_own = None
        self._river_cache: dict = {}
        self._own_cache: tuple[np.ndarray, object] | None = None
        self._last_t: float | None = None
        self._gap_t: float | None = None
        self._gap_discard: Event | None = None

    @property
    def field_reader(self):
        if self._field_reader is None:
            from ..vision.field_reader import FieldReader
            self._field_reader = FieldReader(classifier_obj=self.clf)
        return self._field_reader

    def reset(self) -> None:
        self.own_tracker.reset()
        self.river_tracker.reset()
        self._prev_grids = None
        self._prev_own = None
        self._river_cache.clear()
        self._own_cache = None
        self._last_t = self._gap_t = self._gap_discard = None

    def process(self, img: Image.Image, *, t: float, frame: int = -1,
                read_field: bool | None = None) -> FrameSignals:
        im = img if img.mode == "RGB" else img.convert("RGB")
        own_obs = None
        own_sig = _own_signature(im)
        if self._own_cache is not None:
            cached_sig, cached_obs = self._own_cache
            if (own_sig.shape == cached_sig.shape
                    and float(np.abs(own_sig - cached_sig).mean())
                    <= _OWN_SIG_MAX_MAD):
                own_obs = cached_obs
        hand_cache_hit = own_obs is not None
        if own_obs is None:
            own_obs = own_hand.read_own_hand(im, classifier=self.clf,
                                              previous=self._prev_own)
            # 理牌动画中两张牌面可能短暂粘连。下一帧只变动一条细缝，
            # 整区签名几乎不变，不能让一次残缺读数一直命中缓存。
            self._own_cache = None if own_obs.low_confidence else (own_sig, own_obs)
        self._prev_own = own_obs
        grids = river_grid.read_river_grid(im, classifier=self.clf,
                                           previous=self._prev_grids,
                                           cache=self._river_cache,
                                           recheck=self.river_tracker.recheck_slots())
        self._prev_grids = grids
        resyncs = getattr(self.river_tracker, "resyncs", [])
        before = len(resyncs)
        removals_before = len(self.river_tracker.removals)
        river_events = self.river_tracker.update(grids, t=t, frame=frame)
        # 多家同时各新增至少两张连续弃牌，说明一次跨过了完整巡目。
        jumped = {r.seat for r in resyncs[before:]
                  if not r.removed and len(r.added) >= 2
                  and r.added[-1] - r.added[0] == len(r.added) - 1}
        # 开局读场况可能跨过整次摸打。只把间隔后首帧出现、随后稳定的
        # 自家第一打作为证据，手牌还要独立验证一次精确的换牌。
        if self._last_t is not None and t - self._last_t >= 1.5:
            self._gap_t = t
        self._last_t = t
        if self._gap_t is not None and t - self._gap_t > 1.25:
            self._gap_t = self._gap_discard = None
        for ev in river_events:
            if (ev.actor == 0 and ev.t == self._gap_t and ev.conf >= 0.7
                    and [s.order for s in grids["self"] if s.occupied] == [0]):
                self._gap_discard = ev
        gap_discard = self._gap_discard
        own_events = self.own_tracker.update(own_obs, t=t, frame=frame,
                                             gap_discard=gap_discard)
        if own_events:
            self._gap_discard = None
        for ev in own_events:
            if ev.kind == "dahai" and ev.actor == 0 and not any(
                    r.actor == 0 and r.pai == ev.pai for r in river_events):
                self.river_tracker.note_own_discard(ev)

        field_obs = None
        want_field = self._read_field if read_field is None else bool(read_field)
        if want_field:
            # 尽量让场况读取和当前帧一致；场况坐标要求 1920×1080。
            field_obs = self.field_reader.read(im)
        status = None
        if any(ev.kind == "tsumo" and ev.actor == 0 for ev in own_events):
            status = "confirmed"
        elif own_obs.drawn is not None:
            if own_obs.layout_incomplete:
                status = "layout_incomplete"
            elif own_obs.low_confidence:
                status = "low_confidence"
            elif self.own_tracker.draw_pending:
                status = "fast_confirm"
            elif self.own_tracker.waiting_for_draw:
                status = "normal_confirm"
        return FrameSignals(own=own_obs, grids=grids,
                            draw_status=status, hand_cache_hit=hand_cache_hit,
                            pending_river_t=self.river_tracker.pending_discard_time(t),
                            own_events=own_events, river_events=river_events,
                            field=field_obs, t=float(t), frame=int(frame),
                            gap_discard=gap_discard, multiple_river_jumps=len(jumped) >= 2,
                            draw_pending=self.own_tracker.draw_pending,
                            motion_pending=(self.river_tracker.pending_riichi_time(t) is not None
                                            or len(self.river_tracker.removals) > removals_before))
