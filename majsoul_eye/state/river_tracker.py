"""从逐帧牌河槽位读数中产生“新打出一张什么牌”的事件。

牌河表是固定槽位，不是紧凑列表：

  · 槽位被鸣走 → 占用消失，但已经有的事件不能撤销；
  · 新弃牌出现在一个此前空着的槽位 → 增加一条 dahai 事件；
  · 动画/遮挡造成单帧占用抖动 → 要等稳定若干帧后才纳入状态。

每家的状态用 ``(槽位序号, 牌名)`` 的完整表表示。只有稳定状态之间
**恰好新增一个槽位**时才产生事件；一次多出多个槽位，或同时删掉多个旧
槽位的大面积重排（整排重排、识别错乱、中途接管、流局揭示动画）只更新
基线并记入 resync，不编造事件。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..protocol.events import SEAT_TO_ACTOR, Event

SEATS = ("self", "top", "left", "right")
_READD_FLICKER_SEC = 2.5
_WEAK_TAIL_SCORE = 0.35
_RIICHI_ANIMATION_SEC = 1.7


@dataclass
class _SlotValue:
    order: int
    label: str
    score: float
    sideways: bool


@dataclass
class _Snapshot:
    key: tuple[tuple[int, str], ...]
    values: dict[int, _SlotValue]
    t: float
    frame: int


@dataclass
class RiverResync:
    seat: str
    t: float
    added: tuple[int, ...]
    removed: tuple[int, ...]
    changed: tuple[int, ...]


@dataclass
class RiverRemoval:
    """牌河某个原本占用的槽位被清空（鸣牌或识别纠错）。"""

    seat: str
    order: int
    pai: str
    t: float


class RiverTracker:
    """四家牌河的增量事件跟踪器。

    典型使用：

        tracker = RiverTracker()
        while True:
            slots = river_grid.read_river_grid(frame)
            events = tracker.update(slots, t=now, frame=idx)

    一局的起始画面连续稳定 ``min_stable_frames`` 帧、且持续至少
    ``min_stable_sec`` 秒后只建立基线，不把已经显示的弃牌当成新事件；
    中途接管时同样这样用。
    """

    def __init__(self, min_stable_frames: int = 2,
                 min_stable_sec: float = 0.15,
                 seats: Sequence[str] = SEATS, *, fast_draw: bool = False):
        if min_stable_frames < 1:
            raise ValueError("min_stable_frames 必须 >= 1")
        if min_stable_sec < 0:
            raise ValueError("min_stable_sec 必须 >= 0")
        self.min_stable_frames = int(min_stable_frames)
        self.min_stable_sec = float(min_stable_sec)
        self.fast_draw = fast_draw
        self.seats = tuple(seats)
        self._committed: dict[str, _Snapshot | None] = {s: None for s in self.seats}
        self._pending: dict[str, _Snapshot | None] = {s: None for s in self.seats}
        self._pending_count: dict[str, int] = {s: 0 for s in self.seats}
        self._pending_since: dict[str, float | None] = {s: None for s in self.seats}
        self.resyncs: list[RiverResync] = []
        self.corrections: list[tuple[str, float, int, str, str]] = []
        self.removals: list[RiverRemoval] = []
        self.suppressed_readds: list[tuple[str, float, int, str]] = []
        self._last_discard: tuple[str, int, float] | None = None
        self._own_discard: Event | None = None
        self._weak_tail: dict[str, int] = {}
        self._obscured_append: dict[str, tuple[int, float, int]] = {}

    @staticmethod
    def _snapshot(slots: Sequence[Any], t: float, frame: int) -> _Snapshot:
        values: dict[int, _SlotValue] = {}
        for slot in slots:
            if not getattr(slot, "occupied", False):
                continue
            try:
                order = int(slot.order)
            except (AttributeError, TypeError, ValueError):
                continue
            label = str(getattr(slot, "label", "?") or "?")
            score = float(getattr(slot, "score", 0.0) or 0.0)
            sideways = bool(getattr(slot, "sideways", False))
            values[order] = _SlotValue(order, label, score, sideways)
        key = tuple(sorted((order, v.label) for order, v in values.items()))
        return _Snapshot(key=key, values=values, t=float(t), frame=int(frame))

    def reset(self, seat: str | None = None) -> None:
        """开局/换局时清空状态；给 seat 只重置一家。"""
        seats = self.seats if seat is None else (seat,)
        for s in seats:
            self._committed[s] = None
            self._pending[s] = None
            self._pending_count[s] = 0
            self._pending_since[s] = None
            self._weak_tail.pop(s, None)
            self._obscured_append.pop(s, None)
        if self._last_discard and self._last_discard[0] in seats:
            self._last_discard = None
        if "self" in seats:
            self._own_discard = None
        if seat is None:
            self.removals.clear()
        else:
            self.removals = [r for r in self.removals if r.seat != seat]

    def prime(self, slots_by_seat: Mapping[str, Sequence[Any]], *,
              t: float, frame: int = -1) -> None:
        """以开局检测器已确认的牌河为基线，包括补录开局时已有的弃牌。"""
        self.reset()
        for seat in self.seats:
            if seat in slots_by_seat:
                self._committed[seat] = self._snapshot(slots_by_seat[seat], t, frame)

    def note_own_discard(self, ev: Event) -> None:
        """手牌跟踪独立确认的弃牌，用于核对仅亮一帧的牌。"""
        self._own_discard = ev

    def pending_riichi_time(self, now: float) -> float | None:
        """别家宣言牌待复核时，下一家的摸牌不能先交给引擎。"""
        times = []
        for seat, pending in self._pending.items():
            old = self._committed[seat]
            if (seat == "self" or pending is None or old is None or not pending.key
                    or pending.key[:-1] != old.key
                    or now - pending.t > _RIICHI_ANIMATION_SEC):
                continue
            tail = pending.values[pending.key[-1][0]]
            if tail.sideways and tail.order == max(old.values, default=-1) + 1:
                times.append(pending.t)
        return min(times, default=None)

    def pending_discard_time(self, now: float) -> float | None:
        """尚未稳定的新弃牌也会补出上一家的摸牌，不能提前提交下一家。"""
        onset = self.pending_riichi_time(now)
        for seat, pending in self._pending.items():
            old = self._committed[seat]
            if seat == "self" or pending is None or old is None:
                continue
            order = max(old.values, default=-1) + 1
            if order in pending.values and now - pending.t <= _RIICHI_ANIMATION_SEC:
                obscured = self._obscured_append.get(seat)
                stamp = (obscured[1] if obscured and obscured[0] == order
                         and now - obscured[1] <= 3 else pending.t)
                onset = stamp if onset is None else min(onset, stamp)
        return onset

    def recheck_slots(self) -> dict[str, int]:
        """只重读未确认的弱末牌，不让相同区域缓存代替下一帧。"""
        slots = {}
        for seat, pending in self._pending.items():
            old = self._committed[seat]
            if seat == "self" or pending is None or old is None:
                continue
            idx = max(old.values, default=-1) + 1
            tail = pending.values.get(idx)
            if tail is not None and not tail.sideways and tail.score < .55:
                slots[seat] = idx
        return slots

    def eager_limit(self, now: float) -> float | None:
        onset = self.pending_discard_time(now)
        return None if onset is None else onset - .011

    def update(self, slots_by_seat: Mapping[str, Sequence[Any]], *,
               t: float = 0.0, frame: int = -1) -> list[Event]:
        events: list[Event] = []
        for seat in self.seats:
            if seat not in slots_by_seat:
                continue
            snap = self._snapshot(slots_by_seat[seat], t, frame)
            events.extend(self._update_seat(seat, snap))
        events.sort(key=lambda e: (e.t, e.actor if e.actor is not None else 9))
        return events

    def _filter_weak_tail(self, seat: str, old: _Snapshot,
                          snap: _Snapshot) -> _Snapshot:
        """出牌特效会溢到下一格。同家刚打完不可能立即再打一次。

        只隔离紧邻新弃牌的低分尾格，消失或重新读清时解除。保留普通
        低分弃牌以及一次新增多张可信牌时的整表重同步。
        """
        if not snap.values:
            self._weak_tail.pop(seat, None)
            return snap
        tail = max(snap.values)
        value = snap.values[tail]
        # 光圈亮度会让假槽分数在 0.32~0.37 之间来回跳。上家已出牌、
        # 轮到本家时，旧光圈位置可能已换成一张真正的低分弃牌。
        isolated = self._weak_tail.get(seat) == tail
        last = self._last_discard
        next_turn = (last is not None
                     and (SEAT_TO_ACTOR[last[0]] + 1) % 4 == SEAT_TO_ACTOR[seat]
                     and 0 <= snap.t - last[2] <= 4.0)
        threshold = 0.55 if isolated and not next_turn else _WEAK_TAIL_SCORE
        if tail in old.values or value.score >= threshold or value.sideways:
            self._weak_tail.pop(seat, None)
            return snap
        prev = snap.values.get(tail - 1)
        pending = self._pending[seat]
        repeated = (pending is not None and pending.key == snap.key[:-1]
                    and self._pending_count[seat] >= 2)
        same_frame = (prev is not None and (prev.score >= 0.55 or repeated)
                      and tail - 1 == max(old.values, default=-1) + 1)
        just_played = (last is not None and last[:2] == (seat, tail - 1)
                       and 0 <= snap.t - last[2] <= 2.5)
        if not (same_frame or just_played or isolated):
            return snap
        self._weak_tail[seat] = tail
        return _Snapshot(snap.key[:-1], {i: v for i, v in snap.values.items()
                                         if i != tail}, snap.t, snap.frame)

    @staticmethod
    def _confirmed_tail(old: _Snapshot, pending: _Snapshot, snap: _Snapshot) -> bool:
        """旧牌被手指短暂遮挡，末格连续读清，下一帧旧牌已恢复。"""
        if (len(pending.key) != len(snap.key) or snap.key[:-1] != old.key
                or pending.values.keys() != snap.values.keys() or not snap.key):
            return False
        order = snap.key[-1][0]
        a, b = pending.values[order], snap.values[order]
        if (order != max(old.values, default=-1) + 1 or a.label != b.label
                or a.sideways != b.sideways or min(a.score, b.score) < 0.7):
            return False
        weak = [i for i, v in old.values.items() if pending.values[i].label != v.label]
        return (len(weak) == 1 and pending.values[weak[0]].score < 0.35
                and snap.values[weak[0]].score >= 0.7)

    @staticmethod
    def _same_append(old: _Snapshot, pending: _Snapshot, snap: _Snapshot) -> bool:
        # 上一帧出牌动画在远处产生杂块，下一帧只剩一张真正的新牌。
        # 要求旧牌全部不变，紧接末尾的同一张新牌连续读清，当前帧无杂块。
        n = len(old.key)
        if (len(snap.key) != n + 1 or len(pending.key) <= n + 1
                or snap.key[:n] != old.key or pending.key[:n + 1] != snap.key):
            return False
        order = snap.key[-1][0]
        return (order == max(old.values, default=-1) + 1
                and min(snap.values[order].score, pending.values[order].score) >= 0.55
                and snap.values[order].sideways == pending.values[order].sideways)

    def _obscured_by_animation(self, seat: str, committed: _Snapshot,
                               snap: _Snapshot) -> bool:
        order = max(committed.values, default=-1) + 1
        tail = snap.values.get(order)
        if tail is None:
            return False
        prev = snap.values.get(order - 1)
        old = committed.values.get(order - 1)
        n = len(committed.key)
        # 动画同时把旧末格和新格盖成同一张横牌。等旧牌恢复后再读
        # 新牌，保留出牌时刻供别家手牌曲线判断摸切。
        if (tail.sideways and prev and prev.sideways and old and not old.sideways
                and old.label != prev.label == tail.label
                and len(snap.key) == n + 1 and snap.key[:-2] == committed.key[:-1]):
            self._obscured_append.setdefault(seat, (order, snap.t, snap.frame))
            return True
        if len(snap.key) <= n + 1 or snap.key[:n] != committed.key:
            return False
        # 立直特效会在新横牌后隔着空格产生假牌，白色图案的分数也
        # 可能很高。仅为紧邻旧牌河的横牌记一次候选，等干净帧复核。
        pending = self._pending[seat]
        extras = snap.key[n + 1:]
        if (tail.sideways and tail.score >= 0.70
                and extras[-1][0] > order + len(extras)):
            if (pending is None or pending.key != snap.key[:n + 1]
                    or not pending.values[order].sideways
                    or snap.t - pending.t > _RIICHI_ANIMATION_SEC):
                values = {i: v for i, v in snap.values.items() if i <= order}
                self._pending[seat] = _Snapshot(snap.key[:n + 1], values, snap.t, snap.frame)
                self._pending_count[seat] = 1
                self._pending_since[seat] = snap.t
            return True
        # 横牌被动画短暂遮成两张低分牌，不能把这两格更新为新基线。
        return (pending is not None and pending.key[:-1] == committed.key
                and order in pending.values and pending.values[order].sideways
                and pending.values[order].score >= 0.70
                and snap.t - pending.t <= _RIICHI_ANIMATION_SEC
                and len(snap.key) == n + 2
                and all(v.score < 0.4 for i, v in snap.values.items() if i >= order))

    def _update_seat(self, seat: str, snap: _Snapshot) -> list[Event]:
        committed = self._committed[seat]
        if committed is not None:
            if self._obscured_by_animation(seat, committed, snap):
                return []
            snap = self._filter_weak_tail(seat, committed, snap)
            n = len(committed.key)
            next_order = max(committed.values, default=-1) + 1
            if (seat == "self" and len(snap.key) > n and snap.key[:n] == committed.key
                    and snap.key[n][0] > next_order):
                # 立直选牌提示会盖住远处尚未使用的格子，且能持续数秒。
                # 中间空着下一打的位置，不能把这些图标接到牌河里。
                snap = _Snapshot(committed.key, committed.values, snap.t, snap.frame)

        if committed is not None and snap.key == committed.key:
            self._obscured_append.pop(seat, None)
            # 自家弃牌可能只亮一帧就被吃碰。手牌已独立确认这次打牌时，
            # 只保留被鸣走的线索，不重复生成弃牌或放宽其他槽位的稳定要求。
            pending = self._pending[seat]
            own = self._own_discard
            if (seat == "self" and own is not None and pending is not None
                    and 0 <= pending.t - own.t <= 1.5
                    and pending.key and pending.key[:-1] == committed.key):
                order, label = pending.key[-1]
                if (order == max(committed.values, default=-1) + 1
                        and label == own.pai and label != "?"
                        and pending.values[order].score >= 0.7):
                    self.removals.append(RiverRemoval(seat, order, label, snap.t))
                    self._own_discard = None
            # 回到已确认状态：丢弃未确认的抖动。
            self._pending[seat] = None
            self._pending_count[seat] = 0
            self._pending_since[seat] = None
            return []

        pending = self._pending[seat]
        # 立直横牌已经清楚出现，随后的手部动画可能同时盖住整排。
        # 忽略遮挡帧，仍须下一次读清同一张横牌才能确认，保留宣言时刻。
        if (pending is not None and committed is not None
                and len(pending.key) == len(committed.key) + 1
                and pending.key[:-1] == committed.key
                and snap.t - pending.t <= _RIICHI_ANIMATION_SEC):
            tail = pending.values[pending.key[-1][0]]
            if tail.sideways and tail.score >= 0.7:
                # 开头手部遮挡可能盖住整排。之后立直特效仍会产生多格
                # 假牌，只在旧牌和同一张横牌仍可见时继续等干净画面。
                visible = snap.values.get(tail.order)
                if (snap.key == pending.key and visible is not None
                        and not visible.sideways and visible.score < 0.55):
                    # 高亮/手部遮挡时牌名可能不变，不能用低分竖牌确认横牌。
                    return []
                if (len(snap.key) >= len(committed.key) + 3
                        and (snap.t - pending.t <= 0.6
                             or (snap.key[:len(pending.key)] == pending.key
                                 and visible is not None and visible.sideways
                                 and visible.score >= 0.55))):
                    return []
        # 二筒、四筒在高亮期间会交替出现。更换候选时重新计帧，但保留首次
        # 看到该槽位的时刻，避免上家的弃牌被排到自家摸牌之后。
        if (seat != "self" and pending is not None and committed is not None
                and snap.key and pending.key and snap.key[:-1] == committed.key
                and pending.key[:-1] == committed.key and snap.key[-1][0] == pending.key[-1][0]
                and {snap.key[-1][1], pending.key[-1][1]} == {"2p", "4p"}
                and pending.values[pending.key[-1][0]].score < .55
                and snap.t - pending.t <= 1.2):
            self._obscured_append.setdefault(seat, (snap.key[-1][0], pending.t, pending.frame))
        if pending is not None and snap.key == pending.key:
            self._pending_count[seat] += 1
        elif (committed is not None and pending is not None
              and (self._confirmed_tail(committed, pending, snap)
                   or (seat == "self" and self._same_append(committed, pending, snap)))):
            self._pending_count[seat] += 1
            self._pending[seat] = _Snapshot(snap.key, snap.values, pending.t, pending.frame)
        else:
            self._pending[seat] = snap
            self._pending_count[seat] = 1
            self._pending_since[seat] = snap.t

        since = self._pending_since[seat]
        # 一次鸣牌只能取走一张。出牌动画有时连续两帧挡住大半行，
        # 若立即按清空更新基线，画面恢复时新弃牌会和旧牌一起被吞掉。
        required_sec = self.min_stable_sec
        # 只加速连续两帧完全一致的上家普通末牌。立直、遮挡、低分仍走原路径。
        if (self.fast_draw and seat == "left" and committed is not None
                and pending is not None and pending.key == snap.key and snap.key
                and snap.key[:-1] == committed.key and pending.frame + 1 == snap.frame
                and required_sec == 0.15):
            idx = snap.key[-1][0]
            if (idx == max(committed.values, default=-1) + 1
                    and all(not v.sideways and v.score >= .85
                            for v in (pending.values[idx], snap.values[idx]))):
                required_sec = .12
        if (committed is not None
                and len(committed.values.keys() - snap.values.keys()) >= 2
                and (snap.values.keys() <= committed.values.keys()
                     or max(snap.values) > max(committed.values) + 1)):
            # 立直/吃碰立绘也会在远处“增加”孤立牌块。不能因为这些
            # 假槽，就把连续两帧被遮挡的牌河当作新的稳定基线。
            required_sec = max(required_sec, 0.8)
        required_frames = self.min_stable_frames
        if committed is not None and seat != "self" and snap.key:
            idx = max(committed.values, default=-1) + 1
            tail = snap.values.get(idx)
            if tail is not None and not tail.sideways and tail.score < .55:
                required_sec = max(required_sec, .25)
                if tail.score < .35:
                    required_frames = max(required_frames, 3)
                    required_sec = max(required_sec, .35)
                    prior = snap.values.get(idx-1)
                    if prior and prior.score < .35 and tail.label in ("2p", "4p"):
                        required_sec = max(required_sec, .7)
        stable_enough = (
            self._pending_count[seat] >= required_frames
            and since is not None
            and snap.t - since >= required_sec - 1e-9
        )
        if not stable_enough:
            return []

        # 这个新状态已经稳定，正式提交。
        onset = self._pending[seat] or snap
        self._pending[seat] = None
        self._pending_count[seat] = 0
        self._pending_since[seat] = None
        self._committed[seat] = snap
        if seat == "self":
            self._own_discard = None
        if committed is None:
            return []                    # 第一份稳定状态是基线
        obscured = self._obscured_append.pop(seat, None)
        if (obscured and snap.key and snap.key[:-1] == committed.key
                and snap.key[-1][0] == obscured[0] and onset.t - obscured[1] <= 3.0):
            return self._diff(seat, committed, snap, obscured[1], obscured[2])
        return self._diff(seat, committed, snap, onset.t, onset.frame)

    def _diff(self, seat: str, old: _Snapshot, new: _Snapshot,
              event_t: float, event_frame: int) -> list[Event]:
        old_keys = {order: label for order, label in old.key}
        new_keys = {order: label for order, label in new.key}
        added = sorted(set(new_keys) - set(old_keys))
        removed = sorted(set(old_keys) - set(new_keys))
        changed = sorted(k for k in set(old_keys) & set(new_keys)
                         if old_keys[k] != new_keys[k])

        for order in removed:
            pai = old_keys[order]
            # 同一槽位可能在动画/识别抖动中反复消失又出现；同一次清空只记
            # 一条。牌河槽位正常不会在同一局被重新填入。
            if not any(r.seat == seat and r.order == order and r.pai == pai
                       and abs(r.t - event_t) < 0.5 for r in self.removals):
                self.removals.append(RiverRemoval(
                    seat=seat, order=order, pai=pai, t=event_t))

        for order in changed:
            self.corrections.append(
                (seat, event_t, order, old_keys[order], new_keys[order]))

        if not added:
            return []

        # 同一槽位刚被误判为清空，很快又以同一张牌恢复：这是遮挡/识别抖动，
        # 不是新弃牌。正常被鸣走的槽位即使回填，也不会在 2.5 秒内以同一牌名出现。
        effective_added = []
        for order in added:
            value = new.values[order]
            if any(r.seat == seat and r.order == order
                   and r.pai == value.label
                   and 0 <= event_t - r.t <= _READD_FLICKER_SEC
                   for r in self.removals):
                self.suppressed_readds.append(
                    (seat, float(event_t), int(order), value.label))
                continue
            effective_added.append(order)
        added = effective_added
        if not added:
            return []

        # 恰好新增一张、且旧状态没有大面积被删除/改名时，才把它当作新弃牌。
        # 流局揭示/结算动画会让牌河区域一次少掉很多槽位、又冒出一个新槽位
        # （实测被当成自家最后一张弃牌），这类整体重排只能更新基线。
        if len(added) == 1 and len(removed) <= 1 and len(changed) <= 1:
            order = added[0]
            # 新牌只能接在当前牌河末尾。中间旧格恢复显示，或手部动画
            # 在远处孤立出一格（例如只有第 0 格却突然多出第 10 格），
            # 不得补一次摸打。刚被鸣走的末格仍可由下一张牌正常回填。
            if order != max(old_keys, default=-1) + 1:
                self.resyncs.append(RiverResync(
                    seat, event_t, tuple(added), tuple(removed), tuple(changed)))
                return []
            value = new.values[order]
            self._last_discard = (seat, order, event_t)
            actor = SEAT_TO_ACTOR[seat]
            ev = Event(
                kind="dahai", actor=actor, t=event_t, frame=event_frame,
                pai=value.label, conf=value.score, source="river_grid",
                sideways=value.sideways,
                evidence=(f"{seat} 牌河槽位 {order} 新增"
                          + ("（立直横牌）" if value.sideways else "")),
            )
            return [ev]

        # 一次多出多张或大面积重排：通常是重排或错误跳变，不能硬拆成多个
        # 打牌事件。
        self.resyncs.append(RiverResync(
            seat=seat, t=event_t, added=tuple(added),
            removed=tuple(removed), changed=tuple(changed)))
        return []
