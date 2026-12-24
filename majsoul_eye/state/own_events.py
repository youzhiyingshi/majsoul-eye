"""自家摸牌/打牌（含摸切/手切）的增量事件。

自家手牌是明牌，可以直接从两次稳定手牌状态推导：

  · 之前没有摸牌位，现在出现独立摸牌 X → tsumo X
  · 之前有摸牌 X，现在摸牌位消失且暗手少一张 Y →
      - 暗手牌集合没有变化：打的是刚摸的 X → dahai X, tsumogiri=true
      - 暗手牌集合少了 Y、多了 X：打的是手里的 Y → dahai Y, tsumogiri=false
  · 暗手一次少两张以上：很可能是自家吃/碰/杠，这里不伪造打牌事件。

稳定状态由连续 ``min_stable_frames`` 帧、且持续至少 ``min_stable_sec``
秒相同的识别结果确认。未确认的帧间动画和单帧误识别会被丢弃。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..protocol.events import Event
from ..vision.own_hand import OwnHandObservation, TileObservation


@dataclass
class _Snapshot:
    obs: OwnHandObservation
    key: tuple
    t: float
    frame: int


@dataclass
class CallCandidate:
    """无摸牌位时暗手一次少 >=2 张的稳定状态变化。"""

    t: float
    frame: int
    before: tuple[str, ...]
    after: tuple[str, ...]
    lost: tuple[str, ...]
    meld_added: tuple[str, ...] = ()


@dataclass
class KanCandidate:
    """摸牌状态下副露区新增 1 张（加杠）或 4 张（暗杠）的候选。"""

    t: float
    frame: int
    kind: str
    pai: str
    consumed: tuple[str, ...]
    ok: bool = True
    reason: str = ""


def _base(tile: str) -> str:
    return tile[:2] if len(tile) == 3 and tile.endswith("r") else tile


def _key(obs: OwnHandObservation) -> tuple:
    return (
        tuple(t.label for t in obs.concealed),
        obs.drawn.label if obs.drawn else None,
        tuple(t.label for t in obs.melds),
    )


class OwnHandTracker:
    """从逐帧自己的手牌识别结果推导 tsumo / dahai 事件。"""

    def __init__(self, min_stable_frames: int = 2,
                 min_stable_sec: float = 0.25,
                 meld_confirm_sec: float = 0.75, *, fast_draw: bool = False):
        if min_stable_frames < 1:
            raise ValueError("min_stable_frames 必须 >= 1")
        if min_stable_sec < 0:
            raise ValueError("min_stable_sec 必须 >= 0")
        self.min_stable_frames = int(min_stable_frames)
        self.min_stable_sec = float(min_stable_sec)
        self.meld_confirm_sec = float(meld_confirm_sec)
        self.fast_draw = fast_draw
        self._committed: _Snapshot | None = None
        self._pending: _Snapshot | None = None
        self._pending_count = 0
        self._pending_since: float | None = None
        self.irregular: list[tuple[float, str]] = []
        # 无法用一条 tsumo/dahai 解释的手牌跳变：说明中间漏了事件或识别
        # 结果互相矛盾，Mortal 侧手牌已经不可信，需要上层暂停本局。
        self.desyncs: list[tuple[float, str]] = []
        self.meld_candidates: list[tuple[float, int, int]] = []
        self.call_candidates: list[CallCandidate] = []
        self.kan_candidates: list[KanCandidate] = []
        self._post_call_pending = False
        self._transient_draws: dict[str, list[tuple[float, int, float]]] = {}
        self._last_draw_obs: OwnHandObservation | None = None
        # 摸牌位没有被单独切出来、直接并进暗手时，记录补出来的摸牌；
        # 下一手暗手少一张时按打牌处理，必要时标为摸切。
        self._inferred_draw: str | None = None

    def reset(self) -> None:
        self._committed = None
        self._pending = None
        self._pending_count = 0
        self._pending_since = None
        self._post_call_pending = False
        self._inferred_draw = None
        self._transient_draws.clear()
        self._last_draw_obs = None
        self.call_candidates.clear()
        self.kan_candidates.clear()
        self.meld_candidates.clear()
        self.desyncs.clear()

    def _stable_ankan(self, obs: OwnHandObservation) -> OwnHandObservation:
        # 已确认的暗杠不能改变牌名。岭上摸切动画会使赤五短暂误读，
        # 更新手牌和检查快速摸切时都沿用此前确认的副露。
        prev = self._committed
        if (prev is not None and len(obs.melds) == len(prev.obs.melds) == 4
                and [x.back for x in obs.melds] == [True, False, False, True]
                and [x.back for x in prev.obs.melds] == [True, False, False, True]
                and obs.hand_tiles == prev.obs.hand_tiles):
            return OwnHandObservation(obs.concealed, obs.drawn, prev.obs.melds,
                                      obs.layout_incomplete)
        return obs

    def settled_without_draw(self, obs: OwnHandObservation | None = None) -> bool:
        """当前稳定手牌是否“没有独立摸牌、也没有未确认的变化”。

        供实时链路在牌河已经看到自家弃牌、手牌区却完全没动时判断是
        否可以补出极快摸切。当前帧观测也必须仍是同一份稳定状态；低置信度
        或布局不完整的帧不能作为补录依据。
        """
        if self._committed is None or self._pending is not None:
            return False
        if self._committed.obs.drawn is not None:
            return False
        if self._post_call_pending or self._inferred_draw is not None:
            return False
        if obs is not None:
            if bool(getattr(obs, "low_confidence", False)) or bool(
                    getattr(obs, "layout_incomplete", False)):
                return False
            try:
                if _key(self._stable_ankan(obs)) != self._committed.key:
                    return False
            except Exception:
                return False
        return True

    def prime(self, obs: OwnHandObservation, *, t: float = 0.0,
              frame: int = -1) -> None:
        """直接把一份观测设为基线，不产生事件。

        用于开局时庄家已经摸到第 14 张牌的情况：先用去掉独立摸牌的 13 张
        手牌建立基线，再让它正常识别紧接着的独立摸牌。
        """
        snap = _Snapshot(obs=obs, key=_key(obs), t=float(t), frame=int(frame))
        self._committed = snap
        self._transient_draws.clear()
        self._last_draw_obs = None
        self._pending = None
        self._pending_count = 0
        self._pending_since = None
        self._post_call_pending = False
        self._inferred_draw = None

    def update(self, obs: OwnHandObservation, *, t: float = 0.0,
               frame: int = -1, gap_discard: Event | None = None) -> list[Event]:
        obs = self._stable_ankan(obs)
        snap = _Snapshot(obs=obs, key=_key(obs), t=float(t), frame=int(frame))
        committed = self._committed
        drawn_now = obs.drawn
        if drawn_now is not None and (
                committed is None or committed.obs.drawn is None
                or committed.obs.drawn.label != drawn_now.label):
            self._transient_draws.setdefault(drawn_now.label, []).append(
                (float(t), int(frame), float(drawn_now.score)))
            self._last_draw_obs = obs

        # 摸切后鼠标抬起另一张暗牌，可能使该牌持续低分。仅在前一帧
        # 已经清楚读到摸牌位消失、暗手和副露与摸牌前完全一致时复核。
        # 使用先前的可信观测，低分帧本身不能建立新状态。
        if bool(getattr(obs, "low_confidence", False)):
            if (obs.layout_incomplete or committed is None or self._pending is None
                    or obs.drawn is not None or committed.obs.drawn is None
                    or snap.key != self._pending.key
                    or snap.key != (committed.key[0], None, committed.key[2])
                    or any(tile.score < 0.40 for tile in obs.concealed)):
                return []
            obs = self._pending.obs
            snap = _Snapshot(obs, self._pending.key, float(t), int(frame))

        if committed is not None and snap.key == committed.key:
            self._pending = None
            self._pending_count = 0
            self._pending_since = None
            self._transient_draws.clear()
            return []

        if self._pending is not None and snap.key == self._pending.key:
            self._pending_count += 1
        else:
            self._pending = snap
            self._pending_count = 1
            self._pending_since = snap.t

        stable_enough = (
            self._pending_count >= self.min_stable_frames
            and self._pending_since is not None
            and snap.t - self._pending_since >=
            self._required_stable_sec(committed, snap) - 1e-9
        )
        if not stable_enough:
            return []

        onset = self._pending or snap
        self._pending = None
        self._pending_count = 0
        self._pending_since = None
        self._committed = snap
        if committed is None:
            self._transient_draws.clear()
            return []
        if committed.obs.drawn is None and obs.drawn is None:
            fast = self._infer_fast_turn(
                committed.obs, obs, float(onset.t), int(onset.frame), gap_discard)
            if fast and self._inferred_draw is None:
                self._transient_draws.clear()
                return fast
        events = self._diff(committed.obs, obs, onset.t, onset.frame)
        self._transient_draws.clear()
        return events

    def _infer_fast_turn(self, prev: OwnHandObservation,
                         cur: OwnHandObservation, t: float,
                         frame: int, gap_discard: Event | None = None) -> list[Event]:
        """从极短的过渡摸牌帧补出被 4fps 稳定窗口跳过的摸打。"""
        if Counter(x.label for x in prev.melds) != Counter(
                x.label for x in cur.melds):
            return []
        before = Counter(x.label for x in prev.concealed)
        after = Counter(x.label for x in cur.concealed)
        removed = before - after
        added = after - before
        if (gap_discard is not None and not self._transient_draws
                and not self._post_call_pending and not prev.melds
                and not prev.low_confidence and not cur.low_confidence
                and len(prev.concealed) == len(cur.concealed) == 13
                and 0 <= t - gap_discard.t <= 1.25
                and removed == Counter([gap_discard.pai]) and added.total() == 1
                and "?" not in before and "?" not in after):
            label = next(iter(added))
            stamp = gap_discard.t
            return [
                Event("tsumo", actor=0, t=stamp - 0.01, frame=gap_discard.frame,
                      pai=label, conf=0.8, source="own_hand",
                      evidence="开局漏帧，前后稳定手牌仅增加一张且少牌与首打一致"),
                Event("dahai", actor=0, t=stamp, frame=gap_discard.frame,
                      pai=gap_discard.pai, tsumogiri=False, conf=0.8,
                      source="own_hand", evidence="自家牌河首打与暗手减少的牌一致"),
            ]
        label_counts = {lab: seen for lab, seen in self._transient_draws.items()
                        if len(seen) >= 2}
        # 快速手切时，旧牌已经飞出，摸牌尚未理入。仅一帧的摸牌也能
        # 由三份牌面互证：中间剩下的暗手恰好是前后稳定手牌的交集。
        mid = self._last_draw_obs
        if (not label_counts and len(self._transient_draws) == 1
                and mid is not None and mid.drawn is not None
                and mid.layout_incomplete and not self._post_call_pending
                and not prev.low_confidence and not cur.low_confidence
                and removed.total() == 1 and added == Counter([mid.drawn.label])
                and mid.drawn.score >= 0.70 and mid.drawn.label != "?"
                and all(not tile.low_conf for tile in mid.concealed)
                and Counter(x.label for x in mid.concealed) == before & after
                and Counter(x.label for x in mid.melds) == Counter(x.label for x in prev.melds)):
            seen = self._transient_draws[mid.drawn.label]
            if 0 <= t - seen[0][0] <= 1.0:
                label_counts[mid.drawn.label] = seen
        if not label_counts:
            return []
        hits: list[tuple[str, str | None]] = []
        for label in label_counts:
            if not removed and not added:
                hits.append((label, None))       # 摸切：暗手不变
            elif (sum(added.values()) == 1 and added.get(label, 0) == 1
                  and sum(removed.values()) == 1):
                hits.append((label, next(iter(removed))))  # 手切一张
        if len(hits) != 1:
            return []
        label, discarded = hits[0]
        seen_t, seen_frame, seen_score = label_counts[label][0]
        tsumo = Event(
            kind="tsumo", actor=0, t=float(seen_t), frame=int(seen_frame),
            pai=label, conf=float(seen_score), source="own_hand",
            evidence="快速摸牌：独立摸牌位只短暂出现，由过渡帧补出")
        paid = label if discarded is None else discarded
        dahai = Event(
            kind="dahai", actor=0, t=float(t), frame=int(frame),
            pai=paid, tsumogiri=discarded is None, conf=0.8,
            source="own_hand",
            evidence=("快速摸切：过渡摸牌后手牌集合不变"
                      if discarded is None else
                      f"快速手切：过渡摸牌后暗手少 {paid}"),
        )
        return [tsumo, dahai]

    @property
    def waiting_for_draw(self) -> bool:
        return self._pending is not None and self._pending.obs.drawn is not None

    @property
    def draw_pending(self) -> bool:
        before, pending = self._committed, self._pending
        return bool(self.fast_draw and before and pending
                    and not self._post_call_pending and self._inferred_draw is None
                    and before.obs.drawn is None and pending.obs.drawn is not None
                    and pending.obs.drawn.score >= 0.85
                    and before.key[0] == pending.key[0]
                    and before.key[2] == pending.key[2])

    def _required_stable_sec(self, committed: _Snapshot | None,
                             snap: _Snapshot) -> float:
        """普通状态按 min_stable_sec；疑似出牌动画的大额掉牌多等一会。"""
        if committed is None:
            return self.min_stable_sec
        prev, cur = committed.obs, snap.obs
        # 仅实时链路中两帧相同的独立摸牌可提前确认；打牌、副露仍按原时限。
        if (self.draw_pending and cur.drawn is not None and cur.drawn.score >= 0.85
                and self._pending_count >= 2 and self._pending.frame + 1 == snap.frame):
            return min(0.12, self.min_stable_sec)
        if prev.drawn is None or cur.drawn is not None:
            if (prev.drawn is not None and cur.drawn is not None
                    and prev.drawn.label == cur.drawn.label
                    and len(cur.concealed) < len(prev.concealed)
                    and len(cur.melds) == len(prev.melds)):
                return max(self.min_stable_sec, self.meld_confirm_sec)
            return self.min_stable_sec
        if len(cur.melds) != len(prev.melds):
            return self.min_stable_sec
        before = len(prev.concealed) + 1
        after = len(cur.concealed)
        if before - after >= 2:
            return max(self.min_stable_sec, self.meld_confirm_sec)
        return self.min_stable_sec

    def _diff(self, prev: OwnHandObservation, cur: OwnHandObservation,
              t: float, frame: int) -> list[Event]:
        prev_keys = [(x.label, x) for x in prev.concealed]
        prev_drawn = prev.drawn
        cur_keys = [(x.label, x) for x in cur.concealed]

        before = Counter(lab for lab, _x in prev_keys)
        if prev_drawn is not None:
            before[prev_drawn.label] += 1
        after = Counter(lab for lab, _x in cur_keys)

        # 摸牌回合里副露区新增牌组：暗杠 +4，加杠 +1。这里先识别并阻塞，
        # 不把同一状态变化误当成摸牌/打牌；事件生成单独补。
        # 必须是“刚摸过牌”的自家回合；吃/碰/明杠后的副露没有这个前置摸牌位。
        if prev.drawn is not None \
                and len(cur.melds) != len(prev.melds):
            kan = self._detect_kan(prev, cur, t, frame)
            if kan is not None:
                self.kan_candidates.append(kan)
                if not kan.ok:
                    self.meld_candidates.append(
                        (t, sum(before.values()), sum(after.values())))
                    self.irregular.append((t, kan.reason))
                    return []
                events = [Event(
                    kind=kan.kind, actor=0, t=t, frame=frame,
                    pai=kan.pai, consumed=kan.consumed,
                    conf=min((x.score for x in cur.melds), default=0.8),
                    source="own_hand", evidence=kan.reason)]
                if cur.drawn is not None:
                    events.append(Event(
                        kind="tsumo", actor=0, t=t + 0.01, frame=frame,
                        pai=cur.drawn.label, conf=cur.drawn.score,
                        source="own_hand", evidence="杠后岭上摸牌"))
                return events

        # 副露后的第一打没有摸牌位：暗手只少一张时直接判强制手切。
        if prev_drawn is None and cur.drawn is None and before != after:
            removed = before - after
            added = after - before
            # 副露区的单张牌名抖动（如 5s→5m/赤五）不代表副露变了，只看
            # 副露张数是否一致；真正的吃碰杠一定会改变副露张数。
            melds_same = len(cur.melds) == len(prev.melds)
            if (self._inferred_draw is not None and melds_same
                    and not added and sum(removed.values()) == 1):
                pai = next(iter(removed))
                tsumogiri = (pai == self._inferred_draw)
                self._inferred_draw = None
                return [Event(
                    kind="dahai", actor=0, t=t, frame=frame, pai=pai,
                    tsumogiri=tsumogiri, conf=0.8, source="own_hand",
                    evidence=("摸牌并入暗手后打出刚摸的牌 → 摸切"
                              if tsumogiri else
                              "摸牌并入暗手后打出原来的手牌 → 手切"),
                )]
            if self._post_call_pending and not added and sum(removed.values()) == 1:
                pai = next(iter(removed))
                confs = [x.score for lab, x in prev_keys if lab == pai]
                self._post_call_pending = False
                return [Event(
                    kind="dahai", actor=0, t=t, frame=frame, pai=pai,
                    tsumogiri=False, conf=min(confs) if confs else 0.8,
                    source="own_hand",
                    evidence="副露后的下一打（无摸牌位）→ 强制手切",
                )]
            if (melds_same and not removed
                    and sum(added.values()) == 1):
                # 摸牌位没有被单独切出来（常见于四副露/暗杠后），但暗手
                # 稳定多了一张。这是一次真实的摸牌，补出 tsumo；下一手用
                # _inferred_draw 判断摸切/手切。
                pai = next(iter(added))
                self._inferred_draw = pai
                return [Event(
                    kind="tsumo", actor=0, t=t, frame=frame, pai=pai,
                    conf=0.8, source="own_hand",
                    evidence="摸牌位未单独分开，暗手多出一张 → 补出摸牌",
                )]

        # 摸牌：之前没有独立摸牌，现在出现了。
        if prev_drawn is None and cur.drawn is not None:
            ev = Event(
                kind="tsumo", actor=0, t=t, frame=frame,
                pai=cur.drawn.label, conf=cur.drawn.score, source="own_hand",
                evidence="自家出现独立摸牌位",
            )
            if Counter(x.label for x in prev.concealed) != \
                    Counter(x.label for x in cur.concealed):
                reason = "摸牌出现时暗手同时发生变化"
                self.irregular.append((t, reason))
                self.desyncs.append((t, reason))
            return [ev]

        # 打牌：之前有独立摸牌，现在消失。
        if prev_drawn is not None and cur.drawn is None:
            removed = before - after
            added = after - before
            n_before = sum(before.values())
            n_after = sum(after.values())
            if n_before - n_after == 1 and not added and sum(removed.values()) == 1:
                pai = next(iter(removed))
                tsumogiri = (Counter(x.label for x in cur.concealed)
                             == Counter(x.label for x in prev.concealed))
                involved = [prev_drawn.score]
                for lab, x in prev_keys:
                    if lab == pai:
                        involved.append(x.score)
                for lab, x in cur_keys:
                    if lab == pai or (tsumogiri and lab == prev_drawn.label):
                        involved.append(x.score)
                conf = min(involved) if involved else min(prev_drawn.score, 0.0)
                why = ("暗手集合不变，只有摸牌位消失" if tsumogiri
                       else f"暗手少了 {pai}、多了摸到的 {prev_drawn.label}")
                return [Event(
                    kind="dahai", actor=0, t=t, frame=frame, pai=pai,
                    tsumogiri=bool(tsumogiri), conf=conf, source="own_hand",
                    evidence=why + (" → 摸切" if tsumogiri else " → 手切"),
                )]
            if n_before - n_after >= 2:
                self.meld_candidates.append((t, n_before, n_after))
                self.irregular.append((t, f"暗手 {n_before}→{n_after} 张，疑似自家副露"))
            else:
                reason = "摸牌消失但暗手变化对不上一次打牌"
                self.irregular.append((t, reason))
                self.desyncs.append((t, reason))
            return []

        if prev_drawn is None and cur.drawn is None and before != after:
            if sum(before.values()) - sum(after.values()) >= 2:
                self.meld_candidates.append(
                    (t, sum(before.values()), sum(after.values())))
                removed = before - after
                meld_added = Counter(
                    x.label for x in cur.melds) - Counter(
                    x.label for x in prev.melds)
                merged_chi_pon = (
                    len(meld_added) == 3 and sum(meld_added.values()) == 3
                    and sum(removed.values()) >= 3)
                self.call_candidates.append(CallCandidate(
                    t=t, frame=frame,
                    before=tuple(x.label for x in prev.concealed),
                    after=tuple(x.label for x in cur.concealed),
                    lost=tuple(sorted(removed.elements())),
                    meld_added=tuple(sorted(meld_added.elements())),
                ))
                # 吃/碰 + 副露后打牌若在稳定状态里合并成一次暗手少 3 张，
                # 后一张打牌已经包含在 lost 里，不再等待后续强制手切。
                self._post_call_pending = not merged_chi_pon
                self.irregular.append(
                    (t, f"无摸牌位时暗手 {sum(before.values())}→"
                        f"{sum(after.values())} 张，疑似自家副露"))
            else:
                reason = "没有摸牌位，但暗手发生了变化"
                self.irregular.append((t, reason))
                self.desyncs.append((t, reason))
        elif prev_drawn is not None and cur.drawn is not None \
                and prev_drawn.label != cur.drawn.label:
            reason = "摸牌位牌名变化，仍未打出"
            self.irregular.append((t, reason))
            self.desyncs.append((t, reason))
        return []

    def _detect_kan(self, prev: OwnHandObservation,
                    cur: OwnHandObservation, t: float,
                    frame: int) -> KanCandidate | None:
        added = Counter(x.label for x in cur.melds) - \
            Counter(x.label for x in prev.melds)
        delta = len(cur.melds) - len(prev.melds)
        if delta not in (1, 4):
            return None
        known = [lab for lab in added.elements() if lab != "?"]

        if delta == 1:
            if not known:
                return KanCandidate(
                    t, frame, "kakan", "?", (), False,
                    "自家副露区新增 1 张但牌名未知，疑似加杠")
            pai = known[0]
            existing = [x.label for x in prev.melds
                        if x.label != "?" and _base(x.label) == _base(pai)]
            if len(added) != 1 or len(existing) < 3:
                return KanCandidate(
                    t, frame, "kakan", "?", (), False,
                    "自家副露区新增 1 张，但无法确认对应刻子，疑似加杠")
            return KanCandidate(
                t, frame, "kakan", pai, tuple(existing[:3]), True,
                "自家副露区新增 1 张同牌名明牌，疑似加杠")

        if not known:
            return KanCandidate(
                t, frame, "ankan", "?", (), False,
                "自家副露区新增 4 张但全部未知，疑似暗杠")
        bases = {_base(lab) for lab in known}
        if len(bases) != 1:
            return KanCandidate(
                t, frame, "ankan", "?", (), False,
                "自家副露区新增 4 张但牌名不一致，疑似暗杠")
        # 盖住的牌也可能包含赤五，优先从实际离开暗手的四张牌恢复组成。
        lost = Counter(prev.all_tiles) - Counter(cur.hand_tiles)
        if lost.total() == 4 and {_base(x) for x in lost} == bases:
            return KanCandidate(t, frame, "ankan", next(iter(bases)),
                                tuple(lost.elements()), True, "暗杠，按暗手差分保留赤牌")
        pai = Counter(known).most_common(1)[0][0]
        return KanCandidate(
            t, frame, "ankan", pai, (pai,) * 4, True,
            "自家副露区新增 4 张同牌名，疑似暗杠")


def make_observation(concealed: list[str], drawn: str | None = None,
                     *, score: float = 0.95) -> OwnHandObservation:
    """测试/调试辅助：直接由牌名构造一个 OwnHandObservation。"""
    def obs(label: str, drawn_flag: bool = False) -> TileObservation:
        return TileObservation(label=label, score=score,
                               ranked=[(label, score)],
                               box=(0, 0, 1, 1), drawn=drawn_flag)
    return OwnHandObservation(
        concealed=[obs(x) for x in concealed],
        drawn=obs(drawn, True) if drawn is not None else None,
        melds=[],
    )
