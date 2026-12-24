"""整帧 → 自家/牌河/别家结构 → LiveSession 的统一运行时。

每帧流程：

  1. FrameStream 识别自家手牌与四家牌河，生成自家摸打和牌河弃牌事件；
  2. 对别家新增弃牌调用 OpponentStreamTracker.schedule_discard；
  3. 从整帧提取三家手牌曲线并送入 OpponentStreamTracker；
  4. 自家副露候选、别家副露阻塞、结构摸切/手切与推断摸牌全部交给
     LiveSession.add_opp；
  5. LiveSession 用稳定前缀融合并驱动本地 Mortal。

别家结构跟踪器要求从干净的一局开头启动（无副露）；中途接管和副露后的
具体组成仍需后续模块。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from PIL import Image

from ..protocol import Event, RoundHeader, SEAT_TO_ACTOR
from ..vision.dora_reader import read_dora_observation
from . import opp_motion as OM
from .event_fusion import FusionIssue
from .frame_stream import FrameSignals, FrameStream
from .river_tracker import RiverRemoval, RiverTracker
from .live_session import LiveSession, SessionUpdate
from .dora_tracker import DoraTracker
from .opponent_stream import (
    OpponentCurveReader,
    OpponentHint,
    OpponentStreamTracker,
)
from .call_stream import (
    resolve_opponent_call,
    resolve_opponent_kakan,
    resolve_opponent_self_kan,
    resolve_opponent_ankan_pair,
    resolve_self_call,
    resolve_self_call_events,
)
from ..vision.meld_reader import MeldSnapshot, read_meld_snapshot

_ACTOR_TO_SEAT = {1: "right", 2: "top", 3: "left"}


@dataclass
class RuntimeUpdate:
    signals: FrameSignals
    opp_hints: list[OpponentHint]
    session: SessionUpdate


@dataclass
class _PendingOpponentCall:
    hint: OpponentHint
    next_try: float


class FrameRuntime:
    def __init__(self, session, *,
                 frame_stream: FrameStream | None = None,
                 curve_reader: OpponentCurveReader | None = None,
                 opp_tracker: OpponentStreamTracker | None = None,
                 meld_snapshot_reader=None,
                 dora_observation_reader=None,
                 tolerance: float = 1.0,
                 opp_call_retry_sec: float = 0.2,
                 gap_reset_sec: float = 0.0,
                 owns_session: bool = False):
        self.session = session
        self.frame_stream = frame_stream or FrameStream()
        self.curve_reader = curve_reader
        self.opp_tracker = opp_tracker or OpponentStreamTracker()
        self._owns_session = bool(owns_session)
        self._tolerance = float(tolerance)
        self._meld_snapshot_reader = meld_snapshot_reader or (
            lambda im, seat, hand_boxes=None: read_meld_snapshot(
                im, seat, classifier=getattr(self.frame_stream, "clf", None),
                hand_boxes=hand_boxes))
        self._dora_observation_reader = dora_observation_reader or (
            lambda im: read_dora_observation(
                im, classifier=getattr(self.frame_stream, "clf", None)))
        header = getattr(session, "header", None)
        initial_dora = ()
        if header is not None:
            dm = getattr(header, "dora_marker", None)
            if dm and dm != "?":
                initial_dora = (dm,)
        self._dora_tracker = DoraTracker(initial=initial_dora)
        self._dora_ready = bool(initial_dora)
        self._dora_window_until = float("-inf")
        self._dora_pending_kan_times: list[float] = []
        self._opp_call_retry_sec = max(0.05, float(opp_call_retry_sec))
        self._seen_self_melds = 0
        self._seen_self_calls = 0
        self._waiting_self_calls = []
        self._opp_kakan_events: list = []
        self._used_removal_idx: set[int] = set()
        self._opp_meld_snapshots: dict[str, MeldSnapshot] = {
            seat: MeldSnapshot.from_labels(seat, [])
            for seat in ("right", "top", "left")
        }
        self._pending_opp_calls: dict[str, _PendingOpponentCall] = {}
        self._own_baseline_primed = False
        # > 0 时，两帧间隔超过该值说明采集线程被卡住/漏帧，事件流可能已经
        # 缺了一段；直接暂停本局，等下一局干净发牌，绝不带着缺口继续推。
        self._gap_reset_sec = max(0.0, float(gap_reset_sec))
        self.in_replay = False
        self._last_wall_end: float | None = None
        self._seen_own_desyncs = 0
        # 牌河已经看到自家新弃牌、但手牌区这一帧完全没动（极快摸切/4fps
        # 漏掉独立摸牌位）时，用来避免重复补录已经发过的自家打牌。
        self._last_own_dahai_t: float | None = None
        self._last_own_dahai_seen_t: float | None = None
        self._unseen_own_discard: Event | None = None

    @classmethod
    def start_local(cls, header: RoundHeader, *, player_id: int = 0,
                    tolerance: float = 1.0,
                    timeout: float = 60.0,
                    self_tolerance: float = 2.0) -> "FrameRuntime":
        session = LiveSession.start_local(header, player_id=player_id,
                                           tolerance=tolerance, timeout=timeout,
                                           self_tolerance=self_tolerance)
        return cls(session, tolerance=tolerance, owns_session=True)

    def mark_processing_done(self) -> None:
        """从本帧计算完成开始计量下一次采集等待，含外层的场况识别。"""
        self._last_wall_end = time.perf_counter()

    def process(self, img: Image.Image, *, t: float, frame: int = -1,
                read_field: bool = False) -> RuntimeUpdate:
        t = float(t)
        # 用真实时钟测量“处理之外”的停顿：帧处理本身慢（OCR/推理/采集）
        # 时相邻帧时间差会变大，但那不是漏事件；只有循环在两次处理之间
        # 被卡住（窗口/抓图挂起、线程停顿）才是无法解释的盲区。
        wall_now = time.perf_counter()
        if (self._gap_reset_sec > 0 and self._last_wall_end is not None
                and wall_now - self._last_wall_end > self._gap_reset_sec):
            gap = wall_now - self._last_wall_end
            self._last_wall_end = wall_now
            update = self._interrupt(
                f"采集停顿 {gap:.1f}s，事件流可能缺一段；本局暂停",
                t=t)
            return RuntimeUpdate(
                signals=FrameSignals(own=None, grids={}, own_events=[],
                                     river_events=[], t=t, frame=frame),
                opp_hints=[], session=update)
        im = img if img.mode == "RGB" else img.convert("RGB")
        sig = self.frame_stream.process(im, t=t, frame=frame,
                                        read_field=read_field)
        if self.in_replay and sig.multiple_river_jumps:
            # 跳巡后的明牌无法恢复中间的摸打顺序，交给外层重新等待局头。
            return RuntimeUpdate(signals=sig, opp_hints=[], session=SessionUpdate())
        # 和牌结算面板可能被切成一副假牌。手牌布局已残缺且可见牌数
        # 严重不足时，交给自动换局计时，避免将面板当成副露继续推理。
        if (getattr(sig.own, "layout_incomplete", False)
                and (len(sig.own.concealed) + len(sig.own.melds) < 10
                     or getattr(sig.own, "revealed", False))):
            self._last_wall_end = time.perf_counter()
            return RuntimeUpdate(signals=sig, opp_hints=[], session=SessionUpdate())
        # 手牌跟踪器发现自身状态无法用一条 tsumo/dahai 解释（例如摸牌位
        # 出现时暗手同时变了）时，说明中间漏了事件或识别结果矛盾；此时
        # Mortal 的手牌已经不可信，必须停本局而不是继续给建议。
        tracker = getattr(self.frame_stream, "own_tracker", None)
        desyncs = list(getattr(tracker, "desyncs", None) or [])
        if len(desyncs) > self._seen_own_desyncs:
            new = desyncs[self._seen_own_desyncs:]
            self._seen_own_desyncs = len(desyncs)
            reason = "；".join(str(item[1]) for item in new)
            update = self._interrupt(f"手牌事件失步：{reason}", t=t)
            self._last_wall_end = time.perf_counter()
            return RuntimeUpdate(signals=sig, opp_hints=[],
                                 session=update)
        # 第一次处理整帧时，先把当前自家手牌设为基线。庄家开局时这份观测
        # 可能已经带独立摸牌（第 14 张）；手牌跟踪器首帧只建立基线不会发
        # tsumo，因此这里补发一次，否则第一打和后续手牌会整体错位。
        own_now = getattr(sig, "own", None)
        if not self._own_baseline_primed and own_now is not None:
            prime = getattr(getattr(self.frame_stream, "own_tracker", None),
                            "prime", None)
            if prime is not None:
                prime(own_now, t=t, frame=frame)
                self._own_baseline_primed = True
                drawn_now = getattr(own_now, "drawn", None)
                if drawn_now is not None:
                    sig.own_events.insert(0, Event(
                        kind="tsumo", actor=0, t=float(t), frame=frame,
                        pai=drawn_now.label, conf=drawn_now.score,
                        source="own_hand",
                        evidence="开局独立摸牌（庄家第 14 张）"))
        hints: list[OpponentHint] = []
        resolved_opponent_events: list = []
        failed_opponent_hints: list[OpponentHint] = []
        # 曲线先读一次：对家副露快照需要当前手牌的稳定范围来剔除
        # 混进副露区的手牌白边/牌背；下面的结构跟踪复用同一份曲线。
        if self.curve_reader is None:
            self.curve_reader = OpponentCurveReader(*im.size)
        elif (self.curve_reader.frame_w, self.curve_reader.frame_h) != im.size:
            self.curve_reader = OpponentCurveReader(*im.size)
        curves = self.curve_reader.read(im)

        # 先处理上一帧留下的对家副露候选；解析成功会立即更新结构跟踪器，
        # 这样同一帧稍后出现的副露后弃牌就能走“强制手切 + 重设基准”。
        resolved_opponent_events, failed_opponent_hints = \
            self._resolve_pending_opponent_calls(im, t, frame, curves)

        # 自家吃/碰/明杠：暗手收缩 + 牌河移除尝试配对；能配上的生成协议事件，
        # 配不上的仍落到下面的 meld 阻塞问题。
        own_tracker = self.frame_stream.own_tracker
        calls = list(getattr(own_tracker, "call_candidates", []))
        waiting_before = self._waiting_self_calls
        new_calls = waiting_before + calls[self._seen_self_calls:]
        self._waiting_self_calls = []
        self._seen_self_calls = len(calls)
        rtracker = getattr(self.frame_stream, "river_tracker", None)
        removals = list(getattr(rtracker, "removals", []))
        # 自家刚打出的牌可能在两帧之间被鸣走。只保留手牌独立确认、
        # 牌河还没确认的这一打，最多到下一张弃牌。实际移除记录优先。
        for ev in sig.own_events:
            self._unseen_own_discard = (
                ev if ev.kind == "dahai" and ev.actor == 0 and ev.conf >= 0.8
                and ev.source == "own_hand" and ev.pai not in (None, "?") else None)
        unseen = self._unseen_own_discard
        if unseen is not None and (
                t - unseen.t > 3.0 or resolved_opponent_events
                or any(r.t >= unseen.t for r in removals)
                or any(e.actor == 0 for e in sig.river_events)
                or len(sig.river_events) > 1):
            self._unseen_own_discard = None
        self_call_events = []
        handled_call_times: set[float] = set()
        for c in new_calls:
            evs = resolve_self_call_events(
                c, removals, self._used_removal_idx)
            if evs:
                self_call_events.extend(evs)
                handled_call_times.add(round(float(c.t), 3))
            elif len(c.lost) == 2 and len(c.meld_added) == 3 and t < c.t + 1.0:
                # 先看到亮牌，等牌河移除。其间禁止抢先提交后续弃牌。
                self._waiting_self_calls.append(c)
                handled_call_times.add(round(float(c.t), 3))
            elif c in waiting_before:
                hints.append(OpponentHint(
                    kind="meld", seat="self", t=float(c.t), frame=frame, conf=0.8,
                    evidence="自家副露未能匹配牌河移除"))

        # 自家副露候选：能解析为 chi/pon/daiminkan 的不再阻塞。
        candidates = self.frame_stream.own_tracker.meld_candidates
        for mt, before, after in candidates[self._seen_self_melds:]:
            if round(float(mt), 3) in handled_call_times:
                continue
            hints.append(OpponentHint(
                kind="meld", seat="self", t=float(mt), frame=frame, conf=0.8,
                evidence=f"自家暗手 {before}→{after} 张，疑似副露"))
        self._seen_self_melds = len(candidates)

        # 对家加杠只让暗手少 1 张，不会触发结构跟踪器的 meld 阈值。
        # 在该家弃牌时读取一次副露区快照，确认新增 1 张后补发这一轮事件。
        kakan_events = []
        kakan_draw_hints: list[OpponentHint] = []
        for ev in sig.river_events:
            if ev.kind != "dahai" or ev.actor not in _ACTOR_TO_SEAT:
                continue
            seat = _ACTOR_TO_SEAT[ev.actor]
            pending_call = self._pending_opp_calls.get(seat)
            if pending_call and (self._unseen_own_discard is None
                                 or pending_call.hint.t < self._unseen_own_discard.t):
                continue
            # 快速吃碰时，副露区和第一打都已读清，手牌却还在理牌，
            # 可能再过一秒才达到连续收缩阈值。先核对被鸣走的牌，
            # 否则下面的早判会给这次强制手切多补一次摸牌。
            call = self._call_before_discard(im, seat, ev, curves, removals)
            if call is not None:
                self._pending_opp_calls.pop(seat, None)
                resolved_opponent_events.append(call)
                continue
            if pending_call:
                continue
            prev_snap = self._opp_meld_snapshots[seat]
            # 加杠只可能发生在已有的三张明刻上；没有这种刻子时不必做
            # 昂贵的副露区切图与分类。
            if not any(c >= 3 for c in prev_snap.known_counts.values()):
                continue
            try:
                curr = self._read_meld_snapshot(im, seat, curves)
            except Exception:
                continue
            kakan_t = float(ev.t) - 0.03
            kan = resolve_opponent_kakan(
                seat, prev_snap, curr,
                t=kakan_t, frame=frame)
            if kan is None:
                continue
            self._opp_meld_snapshots[seat] = curr
            kakan_events.append(kan)
            kakan_draw_hints.extend([
                OpponentHint(
                    kind="draw", seat=seat, t=kakan_t - 0.02, conf=0.8,
                    frame=frame, evidence="加杠前摸牌（推断，牌名未知）"),
                OpponentHint(
                    kind="draw", seat=seat, t=kakan_t + 0.01, conf=0.8,
                    frame=frame, evidence="加杠后岭上摸牌（推断，牌名未知）"),
            ])
            try:
                self.opp_tracker.on_call_resolved(
                    seat, "kakan", since_t=float(ev.t) - 0.2)
            except AttributeError:
                pass
        self._opp_kakan_events = kakan_events
        if sig.river_events:
            self._unseen_own_discard = None

        # 牌河新增牌触发别家结构分类；别家结构跟踪器内部还有 0.45s 窗口。
        opening = self._opening_gap_hints(sig)
        hints.extend(opening)
        replayed = {h.seat for h in opening}
        for ev in sig.river_events:
            if (ev.kind == "dahai" and ev.actor in _ACTOR_TO_SEAT
                    and _ACTOR_TO_SEAT[ev.actor] not in replayed):
                self.opp_tracker.schedule_discard(
                    _ACTOR_TO_SEAT[ev.actor], ev.t, ev.frame)

        hints.extend(self.opp_tracker.update(curves, t=t, frame=frame))

        # 对家 meld 提示不直接阻塞，先给副露画面留出读取窗口。
        session_hints: list[OpponentHint] = list(failed_opponent_hints)
        session_hints.extend(kakan_draw_hints)
        for h in hints:
            if h.kind == "meld" and h.seat in ("right", "top", "left"):
                if h.seat not in self._pending_opp_calls:
                    self._pending_opp_calls[h.seat] = _PendingOpponentCall(
                        hint=h, next_try=float(h.t) + 0.8)
                continue
            session_hints.append(h)

        if self_call_events:
            self.session.add_own(self_call_events)
        if resolved_opponent_events:
            add_direct = getattr(self.session, "add_direct", None)
            if add_direct is not None:
                add_direct(resolved_opponent_events)
            else:
                self.session.add_own(resolved_opponent_events)
        if kakan_events:
            add_direct = getattr(self.session, "add_direct", None)
            if add_direct is not None:
                add_direct(kakan_events)
            else:
                self.session.add_own(kakan_events)

        kan_events = [
            e for e in list(self_call_events) + list(resolved_opponent_events)
            + list(sig.own_events) + list(kakan_events)
            if e.kind in ("daiminkan", "ankan", "kakan")]
        dora_events = []
        if kan_events:
            self._dora_window_until = max(self._dora_window_until,
                                          float(t) + 2.5)
            self._dora_pending_kan_times.extend(
                sorted(float(e.t) for e in kan_events))
        if float(t) <= self._dora_window_until:
            try:
                dora_obs = self._dora_observation_reader(im)
            except Exception:
                dora_obs = None
            if dora_obs is not None:
                if not self._dora_ready:
                    self._dora_tracker.update_observation(dora_obs)
                    self._dora_ready = True
                else:
                    for marker in self._dora_tracker.update_observation(dora_obs):
                        stamp = (self._dora_pending_kan_times.pop(0) + 0.005
                                 if self._dora_pending_kan_times else float(t))
                        dora_events.append(Event(
                            kind="dora", t=stamp, frame=frame,
                            dora_marker=marker, conf=0.85,
                            source="dora_reader",
                            evidence="杠后新增宝牌指示牌"))
        if dora_events:
            add_direct = getattr(self.session, "add_direct", None)
            if add_direct is not None:
                add_direct(dora_events)
            else:
                self.session.add_own(dora_events)
        self._recover_fast_self_discards(sig, t, frame, self_call_events)
        self.session.add_own(sig.own_events)
        self.session.add_river(sig.river_events)
        self.session.add_opp(session_hints)
        # eager 提交的安全闸门：对家副露还在延迟解析、或杠后宝牌还在 2.5s
        # 读取窗口内时，后续可能补出一条时间戳更早的事件；这段时间退回
        # 稳定窗口，避免已提交前缀被回写导致整局阻塞。
        allow_eager = not self._pending_opp_calls
        if self._waiting_self_calls:
            allow_eager = False
        if self._dora_pending_kan_times and t <= self._dora_window_until:
            allow_eager = False
        # 牌河出现尚未配对的「被鸣走」槽位时，补出的吃/碰/杠事件时间戳是
        # 那个槽位被清空的时刻（可能比现在早好几秒）。在它解析出来之前，
        # eager 不能越过这个时刻，否则旧事件会追着已提交前缀回写。5 秒
        # 窗口覆盖「槽位清空 → 对家亮牌/手牌收缩 → 副露解析」的延迟；
        # 识别抖动产生的假移除最多只让 eager 停 5 秒就失效。
        eager_cap = None
        rtracker_now = getattr(self.frame_stream, "river_tracker", None)
        # 同帧摸牌可能早于牌河确认。为上家推断摸牌（弃牌前 10 ms）保留位置。
        if isinstance(rtracker_now, RiverTracker):
            eager_cap = rtracker_now.eager_limit(t)
        # 被牌河跟踪器自行否决的假清空：同一槽位 2.5 秒内又以同一张牌补回
        # （遮挡/重排抖动）。它们已经被 suppressed_readds 记录，不应再当作
        # “可能被鸣走”而扣住后续事件。
        readded = {
            (str(item[0]), int(item[2]), str(item[3]))
            for item in (getattr(rtracker_now, "suppressed_readds", []) or [])
            if len(item) >= 4
        }
        # 没有鸣牌进行时，牌河清空只有很短的一段时间可能是真鸣牌（手牌收缩
        # 0.65 秒内就会被结构跟踪器看到）。牌河识别抖动产生的假清空如果一律
        # 扣 5 秒，会让后续所有事件退回 2 秒稳定窗口（实测一局里多次发生）。
        # 因此假清空最多扣 PROVISIONAL；一旦看到别家手牌收缩/等待鸣牌解析，
        # 继续按 5 秒窗口保护。
        _PROVISIONAL = 1.2
        call_in_progress = bool(self._pending_opp_calls)
        if not call_in_progress:
            states = getattr(self.opp_tracker, "state", None)
            if isinstance(states, dict):
                for st in states.values():
                    if (getattr(st, "shrink_since", None) is not None
                            or bool(getattr(st, "meld_emitted", False))):
                        call_in_progress = True
                        break
                    seen = getattr(st, "last_shrink_t", None)
                    # 鸣牌动画期间手牌会被手/亮牌遮住，shrink_since 会反复
                    # 清零；2.5 秒内看到过手牌收缩就继续认为是“可能正在鸣牌”。
                    if seen is not None and t - float(seen) <= 2.5:
                        call_in_progress = True
                        break
        for idx, rem in enumerate(getattr(rtracker_now, "removals", []) or []):
            if idx in self._used_removal_idx:
                continue
            # 自家牌河清空也可能是别家鸣走我们的弃牌（实测下家吃/碰自家
            # 8m：移除发生在 25.32，下一次手牌收缩 25.57 才被看到），所以
            # 自家牌河同样要参与 cap；只有被 RiverTracker 自己否决的假清空
            # （suppressed_readds）才跳过。
            if (str(rem.seat), int(rem.order), str(rem.pai)) in readded:
                continue
            rem_t = float(rem.t)
            if rem_t < t - 5.0:
                continue
            if not call_in_progress and (t - rem_t) > _PROVISIONAL:
                continue
            cap = rem_t - 1e-6
            eager_cap = cap if eager_cap is None else min(eager_cap, cap)
        if isinstance(self.session, LiveSession):
            waiting = {}
            if isinstance(self.opp_tracker, OpponentStreamTracker):
                reasons = self.opp_tracker.pending_discards()
                waiting = {(SEAT_TO_ACTOR[seat], td): reason
                           for (seat, td), reason in reasons.items()}
            update = self.session.advance(
                t, allow_eager=allow_eager, eager_cap=eager_cap,
                pending_discards=waiting)
        else:
            update = self.session.advance(t)
        self.mark_processing_done()
        return RuntimeUpdate(signals=sig, opp_hints=session_hints, session=update)

    def _opening_gap_hints(self, sig: FrameSignals) -> list[OpponentHint]:
        """补录开局停顿后与自家首打同帧出现的上游弃牌。"""
        own = getattr(sig, "gap_discard", None)
        if own is None or own not in sig.river_events or sig.own.melds:
            return []
        oya = getattr(getattr(self.session, "header", None), "oya", None)
        if oya not in (1, 2, 3):
            return []
        history = self.session.committed_events
        prefix = [e.actor for e in history if e.kind == "dahai"]
        missing = list(range(oya + len(prefix), 4))
        if (not missing or prefix != list(range(oya, oya + len(prefix)))
                or [e.kind for e in history] != ["tsumo", "dahai"] * len(prefix)
                or sorted(e.actor for e in sig.river_events) != [0, *missing]
                or any(e.t != own.t or e.conf < 0.7 or e.pai in (None, "?")
                       or e.sideways for e in sig.river_events)):
            return []
        for actor, seat in _ACTOR_TO_SEAT.items():
            orders = [s.order for s in sig.grids[seat] if s.occupied]
            if orders != ([0] if actor >= oya else []):
                return []
        # 与晚开局补录保持一致，缺失的摸切信息按手切并明确标低置信度。
        hints = []
        for actor in missing:
            seat = _ACTOR_TO_SEAT[actor]
            stamp = own.t - (4 - actor) * 0.1
            hints.extend([
                OpponentHint("draw", seat, stamp - 0.01, frame=own.frame,
                             conf=0.6, evidence="开局漏帧，按座次补录摸牌"),
                OpponentHint("discard", seat, stamp, frame=own.frame,
                             tsumogiri=False, conf=0.6,
                             evidence="开局漏帧，首打可见，摸切未知按手切补录"),
            ])
        return hints

    def _interrupt(self, note: str, *, t: float = 0.0) -> SessionUpdate:
        issue = FusionIssue(kind="runtime_desync", message=note, t=t)
        interrupt = getattr(self.session, "interrupt", None)
        if interrupt is not None:
            return interrupt(note, [issue])
        return SessionUpdate(blocked=True, note=note, blocking_issues=[issue])

    def _hand_boxes_for(self, seat: str, curves):
        """当前该家手牌在画面里的包围盒，用于从副露快照中剔除手牌。"""
        state = getattr(self.opp_tracker, "state", None)
        rows = getattr(self.curve_reader, "rows", None)
        if not isinstance(state, dict) or not isinstance(rows, dict):
            return None
        st = state.get(seat)
        row = rows.get(seat)
        if st is None or row is None or curves is None or seat not in curves:
            return None
        try:
            ready = bool(getattr(st, "ready", False))
            lo = float(getattr(st, "block_lo", 0.0))
            hi = float(getattr(st, "block_hi", 0.0))
        except (TypeError, ValueError):
            return None
        if not ready:
            return None
        return OM.hand_box_from_row(row, lo, hi, row.frame_w, row.frame_h)

    def _read_meld_snapshot(self, im: Image.Image, seat: str, curves):
        box = self._hand_boxes_for(seat, curves)
        snap = self._meld_snapshot_reader(
            im, seat, hand_boxes=[box] if box is not None else None)
        # 理牌前的手牌框可能盖住新副露。仅在少切且裸读三张均明确时重试。
        prev = self._opp_meld_snapshots[seat]
        if box is not None and 0 < snap.total - prev.total < 3:
            full = self._meld_snapshot_reader(im, seat, hand_boxes=None)
            added, delta = full.added_since(prev)
            if delta == 3 and sum(added.values()) == 3:
                return full
        return snap

    def _call_before_discard(self, im, seat, discard, curves, removals):
        candidates = [(i, rem) for i, rem in enumerate(removals)
                      if i not in self._used_removal_idx and rem.seat != seat
                      and 0 < discard.t - rem.t <= 4.0]
        unseen = self._unseen_own_discard
        if (not candidates and unseen is not None and 0.05 < discard.t - unseen.t <= 3.0
                and discard.conf >= 0.7):
            # 仅用作配对候选，不写入真实的牌河移除记录。时间放在对手
            # 强制首打之前，由下方完整的三张明牌与合法座次共同验证。
            candidates.append((None, RiverRemoval("self", -1, unseen.pai, discard.t - 0.02)))
        if not candidates:
            return None
        try:
            curr = self._read_meld_snapshot(im, seat, curves)
        except Exception:
            return None
        prev = self._opp_meld_snapshots[seat]
        # 尚无稳定的手牌收缩提示时，只用三张明牌都读全的唯一匹配。
        # 有缺牌或需要容错的情形仍交给延迟解析。
        added, delta = curr.added_since(prev)
        if delta != 3 or sum(added.values()) != 3:
            return None
        matches = []
        for i, rem in candidates:
            ev = resolve_opponent_call(seat, prev, curr, rem, frame=discard.frame)
            if (ev is not None and ev.kind in ("chi", "pon")
                    and ev.pai == rem.pai
                    and sorted((ev.pai, *ev.consumed)) == sorted(added.elements())):
                matches.append((i, ev))
        if len(matches) != 1:
            return None
        idx, ev = matches[0]
        if idx is None:
            ev = replace(ev, conf=min(ev.conf, 0.8),
                         evidence="牌河未拍到自家弃牌，手牌变化与新增三张副露完全匹配，鸣牌时刻为推断")
        self._accept_opponent_call(seat, ev, curr, idx)
        return ev

    def _accept_opponent_call(self, seat, ev, curr, idx):
        if idx is not None:
            self._used_removal_idx.add(idx)
        self._opp_meld_snapshots[seat] = curr
        resume = getattr(self.opp_tracker, "on_call_resolved", None)
        if resume is not None:
            # 牌河移除时刻才是吃碰时刻。手牌区收缩可能晚于随后的弃牌。
            resume(seat, ev.kind, since_t=float(ev.t))

    def _resolve_pending_opponent_calls(self, im: Image.Image, t: float,
                                        frame: int, curves=None):
        resolved = []
        failed: list[OpponentHint] = []
        if not self._pending_opp_calls:
            return resolved, failed
        if curves is None:
            curves = {}
        rtracker = getattr(self.frame_stream, "river_tracker", None)
        removals = list(getattr(rtracker, "removals", []))
        # 会话默认 hold=2*tolerance；必须在调用时事件滑出稳定窗口之前给出
        # 结论，否则 Session 已经无法把迟到的鸣牌事件插回正确位置。
        deadline_after_hint = max(0.8, 2.0 * self._tolerance - 0.15)
        still: dict[str, _PendingOpponentCall] = {}
        for seat, pending in self._pending_opp_calls.items():
            h = pending.hint
            # 低帧率时，“副露提示成熟”与“超时”之间可能没有下一帧。
            # 先用当前画面做最后一次核对，再决定是否阻塞。
            expired = t >= float(h.t) + deadline_after_hint
            if not expired and t < pending.next_try:
                still[seat] = pending
                continue
            pending.next_try = t + self._opp_call_retry_sec
            try:
                curr = self._read_meld_snapshot(im, seat, curves)
            except Exception:
                if expired:
                    failed.append(h)
                else:
                    still[seat] = pending
                continue
            if (not curr.added_since(
                    self._opp_meld_snapshots[seat])[1]
                    and bool(getattr(self.opp_tracker, "hand_recovered",
                                     lambda _s: False)(seat))):
                # 出牌/动画遮挡会让手牌区短暂变窄；如果很快回到基准宽度
                # 且副露区没有新增牌，就取消这次假 meld 候选。
                cancel = getattr(self.opp_tracker, "cancel_meld", None)
                if cancel is not None:
                    cancel(seat)
                continue
            best = None
            self_kan = resolve_opponent_self_kan(
                seat, self._opp_meld_snapshots[seat], curr,
                t=float(h.t), frame=frame)
            if self_kan is not None:
                best = (0.0, None, None, self_kan)
            for idx, rem in enumerate(removals):
                if best is not None:
                    break
                if idx in self._used_removal_idx or rem.seat == seat:
                    continue
                # 鸣牌后的副露亮牌/手牌收缩可能比实际弃牌晚 2 秒以上再被
                # 跟踪器发现；上游牌河移除仍应能配对。
                # 立直动画会遮住宣言牌。若收缩后才看清牌河，额外的
                # 等待时间只接受三张牌全部匹配的吃碰，禁止容错猜牌。
                delay = rem.t - float(h.t)
                if not -4.0 <= delay <= 1.5:
                    continue
                ev = resolve_opponent_call(
                    seat, self._opp_meld_snapshots[seat], curr, rem,
                    frame=frame)
                if (delay > 0.8 or expired) and ev is not None and ev.kind in ("chi", "pon"):
                    added, delta = curr.added_since(self._opp_meld_snapshots[seat])
                    if (delta != 3 or ev.pai != rem.pai
                            or sorted(added.elements()) != sorted((ev.pai, *ev.consumed))):
                        continue
                elif delay > 0.8:
                    continue
                if ev is not None and ev.kind in (
                        "chi", "pon", "daiminkan", "ankan"):
                    key = abs(float(rem.t) - float(h.t))
                    if best is None or key < best[0]:
                        best = (key, idx, rem, ev)
            if best is None:
                ankan = resolve_opponent_ankan_pair(
                    seat, self._opp_meld_snapshots[seat], curr, removals,
                    t=float(h.t), frame=frame)
                if ankan is not None:
                    best = (0.0, None, None, ankan)
                elif expired:
                    failed.append(h)
                    continue
                else:
                    still[seat] = pending
                    continue
            _key, idx, _rem, ev = best
            self._accept_opponent_call(seat, ev, curr, idx)
            resolved.append(ev)
        self._pending_opp_calls = still
        return resolved, failed

    def _recover_fast_self_discards(self, sig, t: float, frame: int,
                                    extra_events=()) -> None:
        """牌河看到自家新弃牌、但手牌区完全没变时补出极快摸切。

        4fps 下“摸牌→打出”可能整个发生在两帧之间：独立摸牌位从未出现，
        手牌集合前后也不变，手牌跟踪器无从产生事件。此时牌河已经给出
        弃牌牌名；只要手牌稳定状态确实没有独立摸牌、且没有未确认变化，
        唯一自洽的解释就是刚摸到并打出了这张牌（摸切）。这里补出
        tsumo + dahai 两个事件，让融合器把牌河事件配对掉。

        已经由手牌跟踪器发过对应打牌（或自摸）时不补，避免重复。
        """
        tracker = getattr(self.frame_stream, "own_tracker", None)
        checker = getattr(tracker, "settled_without_draw", None)
        if checker is None:
            return
        own_events = list(getattr(sig, "own_events", []) or [])
        known_own = own_events + list(extra_events or [])
        own_dahai = [e for e in known_own
                     if e.kind == "dahai" and e.actor == 0]
        for e in own_dahai:
            if self._last_own_dahai_t is None or e.t > self._last_own_dahai_t:
                self._last_own_dahai_t = float(e.t)
            self._last_own_dahai_seen_t = t

        added = []
        for ev in list(getattr(sig, "river_events", []) or []):
            if ev.kind != "dahai" or ev.actor != 0:
                continue
            if not ev.pai or ev.pai == "?":
                continue
            if any(abs(float(e.t) - float(ev.t)) <= 2.5
                   for e in own_dahai):
                continue
            if (self._last_own_dahai_t is not None
                    and float(ev.t) - self._last_own_dahai_t <= 2.5):
                continue
            if (self._last_own_dahai_seen_t is not None
                    and t - self._last_own_dahai_seen_t <= 2.0):
                continue
            own_obs = getattr(sig, "own", None)
            if own_obs is None:
                continue
            try:
                settled = bool(checker(own_obs))
            except Exception:
                settled = False
            if not settled:
                continue
            # 同一帧里即便手牌器发过别的自家事件，也说明它在正常工作；
            # 再加一道保险，避免把未配对的正常手切误补成摸切。
            if any(e.actor == 0 and e.kind in ("tsumo", "dahai")
                   and abs(float(e.t) - float(ev.t)) <= 2.5
                   for e in own_events):
                continue
            # 放在牌河事件之后极小偏移：同一时刻若还有别家打牌，先别家、
            # 再自家摸牌、再自家打牌，顺序保持合法。
            stamp = float(ev.t)
            tsumo = Event(
                kind="tsumo", actor=0, t=stamp + 0.0005,
                frame=int(getattr(ev, "frame", frame)), pai=ev.pai,
                conf=float(getattr(ev, "conf", 0.8) or 0.8),
                source="fast_tsumogiri",
                evidence="牌河出现自家弃牌，但手牌稳定状态前后完全一致 → 补出极快摸切")
            dahai = Event(
                kind="dahai", actor=0, t=stamp + 0.001,
                frame=int(getattr(ev, "frame", frame)), pai=ev.pai,
                tsumogiri=True,
                conf=float(getattr(ev, "conf", 0.8) or 0.8),
                source="fast_tsumogiri", sideways=bool(getattr(ev, "sideways", False)),
                evidence="牌河已见该弃牌；手牌无摸牌位且集合不变 → 摸切")
            added.extend([tsumo, dahai])
            own_dahai.append(dahai)
        if added:
            target = sig.own_events
            target.extend(added)
            self._last_own_dahai_t = max(
                (float(e.t) for e in added), default=self._last_own_dahai_t)
            self._last_own_dahai_seen_t = t

    def close(self) -> None:
        if self._owns_session:
            self.session.close()

    def __enter__(self) -> "FrameRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
