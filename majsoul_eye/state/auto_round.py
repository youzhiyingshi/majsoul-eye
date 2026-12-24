"""干净发牌帧检测与自动开局。

判定一局开始的视觉条件：
  · 自家暗手 13 张（庄家可以已经带一张独立摸牌，对应开局 14 张）；
  · 自家没有副露；
  · 四家牌河都为空。

这三个条件同时成立只在刚发完牌、UT 还没有弃牌时出现。检测到后读取场况、
构造 RoundHeader，启动 FrameRuntime/LiveSession。Session 因副露/缺字段阻塞
后，管理器会关闭本次 Session，重新等待下一局的干净发牌帧。

干净发牌条件再次出现且场况头变化时会自动换新 Session；场况字段完全相同的
极端情况仍可调用 ``end_round()``。优先识别和牌宣告，流局保留手牌消失判据。
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..mortal import MortalHost
from ..paths import REPO_ROOT
from ..protocol import ACTOR_TO_SEAT, Event, RoundHeader
from ..vision.field_reader import FieldObservation, FieldReader
from ..vision.own_hand import OwnHandObservation
from ..vision.replay import replay_controls_visible
from ..vision.win_sign import win_sign
from .frame_runtime import FrameRuntime
from .frame_stream import FrameStream
from .live_session import LiveSession
from .own_events import OwnHandTracker

_SEATS = ("self", "top", "left", "right")


@dataclass
class CleanStart:
    header: RoundHeader
    field: FieldObservation
    own: OwnHandObservation
    t: float
    frame: int
    drew_initial: bool
    #: 干净发牌帧被错过时，补录本局开局前已经可见的对手摸打事件。
    replay: list[Event] = field(default_factory=list)
    late: bool = False


@dataclass
class AutoUpdate:
    started: bool = False
    active: bool = False
    blocked: bool = False
    runtime_update: Any = None
    clean: CleanStart | None = None
    note: str = ""
    opening_ocr: dict | None = None

    @property
    def advice(self):
        if self.runtime_update is None:
            return None
        return self.runtime_update.session.advice


def _rivers_empty(grids) -> bool:
    try:
        for seat in _SEATS:
            if any(bool(getattr(slot, "occupied", False)) for slot in grids[seat]):
                return False
    except (KeyError, TypeError):
        return False
    return True


def _is_clean_start(own: OwnHandObservation, grids) -> bool:
    return (len(own.concealed) == 13 and len(own.melds) == 0
            and _rivers_empty(grids))


def _first_discard_called(session, header: RoundHeader, own: OwnHandObservation) -> bool:
    """首打被鸣后牌河重新为空，起手牌至多换了一张，无需再做换局 OCR。"""
    events = getattr(session, "committed_events", ())
    if len(events) > 5 or sum(e.kind == "dahai" for e in events) != 1:
        return False
    return sum((Counter(header.tehais[0]) & Counter(own.hand_tiles)).values()) >= 12


def _confident_hand(own: OwnHandObservation) -> bool:
    """开局快照的任何一张牌都不允许是低置信度/未知/牌背。

    ``start_kyoku`` 里的 13 张手牌会一直被 Mortal 当作真手牌，之后只叠加
    增量事件，不会再校准；这里必须挡住带疑问的开局快照。
    """
    if bool(getattr(own, "low_confidence", False)):
        return False
    tiles = list(own.concealed)
    if own.drawn is not None:
        tiles.append(own.drawn)
    return all(str(getattr(t, "label", "") or "") not in ("", "?")
               and not bool(getattr(t, "back", False)) for t in tiles)


def _header_key(header: RoundHeader) -> tuple:
    return (header.bakaze, int(header.kyoku), int(header.honba),
            int(header.kyotaku), int(header.oya), tuple(header.scores),
            header.dora_marker)


@dataclass
class LateStartPlan:
    """干净发牌帧被错过时，本局开局到自家第一次行动之间的可见信息。"""

    oya: int
    discards: list[tuple[int, str]]  # (actor, pai)，按发生顺序


def plan_late_start(own: OwnHandObservation, grids, oya: int
                    ) -> LateStartPlan | None:
    """在自家第一次行动前补录开局。

    条件：自家 13 张无副露、牌名全部可信、自家牌河为空；亲家不是自家；
    从亲家开始这一圈里，对手按顺序各打出恰好 1 张（当前状态是这一圈的
    前缀），且牌名已知、槽位为 0。自家第一次行动前不可能有人鸣牌，所以
    这个形状同时排除了已经有吃碰杠的牌局。
    """
    oya = int(oya)
    if oya == 0:
        return None
    if len(own.concealed) != 13 or len(getattr(own, "melds", []) or []) != 0:
        return None
    if not _confident_hand(own):
        return None
    try:
        if any(bool(getattr(s, "occupied", False)) for s in grids["self"]):
            return None
    except (KeyError, TypeError):
        return None

    order: list[int] = []
    actor = oya
    while actor != 0:
        order.append(actor)
        actor = (actor + 1) % 4

    discards: list[tuple[int, str]] = []
    seen_empty = False
    for actor in order:
        try:
            slots = list(grids[ACTOR_TO_SEAT[actor]])
        except (KeyError, TypeError):
            return None
        occupied = [s for s in slots if bool(getattr(s, "occupied", False))]
        if not occupied:
            seen_empty = True
            continue
        if seen_empty or len(occupied) != 1 \
                or int(getattr(occupied[0], "order", -1)) != 0:
            return None
        label = str(getattr(occupied[0], "label", "?") or "?")
        score = float(getattr(occupied[0], "score", 0.0) or 0.0)
        if label in ("", "?") or score < 0.5:
            return None
        discards.append((actor, label))

    for actor in (1, 2, 3):
        if actor in order:
            continue
        try:
            slots = list(grids[ACTOR_TO_SEAT[actor]])
        except (KeyError, TypeError):
            return None
        if any(bool(getattr(s, "occupied", False)) for s in slots):
            return None
    if not discards:
        return None
    return LateStartPlan(oya=oya, discards=discards)


def late_start_replay_events(plan: LateStartPlan, *, t: float,
                             frame: int = -1) -> list[Event]:
    """把开局前已发生的对手打牌补成 mjai 事件序列。

    牌名来自牌河读数；对手的摸牌牌名与摸切/手切无法回看，这里写 ``?`` +
    手切，并在 evidence 中明确标注，方便报告核对。
    """
    events: list[Event] = []
    n = len(plan.discards)
    step = 0.05
    start = float(t) - step * (2 * n) - 0.01
    for i, (actor, pai) in enumerate(plan.discards):
        tsumo_t = start + i * 2 * step
        events.append(Event(
            kind="tsumo", actor=actor, t=tsumo_t, frame=frame, pai="?",
            conf=0.6, source="late_start",
            evidence="补录：开局前已发生的别家摸牌，牌名未知"))
        events.append(Event(
            kind="dahai", actor=actor, t=tsumo_t + step, frame=frame,
            pai=pai, tsumogiri=False, conf=0.6, source="late_start",
            evidence=("补录：干净发牌帧被错过，牌河已可见该弃牌；"
                      "摸切/手切未观测，按手切处理")))
    return events


class LateStartDetector:
    """干净发牌帧被错过时，在自家第一次行动前后用可见信息补录开局。

    实时采集在非自家庄时只有发牌结束到庄家第一打之间很短的一段干净窗口，
    4fps 采集很容易整段错过；此时四家牌河不再全空，``CleanStartDetector``
    永远不会触发，整局都不会有建议。这里改为在自家第一次行动前，根据
    场况 + 这一圈对手各一张弃牌 + 自家 13 张暗手补出局头和历史事件。
    """

    def __init__(self, field_reader=None, *, retry_sec: float = 0.2):
        self._field_reader = field_reader
        self.retry_sec = max(0.0, float(retry_sec))
        self._last_try = float("-inf")
        self._last_error = ""

    @property
    def error(self) -> str:
        return self._last_error

    def reset(self) -> None:
        self._last_try = float("-inf")
        self._last_error = ""

    def _ensure_reader(self):
        if self._field_reader is None:
            self._field_reader = FieldReader()
        return self._field_reader

    def update(self, img: Image.Image, own: OwnHandObservation, grids, *,
               t: float, frame: int = -1) -> CleanStart | None:
        t = float(t)
        # 便宜的预检：自家 13 张无副露、牌名可信、自家牌河为空，且存在一个
        # 能让「对手这一圈各一张」成立的亲家候选；不满足就不做 OCR。
        if len(own.concealed) != 13 or len(getattr(own, "melds", []) or []) != 0 \
                or not _confident_hand(own):
            return None
        try:
            if any(bool(getattr(s, "occupied", False)) for s in grids["self"]):
                return None
        except (KeyError, TypeError):
            return None
        if not any(plan_late_start(own, grids, oya) is not None
                   for oya in (1, 2, 3)):
            return None
        if t - self._last_try < self.retry_sec:
            return None
        self._last_try = t
        try:
            obs = self._ensure_reader().read(img.convert("RGB"))
            self._last_error = ""
        except Exception as exc:
            self._last_error = str(exc)
            return None
        if obs.missing() or obs.oya is None:
            self._last_error = "；".join(obs.issues)
            return None
        plan = plan_late_start(own, grids, int(obs.oya))
        if plan is None:
            return None
        if obs.remaining is not None:
            expected = 69 - len(plan.discards) - (1 if own.drawn else 0)
            if abs(int(obs.remaining) - expected) > 1:
                return None
        header = obs.to_header(list(own.hand_tiles))
        return CleanStart(
            header=header, field=obs, own=own, t=t, frame=int(frame),
            drew_initial=own.drawn is not None,
            replay=late_start_replay_events(plan, t=t, frame=int(frame)),
            late=True,
        )


class CleanStartDetector:
    def __init__(self, field_reader=None, *, stable_sec: float = 0.35,
                 field_retry_sec: float = 0.25, background: bool = False):
        if stable_sec < 0 or field_retry_sec < 0:
            raise ValueError("stable_sec / field_retry_sec 必须非负")
        self._field_reader = field_reader
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="opening-ocr") if background else None
        self._job = None
        self.ocr_status = None
        self.stable_sec = float(stable_sec)
        self.field_retry_sec = float(field_retry_sec)
        self._key: tuple[str, ...] | None = None
        self._since = 0.0
        self._field: FieldObservation | None = None
        self._last_try = float("-inf")
        self._emitted_key: tuple[str, ...] | None = None
        self._error = ""

    @property
    def error(self) -> str:
        return self._error

    def close(self):
        self.reset()
        if self._pool:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def reset(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self._job = None
        self.ocr_status = None
        self._key = None
        self._since = 0.0
        self._field = None
        self._last_try = float("-inf")
        self._emitted_key = None
        self._error = ""

    def _ensure_reader(self):
        if self._field_reader is None:
            from ..vision.field_reader import FieldReader
            self._field_reader = FieldReader()
        return self._field_reader

    @staticmethod
    def _read(reader, img):
        started = time.perf_counter()
        obs = reader.read(img)
        return obs, round((time.perf_counter()-started)*1000, 2)

    def update(self, img: Image.Image, own: OwnHandObservation, grids, *,
               t: float, frame: int = -1) -> CleanStart | None:
        t = float(t)
        self.ocr_status = None
        if not _is_clean_start(own, grids) or not _confident_hand(own):
            self.reset()
            return None
        key = tuple(own.hand_tiles)
        if key != self._key:
            self.reset()
            self._key, self._since = key, t
        if key == self._emitted_key:
            return None

        try:
            result = None
            if self._job is not None:
                if not self._job.done():
                    self.ocr_status = {"state": "pending"}
                    return None
                job, self._job = self._job, None
                result = job.result()
            elif t - self._last_try >= self.field_retry_sec:
                self._last_try = t
                reader = self._ensure_reader()
                if self._pool is not None:
                    self._job = self._pool.submit(self._read, reader, img.copy())
                    # 庄家可能立即首打，给快速路径一次短暂的完成窗口。
                    if own.drawn is not None:
                        wait([self._job], timeout=.10)
                    if not self._job.done():
                        self.ocr_status = {"state": "pending"}
                        return None
                    job, self._job = self._job, None
                    result = job.result()
                else:
                    result = self._read(reader, img)
            if result is not None:
                obs, duration = result
                self.ocr_status = {"state": "done", "ms": duration,
                                   "missing": obs.missing(), "issues": obs.issues}
                self._field = obs if self._field is None else self._field.fill_from(obs)
                self._error = "；".join(obs.issues) if self._field.missing() else ""
        except Exception as exc:
            self._error = str(exc)
            self.ocr_status = {"state": "error", "error": self._error}
            return None

        if self._field is None or self._field.missing():
            return None
        if sum(self._field.scores) + 1000*self._field.kyotaku != 100000:
            self._field = None
            self._error = "开局分数和供托不符，正在重新识别"
            return None
        if self._field.remaining != 69 and t - self._since < self.stable_sec:
            return None
        header = self._field.to_header(list(own.hand_tiles))
        self._emitted_key = key
        return CleanStart(header=header, field=self._field, own=own,
                          t=t, frame=int(frame), drew_initial=own.drawn is not None)


class AutoRoundRuntime:
    """等待干净发牌帧 → 启动 FrameRuntime；阻塞后重新等待下一局。"""

    def __init__(self, *, runtime_factory, field_reader=None,
                 detector: CleanStartDetector | None = None,
                 transition_detector: CleanStartDetector | None = None,
                 late_detector: LateStartDetector | None = None,
                 watch_stream_factory=FrameStream,
                 mortal_host=None):
        self._runtime_factory = runtime_factory
        self._watch_stream_factory = watch_stream_factory
        self._watch_stream = watch_stream_factory()
        self._detector = detector or CleanStartDetector(field_reader)
        self._transition_detector = transition_detector or CleanStartDetector(
            field_reader)
        reader = field_reader
        if reader is None:
            reader = getattr(detector, "_field_reader", None)
        self._late_detector = late_detector or LateStartDetector(reader)
        self._runtime = None
        self._mortal_host = mortal_host
        self._current_header: RoundHeader | None = None
        self._in_replay = False
        self._seen_play_since_start = False
        self._own_hidden_since: float | None = None

    @classmethod
    def start_local(cls, *, player_id: int = 0, tolerance: float = 1.0,
                    timeout: float = 60.0, field_reader=None,
                    detector: CleanStartDetector | None = None,
                    gap_reset_sec: float = 1.5,
                    **kwargs) -> "AutoRoundRuntime":
        player_id = int(player_id)
        if field_reader is None:
            field_reader = FieldReader()
        # 牌面 CNN 只加载一次：每一局新建 FrameStream 时复用同一个分类器，
        # 避免开局时在采集线程里重复 torch.load 模型。
        from ..vision.classifier import load_classifier
        clf = load_classifier()
        if getattr(field_reader, "_clf", None) is None:
            try:
                field_reader._clf = clf
            except Exception:
                pass
        warm = getattr(field_reader, "warm_up", None)
        if callable(warm):
            warm()
        launcher = str(REPO_ROOT / "scripts" / "mortal_local.cmd")
        # 在后台预热 Mortal，跨局复用同一个进程：避免每局开局时在采集
        # 线程里同步等 torch/权重加载，期间漏掉整段对局。
        host = MortalHost([launcher, str(player_id), "--ack-all"],
                          warm_timeout=timeout)

        def factory(clean: CleanStart):
            session = LiveSession(
                clean.header, player_id=player_id, mortal=host.acquire(),
                ack_all=True, tolerance=tolerance, timeout=timeout,
                self_tolerance=3.0, eager=True)
            return FrameRuntime(session, tolerance=tolerance,
                                owns_session=True,
                                gap_reset_sec=gap_reset_sec,
                                frame_stream=FrameStream(classifier=clf, fast_draw=True))

        if "watch_stream_factory" not in kwargs:
            kwargs["watch_stream_factory"] = lambda: FrameStream(classifier=clf)
        if detector is None and isinstance(field_reader, FieldReader):
            detector = CleanStartDetector(field_reader, background=True)
        return cls(runtime_factory=factory, field_reader=field_reader,
                   detector=detector, mortal_host=host, **kwargs)

    @property
    def active(self) -> bool:
        return self._runtime is not None

    @property
    def runtime(self):
        return self._runtime

    def _reset_watch(self) -> None:
        self._watch_stream = self._watch_stream_factory()
        self._detector.reset()
        self._transition_detector.reset()
        self._late_detector.reset()
        self._current_header = None
        self._in_replay = False
        self._seen_play_since_start = False
        self._own_hidden_since = None

    def _start_runtime(self, clean: CleanStart, im: Image.Image, *, grids,
                       t: float, frame: int, read_field: bool):
        self._runtime = self._runtime_factory(clean)
        self._current_header = clean.header
        self._in_replay = replay_controls_visible(im)
        if isinstance(self._runtime, FrameRuntime):
            self._runtime.in_replay = self._in_replay
        self._seen_play_since_start = False
        self._own_hidden_since = None
        self._transition_detector.reset()
        # 第一打可能在开局 OCR 期间就已出现。若再等两帧才建立基线，
        # 首打会被吞掉，补录的第一张牌被鸣走时也不会产生移除记录。
        river = getattr(self._runtime.frame_stream, "river_tracker", None)
        if river is not None:
            river.prime(grids, t=t, frame=frame)
        # 补录的开局前事件先进入 Session 的直通通道（不参与配对），
        # 这样同一帧内自家摸牌/后续事件按正确顺序接在它们之后。
        replay = list(getattr(clean, "replay", None) or [])
        if replay:
            add_direct = getattr(self._runtime.session, "add_direct", None)
            if add_direct is not None:
                add_direct(replay)
        # 庄家开局自带第 14 张时：先把无摸牌的 13 张设为基线，
        # 让同一个发牌帧触达一次正常摸牌状态，后续稳定后发 tsumo。
        try:
            tracker: OwnHandTracker = self._runtime.frame_stream.own_tracker
            base = OwnHandObservation(
                concealed=list(clean.own.concealed), drawn=None,
                melds=list(clean.own.melds))
            tracker.prime(base, t=clean.t, frame=clean.frame)
        except AttributeError:
            pass
        return self._runtime.process(im, t=t, frame=frame,
                                     read_field=read_field)

    def end_round(self) -> None:
        """手动结束当前 Session；之后重新等待下一局的干净发牌帧。"""
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self._reset_watch()

    def process(self, img: Image.Image, *, t: float, frame: int = -1,
                read_field: bool = False) -> AutoUpdate:
        im = img if img.mode == "RGB" else img.convert("RGB")
        # 牌谱切换观察座位会同时换掉整副暗手和相对庄位。先结束旧视角，
        # 让新视角从当前帧重新校验开局，避免把两家的手牌送进同一会话。
        switched = False
        if (self._in_replay and self._current_header is not None
                and im.size == (1920, 1080) and replay_controls_visible(im)):
            dealer, ratios = FieldReader.read_dealer(im)
            if (dealer is not None and dealer != self._current_header.oya
                    and max(ratios.values()) > 0.14):
                self.end_round()
                switched = True
        if self._runtime is None:
            sig = self._watch_stream.process(im, t=t, frame=frame,
                                             read_field=False)
            clean = self._detector.update(im, sig.own, sig.grids,
                                          t=t, frame=frame)
            ocr = getattr(self._detector, "ocr_status", None)
            late = False
            if clean is None:
                # 非自家庄时干净窗口可能只有发牌结束到庄家第一打之间的
                # 很短一段，错过了就在自家第一次行动前补录开局。
                clean = self._late_detector.update(
                    im, sig.own, sig.grids, t=t, frame=frame)
                late = clean is not None
            if clean is None:
                if switched:
                    return AutoUpdate(active=False, note="牌谱视角切换，本局结束，等待重新识别")
                return AutoUpdate(active=False,
                                  opening_ocr=ocr, note=self._detector.error
                                  or self._late_detector.error)
            update = self._start_runtime(clean, im, grids=sig.grids, t=t, frame=frame,
                                         read_field=read_field)
            return AutoUpdate(started=True, active=True,
                              runtime_update=update, clean=clean,
                              opening_ocr=ocr, note="late start" if late else "")

        # 和牌特效会盖住牌河和手牌，必须在更新跟踪器前结束本局。
        win = win_sign(im)
        if win:
            self.end_round()
            return AutoUpdate(active=False, note=f"{win}，本局结束")

        update = self._runtime.process(im, t=t, frame=frame,
                                       read_field=read_field)
        if (self._in_replay and getattr(getattr(update, "signals", None),
                                        "multiple_river_jumps", False)):
            self.end_round()
            return AutoUpdate(active=False, note="牌谱跳巡，本局结束，等待重新识别开局")
        blocked = bool(getattr(update.session, "blocked", False))
        if blocked:
            note = getattr(update.session, "note", "") or "Session 已阻塞"
            self._runtime.close()
            self._runtime = None
            self._reset_watch()
            if self._mortal_host is not None and any(
                    issue.kind == "mortal_error"
                    for issue in getattr(update.session, "blocking_issues", ())):
                self._mortal_host.restart()
            return AutoUpdate(active=False, blocked=True,
                              runtime_update=update, note=note)

        # 和牌/流局结算画面会隐藏自家手牌区，手牌跟踪器会把这次“暗手变 0”
        # 当成副露候选并最终阻塞。这里把持续看不到暗手视为本局结束，主动
        # 关闭 Session，等待下一局干净发牌。
        sig_now = getattr(update, "signals", None)
        own_now = getattr(sig_now, "own", None) if sig_now is not None else None
        if own_now is not None:
            concealed_n = len(getattr(own_now, "concealed", []))
            melds_n = len(getattr(own_now, "melds", []))
            # melds 已经逐张存牌。结算图误切出的三块不能按九张算。
            ending = (concealed_n == 0 or concealed_n + melds_n < 10
                      or getattr(own_now, "revealed", False))
            if ending:
                if self._own_hidden_since is None:
                    self._own_hidden_since = float(t)
                elif float(t) - self._own_hidden_since >= (
                        1.6 if getattr(own_now, "center_obscured", False) else 0.8):
                    self._runtime.close()
                    self._runtime = None
                    self._reset_watch()
                    return AutoUpdate(
                        active=False, runtime_update=update,
                        note="自家手牌区异常/持续消失，本局结束，等待下一局")
            else:
                self._own_hidden_since = None

        # 运行中再次出现“四家牌河空 + 自家 13 张无副露”的干净状态：
        # 首打被鸣也可能出现空河。排除后再读取场况，局头变化时换新 Session。
        sig_now = getattr(update, "signals", None)
        if sig_now is not None and self._current_header is not None:
            clean_now = _is_clean_start(sig_now.own, sig_now.grids)
            if not clean_now:
                self._seen_play_since_start = True
                self._transition_detector.reset()
            elif self._seen_play_since_start and not _first_discard_called(
                    self._runtime.session, self._current_header, sig_now.own):
                clean = self._transition_detector.update(
                    im, sig_now.own, sig_now.grids, t=t, frame=frame)
                # 此处的局头 OCR 在 FrameRuntime.process 返回后执行，
                # 不应把它的耗时算成下一次抓图停顿。
                if isinstance(self._runtime, FrameRuntime):
                    self._runtime.mark_processing_done()
                if clean is not None and \
                        _header_key(clean.header) != _header_key(self._current_header):
                    self._runtime.close()
                    self._runtime = None
                    new_update = self._start_runtime(
                        clean, im, grids=sig_now.grids, t=t, frame=frame, read_field=read_field)
                    return AutoUpdate(started=True, active=True,
                                      runtime_update=new_update, clean=clean,
                                      note="detected new round")
        return AutoUpdate(active=True, runtime_update=update)

    def close(self) -> None:
        self.end_round()
        if isinstance(self._detector, CleanStartDetector):
            self._detector.close()
        host = self._mortal_host
        if host is not None:
            self._mortal_host = None
            try:
                host.close()
            except Exception:
                pass

    def __enter__(self) -> "AutoRoundRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
