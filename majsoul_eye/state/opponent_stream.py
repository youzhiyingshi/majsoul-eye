"""别家手牌结构的流式输入与摸切/手切分类。

职责边界：
  · 从整帧提取三家暗牌手牌的 1D 曲线（对家 pext，上下家用 2D 掩码的最长
    竖段曲线）；
  · 收到某家“牌河新增一张牌”的时刻后，用打牌后的手牌结构判断是摸切还是
    手切：证据足够时提前给出，遮挡时等满 td..td+0.9s 的兜底窗口；
  · 检测手牌区稳定缩小（吃碰杠造成手牌变少），输出 ``meld`` 阻塞事件。

副露候选交给 FrameRuntime 核对副露区和牌河；确认吃碰后第一打为手切。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from PIL import Image

from . import opp_events as OE
from . import opp_motion as OM

OPP_SEATS = ("top", "left", "right")
_MIN_INIT_PITCH = 32.0


@dataclass
class OpponentHint:
    """兼容 event_fusion 原始别家事件的轻量对象。"""

    kind: str                 # discard / meld
    seat: str
    t: float
    tsumogiri: bool | None = None
    conf: float = 0.8
    frame: int = -1
    delta: int | None = None
    evidence: str = ""


class OpponentCurveReader:
    """整帧 RGB → 对家/上家/下家的手牌曲线。"""

    def __init__(self, frame_w: int = 1920, frame_h: int = 1080):
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.rows = {
            # 与 probe_opp/probe_video 的曲线标尺一致：u 轴用全尺寸，
            # 侧家 mask_strip 才降采样到 0.5 再映射回全尺寸曲线。
            seat: OM.QuadRow(seat, self.frame_w, self.frame_h, scale=1.0)
            for seat in OPP_SEATS
        }

    @staticmethod
    def _emote_over_hand(rgb: np.ndarray, seat: str) -> bool:
        """侧家头像旁的表情框会遮住暗牌，包括副露后牌列的端点。"""
        h, w = rgb.shape[:2]
        # 1920×1080 下的表情框内缘。两侧互为镜像，按窗口尺寸缩放。
        x0, x1 = round(w * 222 / 1920), round(w * 376 / 1920)
        if seat == "right":
            x0, x1 = w - x1, w - x0
        area = rgb[round(h * 352 / 1080):round(h * 505 / 1080), x0:x1]
        if min(area.shape[:2]) < 8:
            return False
        # 同时检查上沿、侧边的深蓝或紫色底和内部亮色图案。亮区不计橙色
        # 牌背，否则手掠过时的阴影加上牌背会被误当成表情框。
        r, g, b = area[..., 0], area[..., 1], area[..., 2]
        dark = (r < 35) & (g < 45) & (b < 78) & (b > r)
        # 紫底表情的边缘比牌桌亮，且红分量明显高于绿分量。
        # 先转有符号数，避免手牌白边的 RGB 差值溢出。
        red = r.astype(np.int16)
        purple = (red > 65) & (red - g > 10) & (b - red > 22) & (b > 115)
        edge = max(1, round(area.shape[1] * 0.04))
        # 白色大头像表情没有蓝紫底。要求中性亮色覆盖整块区域的
        # 左右两半，且框内存在近黑描边，排除橙色牌背旁的白边。
        white = (g > 195) & (abs(red - g) < 20) & (abs(red - b) < 20)
        middle = area.shape[1] // 2
        if (white.mean() > 0.42 and white[:, :middle].mean() > 0.28
                and white[:, middle:].mean() > 0.28
                and ((r < 35) & (g < 35) & (b < 35)).mean() > 0.02):
            return True
        return (((g > 135) & (b > 135)).mean() > 0.15
                and any(mask[:edge].mean() > 0.20
                        and mask[:, :edge].mean() + mask[:, -edge:].mean() > 0.30
                        for mask in (dark, purple)))

    @staticmethod
    def _longest_run_curve(strip: np.ndarray) -> np.ndarray:
        mb = strip > 0
        h, w = mb.shape
        best = np.zeros(w, np.int32)
        cur = np.zeros(w, np.int32)
        for row in mb:
            cur = np.where(row, cur + 1, 0)
            np.maximum(best, cur, out=best)
        return np.repeat(best.astype(np.float32) * 2.0, 2)

    def read(self, img: Image.Image) -> dict[str, np.ndarray]:
        rgb = np.asarray(img if img.mode == "RGB" else img.convert("RGB"))
        bgra = rgb[..., ::-1]
        out: dict[str, np.ndarray] = {}
        for seat in OPP_SEATS:
            row = self.rows[seat]
            if seat == "top":
                _prof, _th, ext = row.profile_row(
                    bgra, bgra=True, want_extent=True, exclude_box=None)
                out[seat] = np.asarray(ext, dtype=np.float32)
            else:
                strip = row.mask_strip(bgra, bgra=True, scale=0.5)
                curve = self._longest_run_curve(strip)
                if self._emote_over_hand(rgb, seat):
                    # 保留帧时刻，用空曲线让初始化、收缩和手切判定跳过遮挡。
                    curve.fill(0)
                out[seat] = curve
        return out


@dataclass
class _SeatState:
    ready: bool = False
    initialized_at: float | None = None
    init_tiles: int = 13
    init_since: float = float("-inf")
    pitch: float = 0.0
    region_lo: float = 0.0
    region_hi: float = 0.0
    reserve: float = 0.0
    block_lo: float = 0.0
    block_hi: float = 0.0
    base_width: float = 0.0
    from_mask: bool = False
    shrink_since: float | None = None
    #: 最近一次看到手牌收缩（吃碰杠动画）的时刻；遮挡会让 shrink_since
    #: 重置，但这个时刻用来判断“这次牌河移除可能正在被鸣”，供实时链路
    #: 决定是否要扣住后续事件等鸣牌解析。
    last_shrink_t: float | None = None
    meld_emitted: bool = False
    last_discard_t: float | None = None
    awaiting_post_call: bool = False
    awaiting_daiminkan: bool = False
    kan_min_drop: float = 2.4
    kan_max_drop: float = 4.5
    rebase_min_drop: float = 1.0
    rebase_max_drop: float | None = None
    suppress_next_draw: bool = False
    rebase_waiting: bool = False
    pending: list[tuple[float, int]] = field(default_factory=list)
    seen_pending_t: set[float] = field(default_factory=set)


class _WindowModel:
    """把曲线的某个时间窗口包装成 opp_events._hand_union 需要的对象。"""

    def __init__(self, curves, times, pitch: float, region_lo: float,
                 region_hi: float, reserve: float, from_mask: bool):
        self.curves = curves
        self.times = times
        self.pitch = float(pitch)
        self.region_lo = float(region_lo)
        self.region_hi = float(region_hi)
        self.reserve = float(reserve)
        self.from_mask = bool(from_mask)
        self.regions = np.full(len(times), self.region_lo, dtype=np.float32)


class OpponentStreamTracker:
    """逐帧收入别家曲线，按牌河弃牌时刻给出摸切/手切结构提示。"""

    def __init__(self, *, init_frames: int = 6, after_window: float = 0.9,
                 early_window: float = 0.18,
                 meld_hold_sec: float = 0.65,
                 infer_opponent_draws: bool = True,
                 unknown_deadline: float = 1.7):
        if init_frames < 3:
            raise ValueError("init_frames 至少 3")
        if unknown_deadline < after_window:
            unknown_deadline = after_window
        self.init_frames = int(init_frames)
        self.after_window = float(after_window)
        self.early_window = float(early_window)
        self.meld_hold_sec = float(meld_hold_sec)
        self.infer_opponent_draws = bool(infer_opponent_draws)
        # 判定窗口里全是被手/鸣牌动画遮住的帧时，先不急着发“tsumogiri 未知”
        # 的阻塞 hint；继续等到这个上限再下结论（必须小于融合器的 hold 秒数，
        # 默认 2.0，否则缺结构事件会先变成另一个阻塞问题）。
        self.unknown_deadline = float(unknown_deadline)
        self.curves: dict[str, list[np.ndarray]] = {s: [] for s in OPP_SEATS}
        self.times: dict[str, list[float]] = {s: [] for s in OPP_SEATS}
        self.state: dict[str, _SeatState] = {
            s: _SeatState(from_mask=s in ("left", "right")) for s in OPP_SEATS
        }

    def ready(self, seat: str) -> bool:
        return self.state[seat].ready

    def pending_discards(self) -> dict[tuple[str, float], str]:
        """只报告仍在等待证据的弃牌，便于融合器限时等待及记录原因。"""
        waiting = {}
        for seat, st in self.state.items():
            if not st.pending:
                continue
            if st.awaiting_post_call:
                reason = "等待吃碰后的第一打"
            elif st.rebase_waiting or st.awaiting_daiminkan:
                reason = "副露后手牌宽度未重新确认"
            elif st.meld_emitted:
                reason = "等待确认副露"
            elif not st.ready:
                reason = "尚未取得稳定的手牌宽度"
            else:
                reason = "出牌后手牌被遮挡或仍在变化"
            for td, _ in st.pending:
                times = [t for t in self.times[seat][-20:] if t >= td]
                gap = max((b - a for a, b in zip(times, times[1:])), default=0.0)
                waiting[seat, td] = f"{reason}，判定窗口 {len(times)} 帧，最大间隔 {gap:.2f}s"
        return waiting

    def schedule_discard(self, seat: str, t: float, frame: int = -1) -> None:
        if seat not in self.state:
            raise ValueError(f"未知别家座位：{seat}")
        key = round(float(t), 3)
        st = self.state[seat]
        if key in st.seen_pending_t:
            return
        st.seen_pending_t.add(key)
        st.pending.append((float(t), int(frame)))

    def on_call_resolved(self, seat: str, kind: str, *,
                         since_t: float | None = None) -> None:
        """对家吃/碰已被解析后调用：等待其副露后的强制弃牌并重设手牌区。"""
        if seat not in self.state:
            raise ValueError(f"未知别家座位：{seat}")
        if kind not in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            raise ValueError("当前只支持吃/碰/明杠/暗杠/加杠后的手牌区恢复")
        st = self.state[seat]
        st.meld_emitted = True
        st.shrink_since = None
        st.awaiting_post_call = kind in ("chi", "pon")
        # 补录开局后首打就被碰走时，可能只采到副露后的短手牌。
        # 此时不存在可供比较的 13 张基准，直接用第一打后的短牌列标定。
        if st.awaiting_post_call and (not st.ready or (
                since_t is not None and st.initialized_at is not None
                and since_t <= st.initialized_at)):
            st.ready = False
            st.init_tiles = max(1, st.init_tiles - 3)
        st.awaiting_daiminkan = kind in ("daiminkan", "ankan", "kakan")
        # 碰后暗手 10 张，摸牌加杠、岭上摸牌再弃牌后仍为 10 张。
        # 允许稳定牌列保持原宽，不能一直等它再缩短一张。
        st.kan_min_drop = -0.25 if kind == "kakan" else 2.0
        st.kan_max_drop = {"daiminkan": 4.5, "ankan": 4.5,
                           "kakan": 2.5}.get(kind, 4.5)
        st.rebase_min_drop = 2.0 if kind in ("chi", "pon") else 1.0
        st.rebase_max_drop = 4.5 if kind in ("chi", "pon") else None
        st.suppress_next_draw = kind == "kakan"
        st.rebase_waiting = False
        # 亮牌解析慢于强制首打时，该弃牌已送给融合器。不能把下一巡
        # 当成首打，否则连续两次吃碰会一直等不到正确的短手牌长度。
        if (st.awaiting_post_call and since_t is not None
                and st.last_discard_t is not None and st.last_discard_t >= since_t):
            st.awaiting_post_call = False
            st.rebase_waiting = st.ready
            st.meld_emitted = st.ready
        # 解析副露需要等亮牌动画，期间该家的副露后弃牌可能已经出现。
        # 这些弃牌不能丢；保留 call 之后的部分，解析完成后按强制手切补处理。
        if since_t is not None:
            st.pending = [p for p in st.pending if p[0] >= since_t - 0.25]
        st.pending.sort(key=lambda p: p[0])

    def _try_rebase(self, seat: str, t: float, frame: int, *,
                    min_drop: float = 1.0, allow_tail: bool = False,
                    max_drop: float | None = None) -> bool:
        """在副露后弃牌落定、手牌只剩较短的连续块时重设手牌区。"""
        st = self.state[seat]
        if not st.ready or not self.curves[seat] or st.pitch <= 0:
            return False
        obs = OE._observe_curve(self.curves[seat][-1], st.pitch,
                                st.region_lo, st.region_hi,
                                t=t, i=len(self.times[seat]) - 1)
        if not obs.ok or (obs.tail and not allow_tail):
            return False
        far_anchor = obs.hi >= st.region_hi - 0.60 * st.pitch
        shorter = 1.0 * st.pitch <= obs.width <= \
            st.base_width - min_drop * st.pitch
        if max_drop is not None and \
                obs.width < st.base_width - max_drop * st.pitch:
            # 杠/鸣牌的“杠”字或手部动画会把半排手牌挡住，不能把只露出
            # 一部分的短块当成新的完整基准。
            return False
        if not (far_anchor and shorter):
            return False
        st.block_lo = float(obs.lo)
        st.block_hi = float(obs.hi)
        st.base_width = float(obs.width)
        st.region_lo = max(0.0, float(obs.lo) - st.reserve)
        st.meld_emitted = False
        st.shrink_since = None
        st.last_shrink_t = None
        st.awaiting_post_call = False
        st.awaiting_daiminkan = False
        st.kan_min_drop = 2.4
        st.rebase_waiting = False
        return True

    def hand_recovered(self, seat: str, *, tolerance: float = 0.6) -> bool:
        """当前手牌块宽度是否已回到原基准（用于取消动画造成的假副露）。"""
        st = self.state.get(seat)
        if st is None or not st.ready or not self.curves[seat] or st.pitch <= 0:
            return False
        obs = OE._observe_curve(
            self.curves[seat][-1], st.pitch, st.region_lo, st.region_hi,
            t=float(self.times[seat][-1]),
            i=len(self.times[seat]) - 1)
        if not obs.ok or obs.tail:
            return False
        return obs.width >= st.base_width - tolerance * st.pitch

    def cancel_meld(self, seat: str) -> None:
        """取消尚未被证明的 meld 候选；保留期间的弃牌，随后按正常流程处理。"""
        st = self.state.get(seat)
        if st is None:
            return
        st.meld_emitted = False
        st.shrink_since = None
        st.last_shrink_t = None
        st.awaiting_post_call = False
        st.awaiting_daiminkan = False
        st.rebase_waiting = False
        st.suppress_next_draw = False

    def _try_init(self, seat: str) -> None:
        st = self.state[seat]
        # 首打可能与发牌动画相接。临近判定期限时，用最近三帧等宽的
        # 完整牌列标定，避免一帧早期遮挡让首打一直等不到结构事件。
        n = self.init_frames
        urgent = bool(st.pending) and self.times[seat][-1] - st.pending[0][0] >= self.after_window
        if urgent:
            n = 3
        if (st.ready or st.awaiting_post_call
                or len(self.curves[seat]) < n
                or self.times[seat][-n] < st.init_since):
            return
        # 用最新的 init_frames 帧，而不是开局的固定前几帧。开局余数为 69 时，
        # 对手手牌可能还在发牌动画里；只有最近这一段都已是完整 13 张，才锁定
        # 手牌区。否则会把残缺手牌的中位宽度当基准，整局无法恢复。
        recent = self.curves[seat][-n:]
        if urgent:
            # 首打期间可能间隔一帧全遮挡。只跳过完全没有牌背的帧，
            # 不跳过宽度不符的观测，防止把真正收缩前后的两段手牌拼在一起。
            recent = [curve for stamp, curve in zip(self.times[seat][-6:], self.curves[seat][-6:])
                      if stamp >= max(st.init_since, self.times[seat][-1] - 2.5)
                      and np.any(curve)][-n:]
            if len(recent) < n:
                return
        curves = np.stack(recent)
        widths: list[float] = []
        for curve in curves:
            gs = OE._groups(curve, 40.0)
            if not gs:
                return
            a, b = max(gs, key=lambda g: g[1])
            widths.append(float(b - a))
        max_w, min_w = max(widths), min(widths)
        if max_w < st.init_tiles * _MIN_INIT_PITCH:
            return
        # 初始化时手牌必须连续几帧宽度一致（相差不超过约 1 格）。
        # 旧阈值允许 2.5 格差异：起手动画/手牌被挡时，6 帧里只要有一两帧
        # 露出 13 张、其余是 10~11 张，就会把偏短的手牌区当成 13 张基准锁死，
        # 之后手牌恢复全宽，所有“干净手牌”都会被跨度检查拒绝，最终所有
        # 别家弃牌都判成 tsumogiri 未知。
        if min_w < max_w - max(6.0, max_w / st.init_tiles):
            return
        if n < self.init_frames and max_w - min_w > 0.25 * max_w / st.init_tiles:
            return
        pitch = widths[0] / st.init_tiles
        if not (_MIN_INIT_PITCH <= pitch < 160):
            return
        try:
            blo, bhi, lo, hi = OE._initial_region(curves, pitch,
                                                  from_mask=st.from_mask)
        except ValueError:
            return
        st.pitch = float(pitch)
        st.block_lo, st.block_hi = float(blo), float(bhi)
        st.region_lo, st.region_hi = float(lo), float(hi)
        st.reserve = OE.DRAW_RESERVE * st.pitch
        st.base_width = float(bhi - blo)
        st.ready = True
        st.initialized_at = self.times[seat][-1]

    def _observe(self, seat: str, t: float, frame: int) -> OpponentHint | None:
        st = self.state[seat]
        if not st.ready or st.meld_emitted:
            return None
        curve = self.curves[seat][-1]
        obs = OE._observe_curve(curve, st.pitch, st.region_lo,
                                st.region_hi, t=t, i=len(self.times[seat]) - 1)
        if not obs.ok:
            st.shrink_since = None
            return None
        far_anchor = obs.hi >= st.region_hi - 0.55 * st.pitch
        shrunk = far_anchor and not obs.tail and \
            obs.width <= st.base_width - 1.4 * st.pitch
        if shrunk:
            # 从中间抽牌时整排会被一条窄缝分成两段。单看最长段会把
            # 13 张误判成 6~7 张，尤其是庄家起手含独立摸牌时。
            # 连续块之间最多缺一格时，按两段的外沿判断是否真的收缩。
            for lo, hi in reversed(OE._groups(curve, st.pitch)):
                # 庄家 14 张连成一排时标定会多算一张。抽走靠近摸牌位
                # 的牌后，独立摸牌与主牌列之间会同时留下抽牌洞和原间隙。
                gap_limit = 1.65 if 0.65 <= (hi - lo) / st.pitch <= 1.3 else 1.35
                if (lo >= st.region_lo - 0.15 * st.pitch
                        and 0 <= obs.lo - hi <= gap_limit * st.pitch
                        and obs.hi - lo > st.base_width - 1.4 * st.pitch):
                    shrunk = False
                    break
        if not shrunk:
            st.shrink_since = None
            # 这里不清 last_shrink_t：鸣牌动画里手牌会短暂又显示成基准宽度
            # （实测 237.18 收缩 → 237.93 短暂复原 → 238.68 再次稳定收缩），
            # 清掉会让实时链路的 eager 保护提前失效；让它按 2.5 秒自然过期，
            # 真正的假收缩由 cancel_meld / _try_rebase 清除。
            return None
        st.last_shrink_t = t
        if st.shrink_since is None:
            st.shrink_since = t
        if t - st.shrink_since >= self.meld_hold_sec:
            st.meld_emitted = True
            return OpponentHint(
                kind="meld", seat=seat, t=st.shrink_since, frame=frame,
                conf=0.9,
                evidence=(f"手牌区稳定缩小到 {obs.width / st.pitch:.1f} 格"
                          f"（初始 {st.base_width / st.pitch:.1f} 格）→ 疑似副露"),
            )
        return None

    def _window_clean(self, seat: str, t_discard: float, t_end: float):
        """取 td 附近窗口里可用的手牌几何观测。"""
        st = self.state[seat]
        times = np.asarray(self.times[seat], dtype=np.float64)
        if not self.curves[seat] or len(times) == 0:
            return []
        # 只取 td 前后的小窗口，避免复制整局曲线。
        i0 = max(0, int(np.searchsorted(times, t_discard - 0.02)))
        i1 = min(len(times) - 1, int(np.searchsorted(times, t_end)))
        curves = np.stack(self.curves[seat][i0:i1 + 1])
        win = _WindowModel(curves, times[i0:i1 + 1], st.pitch,
                           st.region_lo, st.region_hi, st.reserve, st.from_mask)
        clean = []
        for rel in range(len(win.times)):
            u = OE._hand_union(win, rel)
            if u is None or not u["full"]:
                continue
            base = win.region_lo + win.reserve
            expected = win.region_hi - base
            if expected > 0 and u["span"] >= expected - 2.5 * st.pitch \
                    and u["hi"] <= win.region_hi + 0.6 * st.pitch:
                clean.append((float(win.times[rel]), u))
        return clean

    @staticmethod
    def _hand_cut_metrics(st: _SeatState, clean):
        p = st.pitch
        hole = max((u["hole"] for _t, u in clean), default=0.0)
        far = max((max(0.0, st.region_hi - u["hi"]) / p for _t, u in clean),
                  default=0.0)
        near = max((max(0.0, u["lo"] - u["base"]) / p for _t, u in clean),
                   default=0.0)
        return hole, far, near

    def _classify(self, seat: str, t_discard: float, frame: int,
                  t_now: float | None = None) -> OpponentHint:
        st = self.state[seat]
        if not self.curves[seat] or not self.times[seat]:
            return OpponentHint("discard", seat, t_discard, tsumogiri=None,
                                conf=0.2, frame=frame,
                                evidence="没有可用的手牌曲线")
        window_end = t_discard + self.after_window
        if t_now is not None:
            window_end = max(window_end, min(float(t_now), float(t_discard) + self.unknown_deadline))
        clean = self._window_clean(seat, t_discard, window_end)
        p = st.pitch
        hole, far, near = self._hand_cut_metrics(st, clean)
        late = [u for tt, u in clean if tt >= t_discard + 0.15]
        tail_late = any(u["tail"] for u in late) if late else True
        if clean and (hole >= 0.55 * p or far >= OE.FAR_RETREAT_TILES
                      or near >= 0.55):
            ev = "手牌区结构变化 → 手切"
            return OpponentHint("discard", seat, t_discard, tsumogiri=False,
                                conf=0.9, frame=frame, evidence=ev)
        if clean and not tail_late:
            return OpponentHint("discard", seat, t_discard, tsumogiri=True,
                                conf=0.88, frame=frame,
                                evidence="第4-6段手牌无空洞、摸牌位消失 → 摸切")
        return OpponentHint("discard", seat, t_discard, tsumogiri=None,
                            conf=0.3, frame=frame,
                            evidence="判定窗口内没有干净的手牌观测 → 未知")

    def _classify_early(self, seat: str, t_discard: float, t_now: float,
                        frame: int) -> OpponentHint | None:
        """证据已经能区分摸切/手切时提前给出判定，不等满 after_window。

        实时链路原来固定等 0.9s 才分类，导致鸣牌建议和自家摸牌建议都被拖慢。
        打牌后第一段干净手牌通常已足够：有空洞/远端或近端内缩 → 手切；
        摸牌位消失且无空洞 → 摸切。证据不足时返回 None 继续等。
        """
        st = self.state[seat]
        if not self.curves[seat] or not self.times[seat]:
            return None
        if t_now < t_discard + self.early_window - 1e-9:
            return None
        clean = self._window_clean(seat, t_discard, t_now)
        if not clean:
            return None
        p = st.pitch
        hole, far, near = self._hand_cut_metrics(st, clean)
        if hole >= 0.55 * p or far >= OE.FAR_RETREAT_TILES or near >= 0.55:
            return OpponentHint("discard", seat, t_discard, tsumogiri=False,
                                conf=0.9, frame=frame,
                                evidence="手牌区结构变化 → 手切")
        late = [u for tt, u in clean
                if tt >= t_discard + self.early_window - 1e-9]
        if late and not any(u["tail"] for u in late):
            return OpponentHint("discard", seat, t_discard, tsumogiri=True,
                                conf=0.85, frame=frame,
                                evidence="摸牌位消失且手牌区无空洞 → 摸切")
        return None

    def update(self, curves_by_seat: Mapping[str, np.ndarray], *,
               t: float, frame: int = -1) -> list[OpponentHint]:
        """收到一帧曲线；返回刚成熟的结构事件（meld/discard）。"""
        t = float(t)
        out: list[OpponentHint] = []
        for seat in OPP_SEATS:
            if seat not in curves_by_seat:
                continue
            self.curves[seat].append(
                np.asarray(curves_by_seat[seat], dtype=np.float32))
            self.times[seat].append(t)
            self._try_init(seat)
            if self.ready(seat):
                hint = self._observe(seat, t, frame)
                if hint is not None:
                    out.append(hint)

        for seat in OPP_SEATS:
            st = self.state[seat]
            if not st.ready:
                continue
            if st.awaiting_daiminkan:
                if not self._try_rebase(seat, t, frame,
                                        min_drop=st.kan_min_drop,
                                        allow_tail=True,
                                        max_drop=st.kan_max_drop):
                    # 手牌还没有缩短到“少三张”的新基准时继续等；保留期间
                    # 已出现的明杠后弃牌。
                    continue
            if st.rebase_waiting and not st.awaiting_post_call:
                self._try_rebase(seat, t, frame,
                                 min_drop=st.rebase_min_drop,
                                 max_drop=st.rebase_max_drop)
            if st.meld_emitted:
                # 保留等待中的弃牌：对家副露解析和手牌区重设都可能晚于
                # 该家副露后的第一张弃牌，解析成功后还需要补发这些事件。
                continue
            if st.awaiting_post_call:
                continue
            keep: list[tuple[float, int]] = []
            for t_d, fr in st.pending:
                hint = None
                if t >= t_d + self.after_window - 1e-9:
                    hint = self._classify(seat, t_d, fr, t_now=t)
                    if (hint is not None and hint.tsumogiri is None
                            and t < t_d + self.unknown_deadline - 1e-9):
                        # 判定窗口全被遮挡：晚一点再判，留给手牌恢复的帧。
                        hint = None
                else:
                    hint = self._classify_early(seat, t_d, t, fr)
                if hint is not None:
                    if self.infer_opponent_draws and \
                            not st.suppress_next_draw:
                        # 没有副露时，任何一次打牌之前都刚摸过一张牌。这里只
                        # 推断“发生过摸牌”的动作顺序，牌名保持 ?。
                        out.append(OpponentHint(
                            kind="draw", seat=seat, t=t_d - 0.01,
                            conf=0.85, frame=fr,
                            evidence="由该家打牌动作推断的摸牌（牌名未知）"))
                    out.append(hint)
                    st.suppress_next_draw = False
                else:
                    keep.append((t_d, fr))
            st.pending = keep

        # 吃/碰后的第一张弃牌没有摸牌动作，强制手切；随后用短手牌块重设区域。
        for seat in OPP_SEATS:
            st = self.state[seat]
            if not st.awaiting_post_call:
                continue
            # 已确认吃碰，首打必为手切。牌河确认后只给出牌动画留
            # 短窗口，无需等普通摸切判定结束。未稳定的牌列继续等重设。
            post_call_wait = min(self.after_window, max(0.45, self.early_window))
            due = [(td, fr) for td, fr in st.pending
                   if t >= td + post_call_wait - 1e-9]
            if not due:
                continue
            td, fr = due[0]
            out.append(OpponentHint(
                kind="discard", seat=seat, t=td, tsumogiri=False, conf=0.9,
                frame=fr,
                evidence="副露后的下一打（无独立摸牌）→ 强制手切"))
            st.awaiting_post_call = False
            st.pending = [p for p in st.pending if p[0] != td]
            if not st.ready:
                st.meld_emitted = False
                st.init_since = td
                continue
            st.rebase_waiting = True
            self._try_rebase(seat, t, frame,
                             min_drop=st.rebase_min_drop,
                             max_drop=st.rebase_max_drop)
        for hint in out:
            if hint.kind == "discard":
                self.state[hint.seat].last_discard_t = hint.t
        out.sort(key=lambda e: (e.t, 0 if e.kind == "meld" else 1))
        return out
