"""opp_events.py —— 按用户描述的时序判读对手（暗牌）的事件流。

设计（与旧 `opp_motion.events_of` 的区别）
------------------------------------------
1. **余数变化 = 摸牌触发**：中央“余 N”签名每变化一次，就认为有人摸了一张。
   谁摸的，看那一瞬间哪一家手牌区结构变了（摸牌位出现，或连块向摸牌端长了一格）。
2. **牌河 +1 = 打牌触发**：用牌河识别出的张数（river_n）逐帧比较，哪家多了
   一张就是哪家打牌。
3. **摸切 / 手切**：打牌的动画过程中，看这家手牌的**远端（远离摸牌端）**有没有
   缩掉一格：
       · 远端缩了一格 / 独立摸牌还在而手牌少了 → 打的是手里的牌 → 手切
       · 远端没动，只是摸牌位（或摸牌并块后多出来的那一格）消失 → 摸切
   这是对用户判据“摸到的那张是否消失”的时序实现：只看动画窗口内手牌区的
   结构变化，不用“摸牌→打牌过了多少秒”这种时间阈值。
4. **手牌区只缩小、不放大**：初始手牌区由“连续橙色牌背 + 摸牌端预留 1.7 个牌位”
   确定（四边形由 layout.py 的 QuadRow 校正到标准 u 轴）。之后每当稳定观测到
   手牌连块的摸牌端边界向内（朝远端锚点）移动，就把手牌区的这个边界也往里挪；
   反向（摸牌时连块暂时变长）永远不扩大手牌区。
5. **副露**：稳定观测到手牌连块的摸牌端边界一次性向里移动 ≥1.4 个牌位（正常
   打牌只缩 1 格；摸牌只会变长），且并非打牌后复原，就记一次副露。按第一次
   收缩量粗略区分：
       · 2 格左右（实际是 2 张手牌进入副露，随后再打 1 张）→ 吃/碰（+3 张）
       · 4 格左右（暗杠拿走 4 张）→ 杠
   吃/碰后**下一次**打牌强制判手切；杠不强制，等余数变化触发的岭上摸牌走正常判据。

数据来源是 probe_opp.py 的 zones_*.npz：
    wall          中央余数二值签名（每帧）
    prof_<seat> / pext_<seat>   标准横排的一维/跨度曲线（每帧）
    river_n_<seat> / river_<seat>  牌河张数 / 米白像素数（每帧）
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import opp_motion as OM

SEATS = ("top", "left", "right")

#: 摸牌端预留多少个牌位（用于摆独立摸牌 / 并块后的那一格）。
DRAW_RESERVE = 1.7

#: 初始手牌区：取前多少帧内的稳定连续牌背确定。
INIT_FRAMES = 90

#: 稳定平台最短时长（秒）。动画中间态一般不短于这个值。
STABLE_MIN_SEC = 0.25

#: 手牌区收缩/副露要用更长的“实平台”：动画里“手牌只剩 1~2 张”的碎片
#: 可以稳 0.5 秒左右（实测 0.51s），必须和真正落定的手牌区分开。
SOLID_MIN_SEC = 0.65

#: 如果收缩后 1.2 秒内手牌又比这个平台更长（摸牌端向左回退），那次收缩
#: 是动画碎片，不是真的副露/手牌区变化。
REGROW_WINDOW = 1.2

#: 吃/碰后的强制手切不设时间上限：他吃/碰后一定要打一张，那一张就是手切。
#: 思考时间久（>4s）也照样是“下一次打牌”，由 next_discard 消费这个标记。

#: 手牌区收缩确认：稳定平台上的摸牌端边界必须比当前手牌区多向内这么多。
SHRINK_MIN_PX_TILES = 0.25

#: 摸牌判定：摸牌端向左（连块变长）多少格才算出现了一张摸牌。
DRAW_MIN_TILES = 0.50

#: 打牌分类：远端缩了这么多格才算“手牌被抽走一张”。
FAR_RETREAT_TILES = 0.45

#: 副露判定：第一次边界内移至少这么多格才不是“打牌后复原”。
MELD_MIN_TILES = 1.40

#: 吃/碰 vs 杠的分界（第一次收缩量，单位：牌位）。实测吃碰约 1.8~3.0，
#: 暗杠约 3.6~4.0；侧家局部透视会让牌距略偏，所以分界放在 3.3。
KAN_MIN_TILES = 3.55

#: 纯像素候选与别家的 river 序列步骤相距这么近时，视为同一张牌扫过两个
#: 牌河 ROI 产生的重复候选。真实出牌之后下一次出牌不可能在 0.3s 内发生。
CROSS_SEAT_PIXEL_DUP_SEC = 0.30

#: 打牌候选前窗里，只有贴近候选的非 base-like 手牌才可能是这次动作。
#: 更早的残留（上一张牌的收尾）如果和候选之间隔着稳定平台，必须忽略。
PRE_ACTIVE_WINDOW_SEC = 0.55


@dataclass
class HandObs:
    t: float = 0.0
    i: int = -1
    ok: bool = False
    lo: int = 0
    hi: int = 0
    tail: bool = False
    tail_lo: int = -1
    tail_hi: int = -1
    tail_gap: float = 0.0
    width: float = 0.0
    tiles: float = 0.0


@dataclass
class Run:
    i0: int
    i1: int
    t0: float
    t1: float
    lo: float
    hi: float
    tail: bool
    width: float
    frames: int = 0


@dataclass
class TableEvent:
    kind: str                  # draw / discard / meld
    t: float
    seat: str
    tsumogiri: bool | None = None
    delta: int | None = None   # meld: 3=吃碰, 4=杠
    conf: float = 1.0
    evidence: str = ""
    frame: int = -1

    def __str__(self) -> str:
        if self.kind == "discard":
            what = "摸切" if self.tsumogiri else ("手切" if self.tsumogiri is False else "未知")
            return f"t={self.t:7.2f}s  {self.seat:5s} {what}  [{self.evidence}]"
        if self.kind == "meld":
            what = "吃/碰" if self.delta == 3 else ("杠" if self.delta == 4 else "副露")
            return f"t={self.t:7.2f}s  {self.seat:5s} {what}  [{self.evidence}]"
        return f"t={self.t:7.2f}s  {self.seat:5s} 摸牌  [{self.evidence}]"


# --------------------------------------------------------------------------- #
# 读数据
# --------------------------------------------------------------------------- #
def _load_2d(d: Path, key: str) -> np.ndarray | None:
    """把一个 probe 目录里所有 chunk 的 key 拼成 (N, W)。"""
    parts = []
    width = None
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        if key not in z:
            return None
        a = np.asarray(z[key])
        if a.ndim == 1:
            a = a[None, :]
        parts.append(a)
        width = max(width or 0, a.shape[-1])
    if not parts:
        return None
    if width is not None and any(p.shape[-1] < width for p in parts):
        parts = [np.pad(p, ((0, 0), (0, width - p.shape[-1]))) for p in parts]
    return np.concatenate(parts).astype(np.float32)


def load_curves(d: Path, seat: str) -> np.ndarray:
    """优先用 pext（每列 v 跨度，比像素计数更接近牌的高度），没有就用 prof。"""
    for key in (f"pext_{seat}", f"prof_{seat}", f"hand_{seat}"):
        a = _load_2d(d, key)
        if a is not None:
            return a
    raise KeyError(f"{seat}: zones_*.npz 里没有手牌曲线")


def load_mask_curves(d: Path, seat: str) -> np.ndarray | None:
    """从存下来的 2D 手牌掩码（0.5 倍）重算一维曲线。

    关键区别：不是 pext(每列 v 的跨度，会把上下两张不连续的牌连成一块)，
    而是**每列最长连续竖段**。侧家斜排时，飞行牌/手部可能落在同一个 u
    的另一条 v 带里；pext 会把空格填满，最长连续竖段不会。
    0.5 倍掩码：竖段长度 ×2、横向每列重复两次，映射回全分辨率 u 轴。
    """
    curves = []
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        key = f"mask_{seat}"
        if key not in z:
            return None
        arr = np.asarray(z[key])
        if arr.ndim == 2:
            arr = arr[None]
        for m in arr:
            mb = m > 0
            h, w = mb.shape
            best = np.zeros(w, np.int32)
            cur = np.zeros(w, np.int32)
            for row in mb:
                cur = np.where(row, cur + 1, 0)
                np.maximum(best, cur, out=best)
            curves.append(np.repeat(best.astype(np.float32) * 2.0, 2))
    return np.stack(curves) if curves else None


def load_times(d: Path) -> np.ndarray:
    ts = []
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        ts.extend(float(x) for x in z["t"])
    return np.asarray(ts, dtype=np.float64)


def load_series(d: Path, key: str) -> np.ndarray | None:
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        if key not in z:
            return None
    vals = []
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        vals.extend(int(x) for x in z[key])
    return np.asarray(vals, dtype=np.int64)


def load_wall(d: Path) -> np.ndarray | None:
    return _load_2d(d, "wall")


# --------------------------------------------------------------------------- #
# 一维曲线 → 手牌状态
# --------------------------------------------------------------------------- #
def _groups(p: np.ndarray, pitch: float):
    p = np.asarray(p, dtype=np.float32)
    if p.size == 0 or float(p.max()) <= 0:
        return []
    th = OM.thickness(p)
    if th <= 0:
        return []
    gs = OM.groups_of(p, th, max(2.0, 0.22 * th))
    # 把缝隙噪点/抗锯齿碎片滤掉，只留至少 0.30 个牌宽的段。
    return [(int(a), int(b)) for a, b in gs if (b - a) >= 0.30 * pitch]


def _observe_curve(p: np.ndarray, pitch: float, region_lo: float, region_hi: float,
                   t: float = 0.0, i: int = -1) -> HandObs:
    gs = _groups(p, pitch)
    if not gs:
        return HandObs(t=t, i=i)
    # 只在当前手牌区内找（手牌区只会缩小，所以区外的东西不参与）。
    # 判据用“整段起点/终点”，不是中心点：副露的牌背段可能从区外伸进来，
    # 中心落进区里，整段却比真正的手牌还宽（实测会把 4 张手牌读成 5 张）。
    cand = [g for g in gs
            if (g[0] >= region_lo - 0.15 * pitch
                and g[1] <= region_hi + 0.60 * pitch)]
    if not cand:
        return HandObs(t=t, i=i)
    # 手牌连块：区内最宽的那一段（摸牌位/飞出去的牌都是 1 格，手牌主体更宽）
    hand = max(cand, key=lambda g: g[1] - g[0])
    w = float(hand[1] - hand[0])
    if w < 0.45 * pitch or w > 15.5 * pitch:
        return HandObs(t=t, i=i)

    # 独立摸牌：手牌连块左侧、缝 0.2~1.35 格、宽度像一张（或立直侧放）的段
    tail = None
    for g in cand:
        if g[1] > hand[0]:
            continue
        gap = float(hand[0] - g[1])
        tw = float(g[1] - g[0]) / pitch
        if 0.20 * pitch <= gap <= 1.35 * pitch and (
                0.50 <= tw <= 1.90 or 2.00 <= tw <= 4.80):
            if tail is None or gap < tail[3]:
                tail = (g[0], g[1], gap, gap, tw)
    if tail is not None:
        tl, th_, tgap = tail[0], tail[1], tail[2]
    else:
        tl = th_ = -1
        tgap = 0.0

    return HandObs(t=t, i=i, ok=True, lo=hand[0], hi=hand[1],
                   tail=tail is not None, tail_lo=tl, tail_hi=th_, tail_gap=tgap,
                   width=w, tiles=w / pitch)


def _initial_region(curves: np.ndarray, pitch: float, from_mask: bool = False):
    """从录像开头的稳定帧确定“初始手牌区”（只此一次，之后只缩小）。

    返回 (block_lo, block_hi, region_lo, region_hi)。
    初始四边形由 layout.py 的四角 + QuadRow 校正提供，这里只沿牌行轴
    找到连续牌背，两端留出摸牌位需要的 1.7 格。
    """
    n = min(len(curves), INIT_FRAMES)
    pairs: list[tuple[float, float]] = []
    for i in range(n):
        gs = _groups(curves[i], pitch)
        if not gs:
            continue
        # 最右（u 最大，远离摸牌端）的连续段是手牌主体
        a, b = max(gs, key=lambda g: g[1])
        if not (1.5 * pitch <= b - a <= 15.0 * pitch):
            continue
        pairs.append((float(a), float(b)))
    if not pairs:
        # 录像开头正好在动画里：往后找第一段可用帧
        for i in range(n, len(curves)):
            gs = _groups(curves[i], pitch)
            if not gs:
                continue
            a, b = max(gs, key=lambda g: g[1])
            if 1.5 * pitch <= b - a <= 15.0 * pitch:
                pairs.append((float(a), float(b)))
                break
    if not pairs:
        raise ValueError("找不到初始手牌连块")
    # 取开头最前面几个有效手牌连块：这才是“初始手牌区”。
    # 摸牌并块时长长一格，不能拿最小值把摸牌位算进初始手牌。
    first = pairs[:8]
    block_lo = float(np.median([a for a, _ in first]))
    block_hi = float(np.median([b for _, b in first]))
    reserve = DRAW_RESERVE * pitch
    return block_lo, block_hi, max(0.0, block_lo - reserve), block_hi


def _hand_union(m: "SeatModel", i: int):
    """一帧手牌区的“完整几何”：手牌组并集 + 内部洞 + 独立摸牌。

    打牌的手会挡住几帧手牌；等它迅速收回后，手牌区会有几帧**还没复原**
    的干净画面（有洞/少一格）。所以打牌判定不能只看最大的一段连续牌背，
    而要把手牌区里所有完整高度的牌组取并集：
      · 手牌组并集的外沿 span
      · 相邻组之间的洞（一张牌宽 ≈ 1 个牌位）
      · 独立摸牌是否在
    还要排除掉“被手挡住”的帧：这类帧宽度/高度会被切得乱七八糟，
    组的中位高度明显低于正常牌厚或出现非整格的碎片。
    """
    p = m.curves[i]
    reg = float(m.regions[i]) if i < len(m.regions) else m.region_lo
    hi_lim = m.region_hi
    pch = m.pitch
    base = reg + m.reserve           # 正常手牌靠摸牌端的理论左边界
    th = OM.thickness(p)
    if th <= 0:
        return None
    # 手牌的外沿/摸牌位用 0.4×th 的常规分组（和区域初始化保持一致）。
    gs = OM.groups_of(p, th, max(2.0, 0.22 * th))
    cand = [(int(a), int(b)) for a, b in gs
            if a >= reg - 0.15 * pch and b <= hi_lim + 0.60 * pch
            and (b - a) >= 0.35 * pch]
    if not cand:
        return None
    hand = []
    other = []
    for a, b in cand:
        seg = p[a:b]
        seg = seg[seg > 0]
        med = float(np.median(seg)) if seg.size else 0.0
        # 摸牌端独立的那一张（tail）可能因为 mask 边缘向 base 里伸一点；
        # 只有跨过 base 至少 0.6 格的组才算手牌主体，否则会把它算进手牌
        # 并让“近端缩一格”的手切被误当遮挡（右侧 19.19s 实测）。
        if b > base + 0.60 * pch:
            hand.append((a, b, med))
        else:
            other.append((a, b, med))
    if not hand:
        return None
    hand.sort()
    lo = hand[0][0]
    hi = max(b for _a, b, _m in hand)
    holes = []
    for (a1, b1, _m1), (a2, b2, _m2) in zip(hand, hand[1:]):
        if a2 > b1:
            holes.append(float(a2 - b1))
    max_hole = max(holes) if holes else 0.0
    if m.from_mask:
        # 侧家 2D 掩码的“最长竖段”在空格处会从 ~34 掉到 ~19（不是 0），
        # 0.4×th 的分组会把空格并回连续块。这里额外在牌块内部用 0.72×th
        # 找低厚度缝：宽度 ≥0.55 牌的才是缺一张，1~2px 的只是牌缝。
        on_hi = p > max(2.0, 0.72 * th)
        ongs = [(max(float(a), float(lo)), min(float(b), float(hi)))
                for a, b in OM._runs(on_hi, 2) if b > lo and a < hi]
        if len(ongs) >= 2:
            dips = [ongs[k + 1][0] - ongs[k][1]
                    for k in range(len(ongs) - 1)]
            max_hole = max(max_hole, max(dips) if dips else 0.0)
    full = all(md >= 0.78 * th for _a, _b, md in hand)
    tail = any(0.50 <= (b - a) / pch <= 1.90
               and 0.20 * pch <= lo - b <= 1.35 * pch
               for a, b, _m in other)
    return {"lo": float(lo), "hi": float(hi), "hole": max_hole,
            "full": bool(full), "tail": bool(tail),
            "base": float(base), "span": float(hi - lo)}


def _meld_settle_time(m: "SeatModel", t_meld: float, horizon: float = 2.5) -> float:
    """副露动画结束、手牌区稳定为新形状的时刻。

    副露/杠的瞬间会带动牌河动画，牌河识别可能在这一小段里误报“多了一张”。
    此时该家还处于副露动画中，不可能打牌。等手牌区连续两帧回到 base-like
    状态，才认为副露动画结束，之后牌河的 +1 才是真正的打牌。
    """
    pch = m.pitch
    i0 = max(0, int(np.searchsorted(m.times, t_meld - 0.05)))
    i1 = min(len(m.times) - 1, int(np.searchsorted(m.times, t_meld + horizon)))
    streak = 0
    last_good = t_meld
    for i in range(i0, i1 + 1):
        u = _hand_union(m, i)
        good = False
        if u is not None and u["full"] and not u["tail"]:
            expected = m.region_hi - u["base"]
            good = (u["hole"] < 0.45 * pch
                    and abs(u["span"] - expected) <= 0.9 * pch
                    and abs(u["lo"] - u["base"]) <= 0.45 * pch
                    and abs(u["hi"] - m.region_hi) <= 0.5 * pch)
        if good:
            streak += 1
            last_good = float(m.times[i])
            if streak >= 2:
                return max(t_meld, last_good - 0.2)
        else:
            streak = 0
    return t_meld + horizon


def _discard_hand_active(m: "SeatModel", td: float,
                         floor: float | None = None) -> bool:
    """河牌计数候选是否伴随真实的手牌动作。

    牌河识别在鸣牌后会出现“计数掉到很低 → 又回升 1 张”的恢复型跳变
    （left 39.72：5→1 后 1→2），此时该家手牌区完全静止，不是打牌。
    真实打牌在 td 前后会看到：摸牌/多出一格（pre_extra），或者 td 后
    4-6 帧手牌还没复原（空洞/近端或远端缩了/独立摸牌还在）。

    不能把前窗里任意非 base-like 帧都当证据：上一张打牌的收尾可能刚好
    落进 0.9s 前窗（例如 top 4.60 出牌、5.607 才复原，6.35 的假候选会
    看到 5.536/5.572 的残留空洞）。如果残留和候选之间已经隔了一段稳定
    的 base-like 手牌，它就不是本次动作。因此 pre_nonbase 只统计贴近
    候选的最后 0.55s；真正持续到候选前的手牌/鸣牌/摸牌动作仍会保留。
    """
    pch = m.pitch
    i0 = max(0, int(np.searchsorted(m.times, td - 0.90)))
    i1 = min(len(m.times) - 1, int(np.searchsorted(m.times, td + 0.45)))
    pre, pre_recent, post = [], [], []
    for i in range(i0, i1 + 1):
        u = _hand_union(m, i)
        if u is None:
            continue
        t = float(m.times[i])
        # 上一次打牌的收尾/鸣牌动画会残留“多一格”；floor 是上一张真实
        # 打牌后 0.9s，前窗不早于它，避免把残留当成这次动作。
        if floor is not None and t < floor:
            continue
        if td - 0.90 <= t < td - 0.12:
            pre.append(u)
            if t >= td - PRE_ACTIVE_WINDOW_SEC:
                pre_recent.append(u)
        elif td - 0.02 <= t <= td + 0.45:
            post.append(u)

    def base_like(u):
        if not u["full"]:
            return False
        expected = m.region_hi - u["base"]
        return (not u["tail"] and u["hole"] < 0.45 * pch
                and abs(u["span"] - expected) <= 0.9 * pch
                and abs(u["lo"] - u["base"]) <= 0.45 * pch
                and abs(u["hi"] - m.region_hi) <= 0.5 * pch)

    # 手牌完全看不到（牌局末段明牌展示、暖色掩码为空）时，不能用手牌
    # 静止来否定牌河：打牌的唯一标准是牌河变化，直接接受。
    if not pre and not post:
        return True
    pre_extra = any((u["tail"] or u["span"] > (m.region_hi - u["base"]) + 0.5 * pch)
                    for u in pre)
    pre_nonbase = any(not base_like(u) for u in pre_recent)
    post_nonbase = any(not base_like(u) for u in post)
    return pre_extra or pre_nonbase or post_nonbase


def _stable_runs(obs: list[HandObs], pitch: float,
                 min_sec: float = STABLE_MIN_SEC) -> list[Run]:
    runs: list[Run] = []
    cur: list[HandObs] = []

    def close():
        if not cur:
            return
        dur = cur[-1].t - cur[0].t
        if dur >= min_sec:
            los = [o.lo for o in cur]
            his = [o.hi for o in cur]
            runs.append(Run(i0=cur[0].i, i1=cur[-1].i, t0=cur[0].t, t1=cur[-1].t,
                            lo=float(np.median(los)), hi=float(np.median(his)),
                            tail=cur[len(cur) // 2].tail,
                            width=float(np.median([o.width for o in cur])),
                            frames=len(cur)))

    for o in obs:
        if not o.ok:
            close()
            cur = []
            continue
        if cur and o.tail == cur[-1].tail and \
                abs(o.lo - np.median([c.lo for c in cur])) <= 0.35 * pitch and \
                abs(o.hi - np.median([c.hi for c in cur])) <= 0.35 * pitch:
            cur.append(o)
        else:
            close()
            cur = [o]
    close()
    return runs


def _solid(runs: list[Run], idx: int, pitch: float) -> bool:
    """平台够长（动画碎片可以稳 0.5s，真正的落定至少 0.65s）。"""
    r = runs[idx]
    return (r.t1 - r.t0) >= SOLID_MIN_SEC


def _returns_to_base(runs: list[Run], idx: int, base_lo: float,
                     pitch: float, anchor: float,
                     window: float = 3.5) -> bool:
    """收缩之后是否在几秒内又回到收缩前的“正常手牌”大小。

    打牌动画会把摸牌端临时收进去 2~3 格，然后再弹回来（回到 base_lo）。
    真正的副露/手牌区收缩不会回到原大小（摸牌只是向摸牌端多伸出约 1 格，
    远没有回到 base_lo）。所以用“是否回到旧边界”来过滤打牌动画，
    比单纯看平台时长可靠。
    """
    r = runs[idx]
    for r2 in runs[idx + 1:]:
        if r2.t0 - r.t0 > window:
            break
        if r2.hi >= anchor - 0.55 * pitch and r2.lo <= base_lo + 0.60 * pitch:
            return True
    return False


class SeatModel:
    def __init__(self, seat: str, curves: np.ndarray, times: np.ndarray, pitch: float,
                 from_mask: bool = False):
        self.seat = seat
        self.from_mask = bool(from_mask)
        self.curves = curves
        self.times = times
        self.pitch = float(pitch)
        self.block_lo, self.block_hi, self.init_lo, self.init_hi = _initial_region(
            curves, self.pitch, from_mask=self.from_mask)
        self.region_lo = self.init_lo
        self.region_hi = self.init_hi
        self.reserve = DRAW_RESERVE * self.pitch
        self.obs: list[HandObs] = []
        self.runs: list[Run] = []
        self.regions: np.ndarray = np.full(len(curves), self.init_lo, dtype=np.float32)

    def build(self, rounds: int = 3):
        """迭代几轮：用当前手牌区观察 → 找稳定收缩 → 更新手牌区并重算。

        手牌区边界只可能增大（向内收缩），任何“摸牌时长长一格”的帧都不会
        反过来把 region_lo 减小。
        """
        regions = np.full(len(self.curves), self.init_lo, dtype=np.float32)
        obs: list[HandObs] = []
        runs: list[Run] = []
        for _ in range(rounds):
            obs = [_observe_curve(self.curves[i], self.pitch, float(regions[i]),
                                  self.region_hi, t=float(self.times[i]), i=i)
                   for i in range(len(self.curves))]
            runs = _stable_runs(obs, self.pitch)
            new_regions = regions.copy()
            changed = False
            base_lo = None
            for k, r in enumerate(runs):
                # 只看“远端锚点没动”（手牌仍贴着远端）的实平台；
                # 打牌时手牌裂开、远端缩一格的那种平台不算手牌区变化。
                if r.hi < self.region_hi - 0.55 * self.pitch:
                    continue
                if not _solid(runs, k, self.pitch):
                    continue
                if base_lo is None:
                    if not r.tail:
                        base_lo = r.lo
                    continue
                if r.lo <= base_lo + 0.35 * self.pitch:
                    continue
                if _returns_to_base(runs, k, base_lo, self.pitch, self.region_hi):
                    continue          # 打牌动画临时缩进去又弹回来
                cand = min(r.lo - self.reserve, self.region_hi - 1.5 * self.pitch)
                # 只允许新边界比该帧当前边界更大（向内收缩），绝不放大。
                if cand > new_regions[r.i0] + SHRINK_MIN_PX_TILES * self.pitch:
                    new_regions[r.i0:] = np.maximum(new_regions[r.i0:], cand)
                    changed = True
                base_lo = r.lo
            regions = new_regions
            if not changed:
                break
        self.regions = regions
        # 最后一遍用收敛后的逐帧手牌区重算，保证 obs 与边界一致
        self.obs = [_observe_curve(self.curves[i], self.pitch, float(self.regions[i]),
                                   self.region_hi, t=float(self.times[i]), i=i)
                    for i in range(len(self.curves))]
        self.runs = _stable_runs(self.obs, self.pitch)
        self.region_lo = float(self.regions[-1]) if len(self.regions) else self.init_lo


# --------------------------------------------------------------------------- #
# 触发信号
# --------------------------------------------------------------------------- #
def wall_changes(sig: np.ndarray, times: np.ndarray, *, thr: int = 8,
                 min_gap: float = 0.35) -> list[tuple[int, float]]:
    if sig is None or len(sig) < 2:
        return []
    nb = min(int(s.shape[-1]) for s in sig) * 8
    B = np.stack([np.unpackbits(np.asarray(s, dtype=np.uint8))[:nb] for s in sig])
    d1 = np.abs(np.diff(B.astype(np.int16), axis=0)).sum(axis=1)
    out: list[tuple[int, float]] = []
    for i in np.flatnonzero(d1 > thr):
        t = float(times[i + 1])
        if out and t - out[-1][1] < min_gap:
            continue
        out.append((int(i + 1), t))
    return out


def river_steps(d: Path, seat: str, times: np.ndarray) -> list[tuple[int, float, bool]]:
    """某家牌河“多了一张”的时刻候选。

    返回 (frame, time, need_hand_check)。优先用 river_n（extract_river 数出的张数）。
    river_n 有三种典型问题：
      · 牌被鸣走后计数下降，之后自家打牌回升——回升可能只回到旧最高值；
      · 识别掉帧后计数大幅下降，再分步回升；
      · 鸣牌瞬间计数掉到很低，再回到旧水平（不是打牌）。
    规则：超过历史最高值 → 一定是新打牌；掉过之后刚好回到旧最高值 →
    有可能是被鸣走后的新打牌，也可能是恢复，交给手牌动作验证（need=True）；
    低于旧最高值的回升一律当恢复丢掉。
    """
    rn = load_series(d, f"river_n_{seat}")
    if rn is not None and len(rn) == len(times):
        out: list[tuple[int, float, bool]] = []
        prev = int(rn[0]) if len(rn) else 0
        high = prev
        after_drop = False
        for i in range(1, len(rn)):
            v = int(rn[i])
            if v > prev:
                if v > high:
                    if not out or times[i] - out[-1][1] > 0.10:
                        out.append((i, float(times[i]), False))
                    high = v
                    after_drop = False
                elif v == high and after_drop:
                    if not out or times[i] - out[-1][1] > 0.10:
                        out.append((i, float(times[i]), True))
                    after_drop = False
                # v < high 或没有掉过就回到 high：恢复噪声，丢掉
            elif v < prev:
                after_drop = True
            prev = v
        if out:
            return out
    # 退回米白像素跳变（旧数据没有 river_n）
    rc = load_series(d, f"river_{seat}")
    if rc is None or len(rc) < 3:
        return []
    c = np.asarray(rc, dtype=np.float64)
    dif = np.diff(c)
    pos = dif[dif > 0]
    if pos.size == 0:
        return []
    unit = float(np.median(pos))
    if unit <= 1:
        return []
    out = []
    for i, v in enumerate(dif):
        if v >= 0.55 * unit:
            t = float(times[i + 1])
            if out and t - out[-1][1] < 0.10:
                continue
            out.append((int(i + 1), t, False))
    return out


def river_pixel_candidates(d: Path, seat: str,
                           times: np.ndarray) -> list[tuple[int, float, bool]]:
    """牌河像素数的显著变化 → 打牌候选（弥补 extract_river 数牌漏检）。

    river_n 在 extract_river 漏识别时完全不变，但牌河图像里落地一张牌会
    出现很大的米白像素波动。这里把一次波动按 0.30s 内合并，只保留“波动
    结束后基线比之前高”的（加牌）；牌被鸣走的下降不生成候选。
    候选时间取波动结束后 0.10s（落牌/手牌动画已稳定），仍要经过后面的
    副露动画保护窗口。
    """
    rc = load_series(d, f"river_{seat}")
    if rc is None or len(rc) != len(times) or len(rc) < 5:
        return []
    c = rc.astype(np.float64)
    dif = np.diff(c)
    idx = np.flatnonzero(np.abs(dif) > 80.0)
    if idx.size == 0:
        return []
    groups = []
    g0 = g1 = int(idx[0])
    for k in idx[1:]:
        k = int(k)
        if times[k] - times[g1] <= 0.30:
            g1 = k
        else:
            groups.append((g0, g1))
            g0 = g1 = k
    groups.append((g0, g1))
    out = []
    for g0, g1 in groups:
        seg = dif[g0:g1 + 1]
        # 必须有明显的正向峰值（牌面进牌河）；单纯被鸣走的下降不要。
        # 注意不能要求“结束后基线比之前高”：打出的牌可能马上又被鸣走，
        # 基线回到原值（top 79/132 就是 burst 后基线不升）。
        # 只看正向峰值：牌面进入牌河时会有很大的正跳；收尾可能带一个
        # 同样大的负跳（截图里的手/牌飞过 ROI），不能拿负跳来否定。
        if float(seg.max()) < 80.0:
            continue
        t = float(times[g1]) + 0.10
        if t > times[-1]:
            t = float(times[-1])
        i = int(np.searchsorted(times, t))
        i = min(len(times) - 1, i)
        # 像素波动只是候选：必须再由“手牌区有动作 / 该家近期确实摸过牌”
        # 确认，避免别的家手牌动画扫过牌河 ROI 造成假打牌。
        out.append((i, t, True))
    return out


def _pitch_from_curves(curves: np.ndarray, gray_pitch: float | None) -> float:
    """优先用灰度纹理周期；没有就退回“初始连续牌背 / 13”。"""
    if gray_pitch and gray_pitch > 5:
        return float(gray_pitch)
    for i in range(min(len(curves), INIT_FRAMES)):
        gs = _groups(curves[i], 40.0)
        if not gs:
            continue
        a, b = max(gs, key=lambda g: g[1])
        n = 13.0
        p = (b - a) / n
        if 20 <= p <= 80:
            return float(p)
    return 40.0


# --------------------------------------------------------------------------- #
# 状态机
# --------------------------------------------------------------------------- #
def _draw_candidate(pre_runs: list[Run], obs: list[HandObs], tw: float,
                    pitch: float) -> tuple[float, HandObs | None, str]:
    """在 tw 附近找这一家“多出来一张”的证据。返回 (score, obs, 说明)。"""
    # 触发前最近的稳定状态
    pre = None
    # 余数数字的刷新可能比手牌摸牌动画晚几十毫秒（实测 t=3.11 的余数变化，
    # 手牌从 3.04 就已经出现独立摸牌）。所以触发前状态要取“至少在触发前
    # 0.15s 已经建立的平台”，不能把刚开始的摸牌平台当成 pre。
    for r in pre_runs:
        if r.t0 <= tw - 0.15:
            pre = r
        else:
            break
    if pre is None:
        for r in pre_runs:
            if r.t0 <= tw:
                pre = r
            else:
                break
    if pre is None:
        return 0.0, None, ""
    best = (0.0, None, "")
    for o in obs:
        if not o.ok or o.t < tw - 0.05 or o.t > tw + 0.65:
            continue
        if not pre.tail and o.tail and abs(o.lo - pre.lo) <= 0.55 * pitch:
            sc = 1.0
            ev = "摸牌位出现"
        else:
            near = (pre.lo - o.lo) / pitch       # 摸牌端向左长出一格 = 正
            far = abs(o.hi - pre.hi) / pitch
            if 0.45 <= near <= 2.1 and far <= 0.55:
                sc = near
                ev = f"连块向摸牌端长 {near:.2f} 格"
            else:
                continue
        if sc > best[0]:
            best = (sc, o, ev)
    return best


def _meld_area_delta(vals: np.ndarray | None, times: np.ndarray, t: float) -> int | None:
    """读副露区牌数在 t 附近的一次增量：3=吃碰，4=杠；1=加杠。

    probe 的 meld_<seat> 是 extract_melds 数出的当前副露总牌数（1Hz 采样），
    吃/碰 +3、明杠/暗杠 +4、加杠 +1。没有这个序列（旧录像或全 0）时返回
    None，调用方退回按手牌结构推断。
    """
    if vals is None or len(vals) != len(times):
        return None
    i0 = int(np.searchsorted(times, t - 0.05))
    # 副露区采样 0.5Hz，识别有时还会把一次 +3 拆成 +2、+1 两次报
    # （实测 right 74.56 的吃碰：3→5→6，跨了 4.5 秒）。窗口给到 6 秒；
    # 前窗只取 2.5 秒，避免把上一次副露的计数算进来。
    i1 = int(np.searchsorted(times, t + 6.0))
    lo = max(0, int(np.searchsorted(times, t - 2.5)))
    if i0 <= lo or i1 <= i0:
        return None
    # extract_melds 偶尔会把普通手牌/边框也数进来，出现 4→7→4 这类
    # 只持续一两秒的毛刺；取“窗口内出现次数最多的稳定值”，不要取 max
    # （取 max 会把 7 当成这次副露后的总数，使 +4 被算成 +7 而丢掉）。
    def mode_of(a: np.ndarray) -> int:
        u, c = np.unique(a.astype(np.int64), return_counts=True)
        return int(u[int(np.argmax(c))])
    before = mode_of(vals[lo:i0])
    after = mode_of(vals[i0:i1])
    d = after - before
    if d <= 0 or d > 4:
        return None
    return d


def _transition_start(m: SeatModel, r: Run, base_lo: float) -> int:
    """手牌连块从上一状态开始变化的第一帧（不是“新稳定平台”开始的那帧）。"""
    i = r.i0
    p = m.pitch
    while i > 0:
        o = m.obs[i - 1]
        if (o.ok and abs(o.lo - base_lo) <= 0.45 * p
                and o.hi >= m.region_hi - 0.60 * p):
            break
        i -= 1
    return i


def run_events(d: Path) -> tuple[list[TableEvent], dict]:
    """读一个 probe 目录，返回 (全局事件流, 诊断信息)。"""
    d = Path(d)
    times = load_times(d)
    if len(times) == 0:
        return [], {}
    wall_sig = load_wall(d)
    wall = wall_changes(wall_sig, times)

    # ---- 三个座位的手牌模型 ----
    models: dict[str, SeatModel] = {}
    for seat in SEATS:
        curves = None
        from_mask = False
        if seat in ("left", "right"):
            mc = load_mask_curves(d, seat)
            if mc is not None:
                curves = mc
                from_mask = True
        if curves is None:
            curves = load_curves(d, seat)
        if len(curves) != len(times):
            n = min(len(curves), len(times))
            curves = curves[:n]
        try:
            gp = OM.load_gray_pitch(d, seat)
        except Exception:
            gp = None
        pitch = _pitch_from_curves(curves, gp)
        m = SeatModel(seat, curves, times[:len(curves)], pitch, from_mask=from_mask)
        m.build()
        models[seat] = m

    # ---- 牌河打牌时刻 ----
    river_signal_steps: dict[str, list[tuple[int, float, bool]]] = {}
    pixel_only: dict[str, list[tuple[int, float, bool]]] = {}
    discards: dict[str, list[tuple[int, float, bool]]] = {}
    for s in SEATS:
        cands = list(river_steps(d, s, times))
        river_signal_steps[s] = cands
        pix_only = []
        for c in river_pixel_candidates(d, s, times):
            # 同一个打牌时刻：river_n 候选优先（保留 need_check 标记）；
            # river_n 完全没变（如 top 79/132）时才由像素波动候选补上。
            if any(abs(c[1] - o[1]) <= 0.35 for o in cands):
                continue
            cands.append(c)
            pix_only.append(c)
        cands.sort(key=lambda x: x[1])
        discards[s] = cands
        pixel_only[s] = pix_only

    # 别家出牌时，手和飞行的牌会扫过这一家的牌河 ROI，制造纯像素候选。
    # 同一张牌在别家已经有 river 序列步骤，而本家自己的 river 序列没动，
    # 就丢掉这个跨座位的重复候选（如 vid_1234b 的 top 6.35 / left 6.40）。
    for s in SEATS:
        other_steps = [t for o in SEATS if o != s
                       for _i, t, need_check in river_signal_steps[o]
                       if not need_check]
        if not other_steps:
            continue
        dupes = {c[1] for c in pixel_only[s]
                 if any(abs(c[1] - t) <= CROSS_SEAT_PIXEL_DUP_SEC
                        for t in other_steps)}
        if dupes:
            discards[s] = [c for c in discards[s] if c[1] not in dupes]
            pixel_only[s] = [c for c in pixel_only[s] if c[1] not in dupes]

    # ---- 摸牌归属：余数变化时哪家手牌多了那一张 ----
    draws: list[TableEvent] = []
    unresolved = 0
    for _iw, tw in wall:
        cands = []
        for seat in SEATS:
            m = models[seat]
            sc, o, ev = _draw_candidate(m.runs, m.obs, tw, m.pitch)
            if o is not None:
                cands.append((sc, seat, o, ev))
        cands.sort(key=lambda c: -c[0])
        if cands and cands[0][0] >= DRAW_MIN_TILES:
            sc, seat, o, ev = cands[0]
            draws.append(TableEvent("draw", tw, seat, conf=min(0.99, 0.7 + 0.15 * sc),
                                    evidence=ev, frame=o.i))
        else:
            unresolved += 1
            draws.append(TableEvent("draw", tw, "?", conf=0.2,
                                    evidence="余数变化但三家都未观察到+1张"))

    # 每家自己的摸牌时刻（用于牌河判定/体检）
    draws_by_seat: dict[str, list[TableEvent]] = {s: [] for s in SEATS}
    for e in draws:
        if e.seat in draws_by_seat:
            draws_by_seat[e.seat].append(e)

    # ---- 副露：稳定手牌连块的摸牌端边界向内移动 ----
    meld_vals = {s: load_series(d, f"meld_{s}") for s in SEATS}
    melds: list[TableEvent] = []
    for seat in SEATS:
        m = models[seat]
        # 初始手牌连块左边界（摸牌端）。取第一个“贴着远端、没有独立摸牌”的
        # 稳定平台：它代表正常 13 张（或录像开始时的 13-3k 张）手牌。
        # 初始手牌连块左边界（摸牌端）。用初始手牌区那一次“连续牌背搜索”
        # 的结果，不要拿之后某次摸牌并块后的状态当基线。
        base_lo = m.block_lo
        draw_times = [e.t for e in draws_by_seat[seat]]
        own_discard_times = [td for _i, td, _chk in discards[seat]]
        for k, r in enumerate(m.runs):
            if r.hi < m.region_hi - 0.55 * m.pitch:
                continue          # 手牌正在飞/远端缩了，不是手牌区收缩
            if not _solid(m.runs, k, m.pitch):
                continue          # 动画碎片（0.5s 的“只剩两张”）
            if r.lo <= base_lo + 0.35 * m.pitch:
                continue
            if _returns_to_base(m.runs, k, base_lo, m.pitch, m.region_hi):
                continue          # 打牌动画临时收缩，随后弹回原大小
            adv_t = (r.lo - base_lo) / m.pitch
            t_start = float(m.times[_transition_start(m, r, base_lo)])
            if adv_t >= MELD_MIN_TILES:
                # 优先看副露区实际牌数增量：手牌 concealed 的净收缩量对
                # 吃碰(3)和杠(3，因杠后多摸一张岭上牌)是**一样**的，单靠
                # 手牌缩 3 格分不出来。实测对家连杠 4 次，手牌每次都是
                # 13→10→7→4→1，旧逻辑按 3 格全误判成吃/碰。
                area_d = _meld_area_delta(meld_vals.get(seat), times, t_start)
                if area_d in (3, 4):
                    delta = area_d
                    how = f"副露区 +{area_d} 张"
                else:
                    # 吃碰和杠在“手牌 concealed 净少几张”上都是 3 张
                    # （杠后多摸一张岭上牌刚好抵消），结构上分不出来。
                    # 没有副露区牌数时不猜类型、不强制下一打手切；
                    # 等下一打按手牌区几何正常判摸切/手切。
                    delta = None
                    how = (f"手牌区向内收 {adv_t:.2f} 格；"
                           f"副露区牌数未采到，吃碰/杠未知")
                # 用户条件：没有摸牌事件时的手牌变化才是吃/碰。吃/碰发生在
                # 别家打牌之后，自己刚摸过牌的那一段变化是打牌动画。
                recent_draw = any(t_start - 1.2 <= t <= t_start + 0.3
                                  for t in draw_times)
                # “刚打完牌的手牌复原状态”：自己的打牌后 1 秒内手牌边界
                # 再动，是打牌动画的收尾，不是副露。
                recovering = any(t_start - 1.0 <= td <= t_start
                                 for td in own_discard_times)
                if recovering or (delta == 3 and recent_draw):
                    base_lo = r.lo
                    continue
                melds.append(TableEvent("meld", t_start, seat, delta=delta,
                                        conf=0.95 if area_d in (3, 4) else 0.55,
                                        evidence=(f"{how} → 副露 +{delta} 张"
                                                  if delta is not None else how),
                                        frame=r.i0))
            # 吃碰后的边界继续内收（打牌造成的那 1 格）：更新基线，不另记副露
            base_lo = r.lo

    # ---- 打牌 + 摸切/手切 ----
    # 先按座位把副露/打牌合并成动作序列，保证“吃碰后下一打强制手切”
    events: list[TableEvent] = list(draws)
    disc_events: dict[str, list[TableEvent]] = {s: [] for s in SEATS}
    for seat in SEATS:
        m = models[seat]
        own_discards = discards[seat]
        # 该家所有副露（按时间排序）
        own_melds = sorted([e for e in melds if e.seat == seat], key=lambda e: e.t)
        pending_force = False
        guard_until = -1.0
        last_confirmed_t = -99.0
        mi = 0
        for _i, td, need_check in own_discards:
            while mi < len(own_melds) and own_melds[mi].t <= td + 0.10:
                m_ev = own_melds[mi]
                # 副露/杠瞬间牌河动画会制造假的“+1”，手牌还在副露动画里，
                # 这期间不可能打牌：忽略这段时间的牌河候选，吃过/碰的
                # 强制手切标记也不在这里消费，留给真正打出的下一张。
                # 杠的动画比吃/碰长（还要摸岭上牌）；手牌短暂“看起来复原”
                # 不代表动画结束。加一个最小保护时间，实测 98.74/143.53
                # 都是杠后 0.72~0.75s 的牌河动画误报。
                min_guard = 1.0 if m_ev.delta == 4 else 0.45
                guard_until = max(guard_until,
                                  _meld_settle_time(m, m_ev.t),
                                  m_ev.t + min_guard)
                if m_ev.delta == 3:
                    pending_force = True
                mi += 1
            if td < guard_until - 0.02:
                continue
            if pending_force:
                ev = TableEvent("discard", td, seat, tsumogiri=False, conf=0.95,
                                evidence="吃/碰后的下一次打牌 → 强制手切（不设时间上限）")
                pending_force = False
                disc_events[seat].append(ev)
                last_confirmed_t = td
                continue
            if need_check and not _discard_hand_active(
                    m, td, floor=last_confirmed_t + 0.9):
                # 牌河计数恢复 / 像素波动候选：手牌区前后都是静止的 base-like
                # 状态就丢掉（如 left 39.72 恢复、left 17.21 自家出牌动画）。
                continue

            # 七阶段图：1 未打牌；2-3 手遮住手牌区；4-6 手已收回、
            # 但手牌区还没复原；7 复原。判定只看 **4-6 段**（td..td+0.45s），
            # 不取第 7 张复原画面，也不取 2-3 的手部遮挡帧。
            pch = m.pitch
            i_lo = max(0, int(np.searchsorted(m.times, td - 0.02)))
            i_hi = min(len(m.times) - 1, int(np.searchsorted(m.times, td + 0.45)))
            clean = []
            for i in range(i_lo, i_hi + 1):
                u = _hand_union(m, i)
                if u is None or not u["full"]:
                    continue
                reg_i = float(m.regions[i])
                base_i = reg_i + m.reserve
                expected_span = m.region_hi - base_i
                # 被手遮住/副露动画/杠后手牌区还没换边时，整块宽度会离谱；
                # 只保留宽度仍像“刚打完这一张”的帧。
                if expected_span > 0 and u["span"] >= expected_span - 2.5 * pch \
                        and u["hi"] <= m.region_hi + 0.6 * pch:
                    clean.append((float(m.times[i]), u))
            hole = max((u_i["hole"] for _t, u_i in clean), default=0.0)
            far_drop = max((max(0.0, m.region_hi - u_i["hi"]) / pch
                            for _t, u_i in clean), default=0.0)
            # 还有第三种手切的形状：缺的那张在摸牌端那一侧（hand 组左边界
            # 从 base 向右缩了约 1 格，内部没有洞、远端也没动）。右家
            # 19.19s 就是这种：lo 从 base=120 退到 160（0.9 格）。
            near_cut = max((max(0.0, u_i["lo"] - u_i["base"]) / pch
                            for _t, u_i in clean), default=0.0)
            late = [u_i for t_i, u_i in clean if t_i >= td + 0.15]
            tail_late = any(u_i["tail"] for u_i in late) if late else True
            if clean and (hole >= 0.55 * pch or far_drop >= FAR_RETREAT_TILES
                          or near_cut >= 0.55):
                if hole >= 0.55 * pch:
                    why = f"第4-6帧手牌区出现 {hole / pch:.2f} 格空洞"
                elif near_cut >= 0.55:
                    why = f"第4-6帧手牌近端缩 {near_cut:.2f} 格、内部无空洞"
                else:
                    why = f"第4-6帧手牌远端缩 {far_drop:.2f} 格"
                e = TableEvent("discard", td, seat, tsumogiri=False,
                               conf=min(0.98, 0.84 + 0.05 * min(hole / pch + far_drop + near_cut, 2.5)),
                               evidence=why + "（手已收回）→ 打的是手里的牌 → 手切")
            elif clean and not tail_late:
                e = TableEvent("discard", td, seat, tsumogiri=True, conf=0.88,
                               evidence="第4-6帧手已收回、手牌无空洞、摸牌位消失 → 摸切")
            else:
                e = TableEvent("discard", td, seat, tsumogiri=None, conf=0.35,
                               evidence="第4-6帧没有干净的手牌观测（遮挡/动画覆盖）→ 未知")
            disc_events[seat].append(e)
            last_confirmed_t = td

    events.extend(melds)
    for seat in SEATS:
        events.extend(disc_events[seat])
    events.sort(key=lambda e: (e.t, 0 if e.kind == "meld" else 1))

    diag = {
        "times": times,
        "wall_changes": wall,
        "models": models,
        "draws": draws,
        "melds": melds,
        "discards": disc_events,
        "unresolved_draws": unresolved,
    }
    return events, diag
