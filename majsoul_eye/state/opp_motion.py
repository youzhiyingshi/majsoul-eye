"""opp_motion.py —— 别家（暗牌）的摸切 / 手切判定

为什么单开一层
--------------
自家的手牌是**明牌**：13 个槽位逐格比牌面内容就能判死（见 `hand_geom.py`）。
别家是**牌背**，13 张长得一模一样，内容比对没有信息量——唯一的信号是**结构**：

    手牌行 = 一串紧挨着的暗牌 ＋ 一张单独摆着的暗牌（刚摸的那张，隔着一条缝）

用户给的判据（已被实测证实，见 docs/archive/OPP_HANDOFF.md）：

    他打出的牌是那张单独的吗？
      是 → 那张立刻飞进牌河，连块长度**从来没变**       → 摸切
      不是 → 单独那张先**并进**连块（连块涨一格），再从中抽走一张 → 手切

所以这一层只回答四件事：

    1. 这一帧：连块（紧挨着那串）有多长、摸牌在不在、缝有多宽
    2. 摸牌什么时候并进连块（= 手切的物证）
    3. 什么时候少了一张（= 打牌）
    4. 于是这一手是摸切还是手切

五条设计要点（每条都是踩过的坑）
--------------------------------
1. **不数连通域**。牌缝只有 1~2px，半分辨率下整排粘成一条，连通域数出来是 1 块。
   必须沿牌行方向投影成一维占用曲线，牌缝在曲线上是一个"坑"。
2. **阈值不能用最大值**。画面里常有一两条 UI 白线（实测下家某帧有一行 63，
   而牌厚只有 20），按 max 取基准会让整排牌判成空。用**非零中位数**。
3. **牌距不能用绝对档位 round(extent/pitch)**。pitch 只要偏 2%，13 张就会算成
   13.5 张、round 成 14，整条状态机立刻崩（上一版 120 秒只吐出 4 个事件，就是这原因）。
   这里改成**锚定量化**：锚点（长度, 张数）只在稳定 ≥3 帧时才更新，
   每帧只算 ±k，pitch 误差不累积，也不会跨整数时抖。
4. **摸切/手切的判据是"缝有没有闭合 + 连块有没有先涨一格"**，是相对量，
   不依赖 pitch 的绝对值，因此对透视、窗口尺寸、皮肤都不敏感。
5. **别家的手牌行不是左锚定**。自家左端固定（13 张 243..1440）；
   别家是**远离摸牌那头锚定**：对家 13 张 736..1330，摸牌出现在 672..714（左侧）。
   所以"摸牌在哪一头"必须标定，不能照搬自家的常数。

用法
----
    import opp_motion as OM

    geom   = OM.calibrate(masks, seat="top")      # 牌厚/牌距/摸牌在哪一头
    states = OM.scan(masks, geom, ts)             # 逐帧结构 + 锚定量化后的张数
    events = OM.events_of(states, "top")          # 摸牌 / 打牌(摸切|手切) / 副露

    # 命令行：跑一个 probe 目录，出事件表 + 图文核对条
    python opp_motion.py --dir probe/opp_1213_161133 --review probe/review_opp

成本：`read()` 单帧单座 ≈ 0.06ms（半分辨率，见 --bench），三座合计 < 0.2ms/帧。
30fps 下占单核 < 1%，实时完全够。
"""

from __future__ import annotations

import argparse
import glob
import sys
from dataclasses import dataclass
from pathlib import Path

import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 摸牌在哪一头 —— 几何先验（图像坐标里的方向）。
#:
#: 每个人的手牌是**从左往右**摆，摸牌的牌摆在握牌手的右边：
#:   · 自家（屏幕下方，面朝上）  右手在我们右边 → 摸牌在 +x
#:   · 对家（面朝下）            旋转 180°      → 摸牌在 −x
#:   · 上家（屏幕左侧，面朝右）  右手朝下      → 摸牌在 +y
#:   · 下家（屏幕右侧，面朝左）  右手朝上      → 摸牌在 −y
#: 实测对家确实是 −x（13 张 736..1330，摸牌出现在 672..714），所以这张表当先验用。
#: 用它给投影轴**定朝向**：轴一律指向"摸牌那一头"，于是摸牌永远在 + 端，
#: 下游不用再判左右，少一整类符号错误。
TAIL_HINT = {
    "top": (-1.0, 0.0),
    "left": (0.28, 0.96),
    "right": (-0.28, -0.96),
    "self": (1.0, 0.0),
}

#: 占用判定：p > OCC_FRAC * 牌厚。牌缝让 p 掉到 1~2，牌内侧是满的，两边离得远。
OCC_FRAC = 0.40

#: 同组内相邻两段，间隔 ≤ 这个比例（× pitch）算牌缝（实测 1~2px）。
SEAM_FRAC = 0.30

#: 独立摸牌的宽度范围（× pitch）。立直后横置的摸牌会宽到 ~1.4，
#: 而**别家**立直时摸牌是**侧放**（沿轴的宽度 ≈ 3 倍牌距），所以另有一段放宽的区间。
TAIL_W = (0.55, 1.75)
TAIL_W_SIDE = (2.10, 4.60)      # 立直后侧放的摸牌

#: 摸牌与连块的缝 ≥ 这个比例（× pitch）才算"独立"。
TAIL_GAP_MIN = 0.30

#: 连块长度的合理区间（× pitch）。
BLOCK_N = (0.55, 15.5)

#: 平台去抖：稳定 ≥ 这么多帧才算一个状态（40fps 下 2 帧 = 48ms）。
MIN_PLATEAU = 2

#: 锚定量化：连续多少帧长度不变才提交新锚点。
ANCHOR_STABLE = 3

#: 相邻平台之间允许的最大过渡帧数，超过按"重新同步"处理。
MAX_TRANS = 45

#: 平台内归并的容差（单位：张）。侧家的相邻状态间隔实测可以是 1.5 张，
#: 所以必须比 1.5 小、又比噪声（±0.2）大。
PLATEAU_TOL = 0.35

#: 一个"真状态"至少要活这么久（秒）。实测摸牌态 0.6~1.0s、打牌后的静止态 5s+，
#: 而动画中间态只有 0.02~0.1s —— 差一个数量级，直接用时间切。
MIN_STATE_SEC = 0.45

#: 连块内部允许的最大"洞"（× pitch）。真手牌是实心的；
#: 洞 ≥ 这个值说明牌正在飞/正在重排（打牌动画、副露重排都会短暂裂开）。
SETTLE_HOLE = 1.15


# --------------------------------------------------------------------------- #
# 一维投影 + 分组
# --------------------------------------------------------------------------- #
def hand_cut(prof: np.ndarray, lo: int, hi: int, *, drop: float = 0.78,
             min_run: int = 4, min_save: float = 1.4, side: str = "hi") -> int:
    """在 [lo,hi) 里按**厚度台阶**切出"手牌段"。

    为什么要切：侧家的副露和手牌摆在同一行上，而**副露的牌比手牌小**
    （手牌 89×141、副露 75×86，见 extract.py），所以占用曲线的高度在那一段会台阶式下降
    （实测 34 → 20，比值 0.6，和 86/141=0.61 对得上）。不切，那段会被算进手牌长度。

    做法：拟合 log h 的**平滑线性趋势**（透视让 h 沿行平滑递减），再看 h/趋势 的台阶——
    这样"牌变小了"和"往远处去了"才分得开（只看绝对值分不开）。

    `side`：从哪一头扫进来看台阶。`"hi"` 表示手牌紧挨着摸牌那一侧（对家就是这种情况），
    `"lo"` 表示副露在远侧。两侧都试、取让事件流自洽的那个（见 `auto_cut`）。
    """
    n = hi - lo
    if n < 12:
        return lo if side == "hi" else hi
    h = np.asarray(prof[lo:hi], dtype=np.float64)
    h = np.convolve(h, np.ones(5) / 5.0, mode="same")
    h = np.maximum(h, 1.0)

    x = np.arange(n, dtype=np.float64)
    y = np.log(h)
    med = float(np.median(h[h > 0])) if (h > 0).any() else 1.0
    mask = h >= 0.8 * med                # 用偏厚的那一半拟合趋势
    xb, yb = x[mask], y[mask]
    if xb.size < 8:
        return lo if side == "hi" else hi
    A = np.stack([xb, np.ones_like(xb)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, yb, rcond=None)
    ratio = h / np.maximum(np.exp(a * x + b), 1e-6)

    thin = ratio < drop
    if side == "hi":
        k, run, cut = n - 1, 0, None
        while k >= 0:
            if thin[k]:
                run += 1
                if run >= min_run:
                    cut = k
                    break
            else:
                run = 0
            k -= 1
        if cut is None:
            return lo
        cand = lo + cut
        if tile_units(prof, lo, cand) < min_save or tile_units(prof, cand, hi) < 2.0:
            return lo
        return cand

    k, run, cut = 0, 0, None
    while k < n:
        if thin[k]:
            run += 1
            if run >= min_run:
                cut = k
                break
        else:
            run = 0
        k += 1
    if cut is None:
        return hi
    cand = lo + cut + run
    if tile_units(prof, cand, hi) < min_save or tile_units(prof, lo, cand) < 2.0:
        return hi
    return cand


def tau_per_tile(masks, seat: str, *, max_frames: int = 300) -> float | None:
    """推 **每张牌占多少 τ**（一个座位一个常数）。

    不能再用"最大峰 = 13 张"这个假设：**录像经常是从一局中间开始录的**，
    那一家的手牌已经因为副露变少了（实测上家最大峰只有 13 张该有的一半），
    按 13 去算会把每张牌算大一倍。

    现在这样做：先取 τ 直方图的显著峰，再枚举"主峰 = n 张牌"（n 从 4 到 14），
    挑"让所有峰都尽量落在整数张上"的那个 n，τ/张 = 主峰 / n。
    残余量直接就是这次标定的质量指标。
    """
    g = SeatGeom(seat=seat, ux=-1.0, uy=0.0, pitch=1.0, thick=30.0, tail_side=1)
    taus: list[float] = []
    step = max(1, len(masks) // max_frames)
    for i in range(0, len(masks), step):
        p = profile(masks[i], g)
        th = thickness(p)
        if th <= 0:
            continue
        gs = groups_of(p, th, max(2.0, 0.22 * th))
        if not gs:
            continue
        blk = max(gs, key=lambda x: x[1] - x[0])
        t = tile_units(p, blk[0], blk[1])
        if 2.0 < t < 24.0:
            taus.append(t)
    if len(taus) < 30:
        return None
    edges = np.arange(2.0, 24.0, 0.125)
    h, _ = np.histogram(np.asarray(taus), bins=edges)
    hs = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
    if hs.max() <= 0:
        return None
    idx_peaks = [i for i in range(1, len(hs) - 1)
                 if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] >= 0.05 * hs.max()]
    if not idx_peaks:
        return None
    peaks = np.array([(edges[i] + edges[i + 1]) / 2.0 for i in idx_peaks])
    dom = float(peaks[int(np.argmax([hs[i] for i in idx_peaks]))])

    best = None
    for n in range(4, 15):
        p = dom / n
        if not (0.70 <= p <= 2.80):
            continue
        res = float(np.mean(np.abs(peaks / p - np.round(peaks / p))))
        if peaks.max() / p > 15.0:            # 手牌不可能超过 15 张
            continue
        if best is None or res < best[1] - 1e-9 or (abs(res - best[1]) < 0.02 and n > best[2]):
            best = (p, res, n)
    if best is None:
        return None
    return float(best[0])


#: 中央面板"余 N"那一行数字的位置（1920×1080，实测 203434 帧：x 923~995 y 435~454）。
WALL_BOX = (918, 428, 1002, 460)          # (x0, y0, x1, y1)


def wall_signature(frame: np.ndarray, *, bgra: bool = True,
                   box=WALL_BOX, ds: int = 2) -> np.ndarray:
    """中央面板"牌山剩余 N 张"那一行 → **二值签名**（每帧 75 字节）。

    为什么要它：**余 N 减一 = 一定有人摸了牌** —— 这是整数、单调、不受透视影响，
    比"手牌区变宽了"那种推断稳得多。这里不认字，只把这一行数字的**二值图形**
    降采样后存下来：相邻两帧签名不同 → 这个数变了 → 有人摸牌了。
    要读数的话，分析端可以拿这些签名聚类后反推数字（一局内单调递减，自动可标）。
    """
    x0, y0, x1, y1 = box
    sub = frame[y0:y1, x0:x1]
    if bgra:
        b, g, r = sub[..., 0].astype(np.int32), sub[..., 1].astype(np.int32), sub[..., 2].astype(np.int32)
    else:
        r, g, b = sub[..., 0].astype(np.int32), sub[..., 1].astype(np.int32), sub[..., 2].astype(np.int32)
    cy = (g > 120) & (b > 120) & (g > r + 40)          # 青色数字
    small = cy[::ds, ::ds]
    return np.packbits(small.astype(np.uint8).ravel())


def white_mask(r, g, b):
    """牌背的**白色棱边**（每张牌一侧都有一条亮白边）。

    这是目前最干净的一条信号：实测一张牌一条白带，宽度 31~42px，
    数白带就是数牌 —— `frame0` 上对家 **13 条 = 13 张**、上家 **13 条 = 13 张**，
    一条不多一条不少（比"数暗缝"稳得多，暗缝只有 −10%~−50% 的灰度起伏，
    白边是接近纯白的高对比块）。
    """
    return (r > 195) & (g > 195) & (b > 185) & (np.abs(r - b) < 45)


def _otsu_thr(v: np.ndarray) -> float:
    """一维 Otsu：把值分成"低"和"高"两类，返回分界。

    白带剖面是典型的两类分布（没有白边的列 vs 白边列），但**头像/名牌这种大块白色**
    会把 p95 顶得很高（实测下家的阈值被顶到几乎只剩最亮的一条带能过），
    固定比例阈值在那种情况下就废了。Otsu 只看两个峰之间的谷，不受峰高影响。
    """
    x = np.asarray(v, dtype=np.float64)
    if x.size < 4 or x.max() <= x.min():
        return float(x.max()) if x.size else 0.0
    hist, edges = np.histogram(x, bins=64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = hist.astype(np.float64)
    tot = w.sum()
    if tot <= 0:
        return float(x.max())
    p = w / tot
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom <= 1e-12] = 1e-12
    sigma = (mu_t * omega - mu) ** 2 / denom
    k = int(np.argmax(sigma))
    return float(centers[k])


def count_bands(wp: np.ndarray, *, min_w: int = 8, max_w: int = 60) -> list[tuple[int, int]]:
    """白带剖面 → [(起, 止)] 列表。宽度在 [min_w, max_w] 之间的连续白块才算一条。

    阈值用 Otsu（只看"有白边/没白边"两类的谷），所以：
      · 各座位亮度不同 → 自动适配；
      · 头像/名牌那种大块白色把高值顶高 → 不影响分界位置。
    """
    p = np.asarray(wp, dtype=np.float64)
    if p.size == 0 or p.max() <= 0:
        return []
    thr = _otsu_thr(p)
    if p.max() - thr < 1.0:
        thr = 0.5 * float(p.max())
    on = p >= thr
    out: list[tuple[int, int]] = []
    i = 0
    while i < on.size:
        if on[i]:
            j = i
            while j + 1 < on.size and on[j + 1]:
                j += 1
            if min_w <= (j - i) <= max_w:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def fit_axis(masks, seat: str, max_frames: int = 60, *,
             vertical: bool | None = None,
             tail_hint: tuple[float, float] | None = None) -> tuple[float, float]:
    """拟合牌行方向（单位向量），并按尾端先验定向（轴指向摸牌那一头）。

    做法：沿主轴（横排用 x、竖排用 y）分箱，取每箱另一坐标的**均值**，
    对这些点做一次最小二乘直线拟合，再用 MAD 拒绝离群箱、拟合第二次。
    为什么不用 PCA：实测上家的掩码里混着左上角的 UI 白块（宝牌面板），
    PCA 会被那几块大面积的像素拽偏 20° 以上（实测拟合出 (0.01,−1.00)，
    真值约 (−0.28,+0.96)）。分箱取均值再拒绝离群，对小块干扰稳得多。

    `vertical` / `tail_hint` 给"已经校正成标准横排"的输入用（QuadRow）：
    那时牌行一定沿 x、摸牌一定在 u=0 端，不用猜。
    """
    pts = []
    for i in range(0, len(masks), max(1, len(masks) // max_frames)):
        m = masks[i] > 127
        if m.sum() < 200:
            continue
        yy, xx = np.nonzero(m)
        pts.append((xx.astype(np.float64), yy.astype(np.float64)))
    hint = tail_hint if tail_hint is not None else TAIL_HINT.get(seat, (1.0, 0.0))
    if not pts:
        return hint

    x = np.concatenate([p[0] for p in pts])
    y = np.concatenate([p[1] for p in pts])
    if vertical is None:
        vertical = seat != "top"
    prim, sec = (y, x) if vertical else (x, y)

    bin_w = 3.0
    idx = np.floor((prim - prim.min()) / bin_w).astype(np.int64)
    cnt = np.bincount(idx)
    keep = cnt >= 8                       # 太稀的箱不要（牌缝里没几个像素）
    if keep.sum() < 6:
        return hint
    psum = np.bincount(idx, weights=prim)
    ssum = np.bincount(idx, weights=sec)
    px = psum[keep] / cnt[keep]
    sy = ssum[keep] / cnt[keep]

    a, b = 0.0, float(np.median(sy))
    for _ in range(2):
        A = np.stack([px, np.ones_like(px)], axis=1)
        sol, *_ = np.linalg.lstsq(A, sy, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        resid = sy - (a * px + b)
        mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-6
        ok = np.abs(resid) <= 4.0 * mad
        if ok.sum() < 6:
            break
        px, sy = px[ok], sy[ok]

    if vertical:
        ux, uy = a, 1.0
    else:
        ux, uy = 1.0, a
    n = (ux * ux + uy * uy) ** 0.5 or 1.0
    ux, uy = ux / n, uy / n
    hx, hy = hint
    if ux * hx + uy * hy < 0:             # 让轴指向摸牌那一头
        ux, uy = -ux, -uy
    return (ux, uy)


#: 投影时的绝对原点偏移。profile() 的索引必须**跨帧可比**：
#: 判"连块两端有没有动"要拿不同帧的 block_lo/block_hi 相减，
#: 如果每帧都减去本帧最小值，端点就全漂了（这个坑踩过一次）。
S_OFFSET = 4096


def profile(mask: np.ndarray, geom: "SeatGeom") -> np.ndarray:
    """牌背掩码 → 沿牌行方向的一维占用曲线（值 ≈ 牌在正交方向的厚度）。

    投影 = 每个牌背像素在牌行方向上的坐标直方图，索引用**绝对坐标 + S_OFFSET**，
    所以不同帧的 group 位置可以直接相减。斜排的座位（上下家）用拟合出来的方向投影，
    牌缝在曲线上仍然是坑，但不会被 x 漂移抹平。
    """
    m = mask > 127 if mask.dtype != np.bool_ else mask
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return np.zeros(1, np.float32)
    s = xs.astype(np.float32) * geom.ux + ys.astype(np.float32) * geom.uy
    idx = (np.floor(s) + S_OFFSET).astype(np.int32)
    idx = np.clip(idx, 0, None)
    return np.bincount(idx, minlength=int(idx.max()) + 1).astype(np.float32)


def thickness(p: np.ndarray) -> float:
    """牌厚基准 = 非零像素中位数。

    不能用 p.max()：UI 白线、立直棒、头像高光会造出一两个孤立的巨大值，
    按 max 定阈值会把真牌判成空（上一版就是这么错的）。
    """
    pnz = p[p > 0]
    if pnz.size < 8:
        return 0.0
    return float(np.median(pnz))


def _runs(on: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    if not on.any():
        return []
    pad = np.concatenate(([0], on.astype(np.int8), [0]))
    idx = np.flatnonzero(np.diff(pad) != 0)
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def groups_of(p: np.ndarray, thick: float, seam_px: float) -> list[tuple[int, int]]:
    """占用曲线 → 分组。间隔 ≤ SEAM_FRAC*pitch 的相邻段并成一组。"""
    if thick <= 0:
        return []
    on = p > max(2.0, OCC_FRAC * thick)
    seam = max(2, int(round(seam_px)))
    out: list[tuple[int, int]] = []
    for a, b in _runs(on, 2):
        if out and a - out[-1][1] <= seam:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


# --------------------------------------------------------------------------- #
# 手牌区四边形 → 标准横排（透视校正）
# --------------------------------------------------------------------------- #
#: 三家暗牌手牌区的四边形（归一化，ul→ll→lr→ur 绕一圈）。数值来自
#: `layout.py`，那里的注释写了怎么量的、为什么用四边形。
#: 摸牌一律在 **ul 那一端**。
#: 摸牌在四边形**哪一个角**那一端。由"摸牌摆在握牌手的右边"推出来：
#:   · 对家（面朝我们） 右手在我们左边 → 牌行左端 = ul（实测 112 次都在这一端）
#:   · 上家（面朝右）   右手朝屏幕下 → 牌行下端 = ll（用户截图上那一端多出一张）
#:   · 下家（面朝左）   右手朝屏幕上 → 牌行上端 = ul
#: 校正成标准横排时一律把这一端放在 u=0，于是下游只认"摸牌在 +s 端"，
#: 不用再管每个座位的左右上下。
TAIL_AT = {"top": "ul", "left": "ll", "right": "ul"}


def hand_quad(seat: str):
    """取某个座位的手牌区 Quad（沿用 layout.py 的唯一来源）。"""
    from ..vision import layout

    name = {"top": "TOP_HAND_AREA", "left": "LEFT_HAND_AREA",
            "right": "RIGHT_HAND_AREA"}.get(seat)
    return getattr(layout, name) if name else None


def meld_quad(seat: str):
    """取同座位的副露区 Quad —— 从手牌区里**扣掉**它。

    为什么必须扣：侧家的副露和手牌**摆在同一行上**，一副露就是 3~4 张橙背
    （暗杠、加杠里盖着的牌），会和手牌的橙色连成一条，跨度从此不再等于手牌长度
    （实测上家跨度全程卡在 498 左右，不管副露几次都不变——因为手牌少 3 张、
    副露那边正好多 3 张）。
    """
    from ..vision import layout

    name = {"top": "TOP_MELD_AREA", "left": "LEFT_MELD_AREA",
            "right": "RIGHT_MELD_AREA"}.get(seat)
    return getattr(layout, name) if name else None


def _inside_quad(x, y, q, fw: int, fh: int) -> np.ndarray:
    """点 (x,y)（屏幕像素）是否落在归一化四边形 q 内（射线法，向量化）。"""
    px = q.to_pixels(fw, fh)
    poly = [(px[0], px[1]), (px[2], px[3]), (px[4], px[5]), (px[6], px[7])]
    inside = np.zeros(np.shape(x), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
        inside ^= cond & (x < xin)
    return inside


def _homography(src, dst) -> np.ndarray:
    """4 组对应点求 3×3 单应（src→dst）。纯 numpy，不依赖 opencv。"""
    A = np.zeros((8, 8), np.float64)
    b = np.zeros(8, np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i] = u
        b[2 * i + 1] = v
    h = np.linalg.solve(A, b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


class QuadRow:
    """把一个四边形区域采成"标准横排"掩码（牌行方向为 u，摸牌在 u=0 端）。

    为什么值得做：上下家是斜的平行四边形 + 透视，牌距一路从 17px 变到 23px，
    "连块长了一格"在不同位置对应的像素数不一样。校正成标准矩形以后
    牌距恒定，三个座位用完全同一套阈值，而且框紧贴牌，副露/UI 白块都出框了。

    实现：**预先把映射算成索引数组**，每帧只是一次 fancy-index，
    比重采样省一个数量级（实测 0.1ms/帧/座）。
    """

    def __init__(self, seat: str, frame_w: int, frame_h: int, *, scale: float = 0.5,
                 exclude_meld: bool = False):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.exclude = meld_quad(seat) if exclude_meld else None
        q = hand_quad(seat)
        if q is None:
            raise ValueError(f"{seat}: layout.py 里没有手牌区四边形")
        px = q.to_pixels(frame_w, frame_h)
        ul, ll, lr, ur = (px[0:2], px[2:4], px[4:6], px[6:8])

        def dist(a, b):
            return float(np.hypot(a[0] - b[0], a[1] - b[1]))

        w_up, h_side = dist(ul, ur), dist(ul, ll)
        tail_at = TAIL_AT.get(seat, "ul")
        if w_up >= h_side:                    # 牌行沿上边（对家）
            order = [ul, ur, lr, ll] if tail_at == "ul" else [ur, ul, ll, lr]
            w, h = w_up, h_side
        else:                                 # 牌行沿左边（上下家）
            order = [ul, ll, lr, ur] if tail_at == "ul" else [ll, ul, ur, lr]
            w, h = h_side, w_up
        self.seat = seat
        self.w = max(64, int(round(w * scale)))
        self.h = max(16, int(round(h * scale)))
        self.scale = scale

        dst = [(0.0, 0.0), (float(self.w), 0.0),
               (float(self.w), float(self.h)), (0.0, float(self.h))]
        self.H = _homography([(float(x), float(y)) for x, y in order], dst)
        Hinv = np.linalg.inv(self.H)

        u, v = np.meshgrid(np.arange(self.w, dtype=np.float64) + 0.5,
                           np.arange(self.h, dtype=np.float64) + 0.5)
        ones = np.ones_like(u)
        P = np.stack([u, v, ones], axis=0).reshape(3, -1)
        S = Hinv @ P
        sxx = S[0] / S[2]
        syy = S[1] / S[2]
        self.valid = (np.isfinite(sxx) & np.isfinite(syy)
                      & (sxx >= 0) & (sxx < frame_w) & (syy >= 0) & (syy < frame_h))
        xs = np.clip(sxx, 0, frame_w - 1).astype(np.int32)
        ys = np.clip(syy, 0, frame_h - 1).astype(np.int32)

        xs = xs.reshape(self.h, self.w)
        ys = ys.reshape(self.h, self.w)
        self.valid = self.valid.reshape(self.h, self.w)
        self.x0, self.x1 = int(xs.min()), int(xs.max()) + 1
        self.y0, self.y1 = int(ys.min()), int(ys.max()) + 1
        self.mx = xs - self.x0
        self.my = ys - self.y0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def profile_row(self, frame: np.ndarray, *, bgra: bool = True,
                    want_extent: bool = False, exclude_box=None):
        """整帧 → 沿牌行的**占用曲线**（int16）+ 牌厚中位数。

        这一步是整个采集链最关键的一处实现选择：**不做重采样**，而是把掩码里的
        每个像素正向映射到 (u,v)，再对 u 计数。原因：

        牌缝只有 1~2px。任何"先重采样成低分辨率再统计"的做法都会**抽样漏掉缝**
        （实测把 635px 的牌列采成 318px 后，缝全被跳过，曲线变成一条实心长条，
        牌距估成 34 而真值 23，整条状态机崩）。正向映射不丢任何像素。

        `want_extent=True` 时额外返回**每个 u 列的 v 跨度**（ext_hi-ext_lo+1）：
        它比"像素计数"更接近"这张牌有多高"（计数会被掩码空洞/抗锯齿拉低），
        侧家要靠它把 τ（牌单位）算准到 ±0.1 张。

        成本：只用**置位像素**（实测 ~8k 个）做一次 3×N 的矩阵乘 + bincount，0.3ms 量级。
        """
        sub = frame[self.y0:self.y1, self.x0:self.x1]
        if bgra:
            b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
        else:
            r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
        m = warm_mask(r, g, b)
        nb = self.w
        prof = np.zeros(nb, np.int16)
        ext = np.zeros(nb, np.int16)
        ys, xs = np.nonzero(m)
        if xs.size == 0:
            return (prof, 0.0, ext) if want_extent else (prof, 0.0)
        P = np.stack([(xs + self.x0).astype(np.float64),
                      (ys + self.y0).astype(np.float64),
                      np.ones(xs.size)])
        S = self.H @ P
        u = S[0] / S[2]
        v = S[1] / S[2]
        idx = np.floor(u).astype(np.int32)
        # ⚠️ u 和 v **都要**在框内：只裁 bbox 不裁多边形的话，框角上的
        # 宝牌面板、副露、玩家名牌都会被算进来（实测上家一个 u 列数出 146 个像素，
        # 而牌厚只有 19，整条曲线变成实心块、pitch 直接量错）。
        ok = (idx >= 0) & (idx < nb) & (v >= 0) & (v < float(self.h))
        if self.exclude is not None and ok.any():
            # 扣掉副露区（侧家的副露和手牌在同一行上，不扣就会连成一条）
            try:
                bad = _inside_quad((xs + self.x0).astype(np.float64),
                                   (ys + self.y0).astype(np.float64),
                                   self.exclude, self.frame_w, self.frame_h)
                ok &= ~bad
            except Exception:
                pass
        if not ok.any():
            return (prof, 0.0, ext) if want_extent else (prof, 0.0)
        # 动态扣除：副露模块**当帧**给出的副露牌包围盒，换算成 u 区间后整段丢掉。
        # 侧家的副露和手牌在同一条行上，不扣的话"连块远端"会随着副露出现/重排
        # 前后跳 5~6 张牌（实测），端点位移判据就没法用了。
        if exclude_box is not None:
            x0b, y0b, x1b, y1b = exclude_box
            if x1b > x0b and y1b > y0b:
                us = []
                for (cx, cy) in ((x0b, y0b), (x1b, y0b), (x0b, y1b), (x1b, y1b)):
                    s = self.H @ np.array([cx, cy, 1.0])
                    if abs(s[2]) > 1e-9:
                        us.append(s[0] / s[2])
                if us:
                    u0, u1 = min(us), max(us)
                    ok &= ~((u >= u0) & (u <= u1))
        ii, vv = idx[ok], v[ok]
        cnt = np.bincount(ii, minlength=nb)
        prof[:] = cnt
        if want_extent:
            vlo = np.full(nb, np.inf)
            vhi = np.full(nb, -np.inf)
            np.minimum.at(vlo, ii, vv)
            np.maximum.at(vhi, ii, vv)
            has = np.isfinite(vlo) & np.isfinite(vhi)
            ext[has] = np.round(vhi[has] - vlo[has] + 1.0).astype(np.int16)
        th = float(np.median(prof[prof > 0])) if (prof > 0).any() else 0.0
        return (prof, th, ext) if want_extent else (prof, th)

    def _gray_maps(self) -> np.ndarray:
        """预计算 bbox 里每个像素的 u 分箱（-1 = 不在四边形内）。只算一次。"""
        cached = getattr(self, "_gm", None)
        if cached is not None:
            return cached
        yy, xx = np.mgrid[0:self.y1 - self.y0, 0:self.x1 - self.x0]
        P = np.stack([(xx.ravel() + self.x0).astype(np.float64),
                      (yy.ravel() + self.y0).astype(np.float64),
                      np.ones(xx.size)])
        S = self.H @ P
        u, v = S[0] / S[2], S[1] / S[2]
        ok = (u >= 0) & (u < self.w) & (v >= 0) & (v < float(self.h))
        idx = np.full(xx.size, -1, np.int32)
        idx[ok] = np.floor(u[ok]).astype(np.int32)
        self._gm = idx
        return idx

    def mask_strip(self, frame: np.ndarray, *, bgra: bool = True,
                   scale: float = 0.5) -> np.ndarray:
        """整帧 → 标准横排的**牌背掩码条**（0.5 倍，uint8 0/1）。

        这是给排查用的：把"掩码到底把什么当成了手牌"存下来，事后可以直接看
        （`archive/legacy_tools/show_strip.py`），不用再猜 ROI 有没有偏、有没有把木边框/头像算进去。
        0.5 倍下每座每帧约 1.6KB，150 秒也就 5MB。
        """
        m = self.warp(frame, bgra=bgra)                    # 0/255，原尺寸 (h, w)
        if scale >= 0.999:
            return (m > 127).astype(np.uint8)
        h2 = max(1, int(round(m.shape[0] * scale)))
        w2 = max(1, int(round(m.shape[1] * scale)))
        yi = (np.arange(h2) / scale).astype(np.int32).clip(0, m.shape[0] - 1)
        xi = (np.arange(w2) / scale).astype(np.int32).clip(0, m.shape[1] - 1)
        return (m[yi][:, xi] > 127).astype(np.uint8)

    def white_profile(self, frame: np.ndarray, *, bgra: bool = True) -> np.ndarray:
        """整帧 → 沿牌行的**白边剖面**（每个 u 列有多少白色棱边像素）。

        一张牌一条白带 → 数白带就是数牌（实测 13 条 = 13 张，误差 0）。
        和 gray_profile 用同一套 u 映射，成本一样（一次 bincount）。
        """
        sub = frame[self.y0:self.y1, self.x0:self.x1]
        if bgra:
            b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
        else:
            r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
        wm = white_mask(r.astype(np.int32), g.astype(np.int32), b.astype(np.int32))
        idx = self._gray_maps()
        own = idx >= 0
        out = np.zeros(self.w, np.float32)
        if not own.any():
            return out.astype(np.float16)
        # 用 bincount 而不是 add.at：add.at 是慢速循环实现，实测把采集帧率从
        # 22fps 拉到 12fps（三座各一次）。bincount 快一个量级。
        out[:] = np.bincount(idx[own],
                             weights=wm.ravel()[own].astype(np.float32),
                             minlength=self.w)
        return out.astype(np.float16)

    def gray_profile(self, frame: np.ndarray, *, bgra: bool = True) -> np.ndarray:
        """整帧 → 沿牌行的**灰度剖面**（float16，每个 u 列的平均亮度）。

        为什么需要它：牌背再"纯色"，**牌与牌之间那道暗线仍在**——实测对家灰度
        从 112 掉到 56~90（−20%~−50%），上家从 122 掉到 109（−11%）。
        这些"坑"就是**牌缝**，沿牌行是周期性的：
          · 周期 = 牌距（实测 45.9 / 38.7 / 44.1 px，与真值 45.5 / 39 / ~45 差 <2%）；
          · **坑的个数 + 1 = 这手牌有几张牌**（实测对家 12 个坑 → 13 张 ✓）。
        所以它既给出牌距、又直接给出张数，比"占用曲线高度积分"准得多。

        成本：u 映射预计算一次，之后每帧一次 gather + bincount（0.3ms 量级）。
        """
        sub = frame[self.y0:self.y1, self.x0:self.x1]
        if bgra:
            b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
        else:
            r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
        gray = (r.astype(np.float32) + g.astype(np.float32) + b.astype(np.float32)) / 3.0
        idx = self._gray_maps()
        own = idx >= 0
        out = np.zeros(self.w, np.float32)
        if not own.any():
            return out.astype(np.float16)
        ii = idx[own]
        flat = gray.ravel()
        s = np.bincount(ii, weights=flat[own], minlength=self.w)
        c = np.bincount(ii, minlength=self.w)
        has = c > 0
        out[has] = (s[has] / c[has]).astype(np.float32)
        return out.astype(np.float16)

    def warp(self, frame: np.ndarray, *, bgra: bool = True) -> np.ndarray:
        """整帧 → 标准横排的**牌背掩码**（0/255 uint8）。

        先做 fancy-index **采样**（只取 1.2 万个点），再在小图上算颜色掩码——
        直接对整个 bbox（20 万像素）算掩码再采样会慢 10 倍。
        """
        sub = frame[self.y0:self.y1, self.x0:self.x1]
        px = sub[self.my, self.mx]                 # (h, w, C)
        if bgra:
            b, g, r = px[..., 0], px[..., 1], px[..., 2]
        else:
            r, g, b = px[..., 0], px[..., 1], px[..., 2]
        out = warm_mask(r, g, b) & self.valid
        return (out * 255).astype(np.uint8)

    def warp_mask(self, mask: np.ndarray) -> np.ndarray:
        """已经是 0/255 掩码的整帧 → 标准横排掩码（分析旧数据用）。"""
        m = mask > 127
        m = m[self.y0:self.y1, self.x0:self.x1]
        return ((m[self.my, self.mx] & self.valid) * 255).astype(np.uint8)


def hand_box_from_row(row: "QuadRow", lo: float, hi: float,
                      frame_w: int, frame_h: int, pad: int = 2):
    """把手牌区的 u 区间 [lo, hi] 映射回屏幕像素包围盒。

    副露区是标定的最大范围，与当前手牌区重叠；实时处理副露快照时必须把
    当前手牌的范围剔除，否则手牌牌背/白边会被当成新增副露牌。这里不重新
    做视觉识别，直接用 OpponentStreamTracker 已经确认的手牌稳定块
    (block_lo/block_hi) 做逆透视映射，返回 ``vision.detect.Box`` 或 None。
    """
    if not (hi > lo) or hi - lo < 4:
        return None
    try:
        Hinv = np.linalg.inv(row.H)
    except Exception:
        return None
    pts = []
    for u in (float(lo), float(hi)):
        for v in (0.0, float(row.h)):
            q = Hinv @ np.array([u, v, 1.0])
            if abs(q[2]) < 1e-9:
                continue
            pts.append((q[0] / q[2], q[1] / q[2]))
    if not pts:
        return None
    x0 = max(0, int(np.floor(min(x for x, _ in pts))) - pad)
    y0 = max(0, int(np.floor(min(y for _, y in pts))) - pad)
    x1 = min(int(frame_w), int(np.ceil(max(x for x, _ in pts))) + pad)
    y1 = min(int(frame_h), int(np.ceil(max(y for _, y in pts))) + pad)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    from ..vision.detect import Box

    return Box(x0, y0, x1, y1)


def warm_mask(r, g, b) -> np.ndarray:
    """牌背掩码（暖色、饱和）。两套皮肤都覆盖：

    · 橙背 (245,170,60)：r−b=185、g=170
    · 红背 (121,10,35) ：r−b=86、g=10
    米白明牌 (245,235,215) 的 r−b 只有 30，被切掉；桌布 r−b 是负的，也被切掉。
    暗红墨（中/發 的字）的 g−b 是负的，一并用 g−b 挡住。
    """
    r = r.astype(np.int16)
    g = g.astype(np.int16)
    b = b.astype(np.int16)
    return (r > 90) & ((r - b) > 55) & (g < 205) & ((g - b) > -5)


def hand_quads_available(seat: str) -> bool:
    try:
        return hand_quad(seat) is not None
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# 标定
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SeatGeom:
    """一个座位锁死的几何先验。"""

    seat: str
    ux: float                    # 牌行方向（单位向量）
    uy: float
    pitch: float                 # 牌距（像素）
    thick: float                 # 牌在正交方向的厚度（像素）
    tail_side: int               # -1 = 摸牌在轴的负端；+1 = 正端；0 = 没见过
    source: str = ""

    def __str__(self) -> str:
        side = {-1: "负端", 1: "正端", 0: "未知"}[self.tail_side]
        return (f"SeatGeom({self.seat} 方向=({self.ux:+.2f},{self.uy:+.2f}) "
                f"pitch={self.pitch:.2f} thick={self.thick:.1f} 摸牌在{side} "
                f"[{self.source}])")


def _pitch_candidates(blens, tails, thick: float, seat: str) -> list[float]:
    """凑几个互相独立的牌距估计，最后取中位数。"""
    out: list[float] = []

    # (a) 独立张自己的宽度 ≈ 一张牌
    out.extend(w for w, _ in tails)

    # (b) 稳定连块长度之间的**最小正差** = 一张牌（最干净：与绝对张数无关）
    v = np.array(sorted({round(x) for x in blens if x > 8}), dtype=np.float64)
    if v.size >= 2:
        d = np.diff(v)
        d = d[d > 3]
        if d.size:
            med = float(np.median(d))
            out.append(float(np.median(d[d <= med * 1.6])))

    # (c) 常见连块长度 / 13（只在开局无副露时成立，放后面）
    if blens:
        common = float(np.median([x for x in blens if x > 0.8] or [0]))
        if common > 0.8:
            out.append(common / 13.0)

    #: (d) 兜底：τ 的定义就是"一张牌 = 1"，所以直接 1.0
    out.append(1.0)
    return [c for c in out if 0.4 <= c <= 2.5]


def period_of(p: np.ndarray, lo: int = 8, hi: int = 64) -> float | None:
    """一维占用曲线的**周期** = 牌距（自相关法）。

    为什么还要这一路：牌距的其它估计都受"张数未知"或"垃圾小段"影响，
    而牌缝是**周期性**的——占一维曲线的自相关，第一个峰就是牌距，
    跟绝对张数、pitch 先验都没关系，也不怕副露/换局。

    上下家是斜排，牌缝在投影里被抹浅（实测只掉到 12/20），但周期还在。
    """
    q = p.astype(np.float64)
    q = q - q.mean()
    n = q.size
    if n < 4 * lo:
        return None
    f = np.fft.rfft(q, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    seg = ac[lo:min(hi, n - 1)]
    if seg.size < 3:
        return None
    k = int(np.argmax(seg)) + lo
    if ac[k] < 0.12:                     # 周期性不明显（被遮挡/整排粘死）
        return None
    # 抛物线插值，别停在整数像素上
    if 1 <= k < n - 1:
        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
        den = (y0 - 2 * y1 + y2)
        if abs(den) > 1e-9:
            k = k + 0.5 * (y0 - y2) / den
    return float(k)


def seam_pitch(p: np.ndarray, lo: int, hi: int) -> float | None:
    """在连块 [lo,hi) 里量**相邻牌缝的间距** = 局部牌距（直接量，不靠先验）。

    牌缝在曲线上是深度 15~30% 的坑。斜排座位的牌缝被透视"抹浅"，
    所以阈值取 0.80×中位数，只认明显的坑；间距取中位数，个别漏检一个缝
    也只是少一个样本，不会整体偏。
    """
    seg = p[max(0, lo):min(len(p), hi)].astype(np.float64)
    if seg.size < 12:
        return None
    ref = float(np.median(seg))
    if ref <= 2:
        return None
    below = seg < 0.80 * ref
    if not below.any():
        return None
    # 坑的中心
    runs = _runs(below, 1)
    dips = [0.5 * (a + b) + max(0, lo) for a, b in runs]
    if len(dips) < 3:
        return None
    gaps = np.diff(dips)
    gaps = gaps[gaps > 4]
    if gaps.size < 2:
        return None
    med = float(np.median(gaps))
    keep = gaps[(gaps > 0.6 * med) & (gaps < 1.5 * med)]
    return float(np.median(keep)) if keep.size >= 2 else None


def tile_units(prof: np.ndarray, lo: int, hi: int) -> float:
    """[lo,hi) 段换算成**牌单位** τ = Σ du / h(u)。

    h(u) 是占用曲线在该处的高度，也就是"这里那张牌有多厚"。牌的世界尺寸是常数，
    所以 1/h 就是"每像素等于多少张牌"的局部比例尺 —— 透视（近处牌大、远处牌小）
    在这一步被除掉了。

    ⚠️ h 必须先**平滑**再积分：h 的逐点噪声 ±10% 会直接变成 τ 的 ±10% 误差
    （13 张牌就是 ±1.3 张，足以把"少 1 张"和"少 2 张"混起来）。
    这里用 3 次多项式最小二乘拟合 h(u)（透视是慢变函数，多项式完全跟得上，
    逐点的牌缝/抗锯齿噪声被平均掉），比滑动平均稳得多。
    """
    seg = np.asarray(prof[max(0, lo):min(len(prof), hi)], dtype=np.float64)
    n = seg.size
    if n == 0:
        return 0.0
    h = np.maximum(seg, 1.0)
    if n >= 24:
        x = np.linspace(-1.0, 1.0, n)
        ok = h > 0.25 * float(np.median(h))
        if ok.sum() >= 8:
            deg = 3 if n >= 60 else 2
            try:
                coef = np.polyfit(x[ok], h[ok], deg)
                fit = np.polyval(coef, x)
                med = float(np.median(h[ok]))
                fit = np.clip(fit, 0.35 * med, 2.5 * med)
                h = fit
            except Exception:
                pass
        else:
            h = np.convolve(h, np.ones(5) / 5.0, mode="same")
    else:
        h = np.convolve(h, np.ones(3) / 3.0, mode="same")
    h = np.maximum(h, 1.0)
    return float(np.sum(1.0 / h))


def _pitch_from_gaps(gaps: list[float], lo: float, hi: float) -> tuple[float, float] | None:
    """用"稳定状态之间跨度的差值"定牌距（**上下家的主用手段**）。

    为什么这条最可靠：手牌的张数只会变 ±1（摸/打）、±2~4（副露）、或换局重置，
    所以**相邻稳定状态之间的跨度差**一定是牌距的整数倍。而绝对值里混着一个常数偏移
    （牌行的首尾各有半张牌的抗锯齿/高光边），所以"跨度/13"永远差一点——
    实测上家：跨度 499 / 434 / 399，差值 65 和 35，真值牌距 35，
    但 499/35 = 14.26（不是整数），只看绝对值会以为牌距是 33.2。

    做法：取差值里最小的那一档（1 个牌距的过渡最常见），再取 [0.7, 1.4]×它 的中位数。
    返回 (pitch, 残差)，残差是各差值对它的相对偏差（越接近 0 越可信）。
    """
    if len(gaps) < 2 or hi <= lo:
        return None
    g = np.abs(np.asarray([d for d in gaps if abs(d) > 0.45 * lo], dtype=np.float64))
    if g.size < 2:
        return None
    gmin = float(np.min(g))
    core = g[(g >= 0.70 * gmin) & (g <= 1.40 * gmin)]
    if core.size == 0:
        return None
    p = float(np.median(core))
    if not (lo <= p <= hi):
        return None
    res = float(np.mean(np.abs(g / p - np.round(g / p))))
    return p, res


def _stable_runs(values: list[float | None], tol: float,
                 min_len: int = 3) -> list[float]:
    """逐帧跨度 → **持久**稳定状态的跨度序列（过渡噪声会被丢掉）。

    只留"连续至少 min_len 个采样都保持在同一个值附近"的平台，取每段的中位数。
    这步不能省：采样里混着动画的中间态（实测对家会冒出 200 / 285 / 313 这种
    半截跨度），它们的差值会把牌距的梳状结构彻底搅乱，`_pitch_from_gaps` 直接失效。
    """
    runs: list[list[float]] = []
    for v in values:
        if v is None:
            continue
        if runs and abs(v - np.median(runs[-1])) <= tol:
            runs[-1].append(float(v))
        else:
            runs.append([float(v)])
    return [float(np.median(r)) for r in runs if len(r) >= min_len]


def _pitch_from_integrality(blens: list[float], thick: float) -> tuple[float, float] | None:
    """用"连块长度必须是牌距的整数倍"反过来定牌距。

    为什么需要这一路：上下家的**牌缝在掩码里常常是看不见的**（两张橙背紧贴，
    中间没有暗线），自相关/缝隙间距全都会锁到 0.7 倍牌距这种次周期上
    （实测上家被估成 23.5，真值 34）——牌距一错，`n = 连块/牌距` 直接 20 张，整帧判废。

    但有一条硬约束一直在：**不管摸牌、副露，连块长度永远是 k × 牌距**。
    于是把 p 在 [0.55, 1.40]×牌厚 里细扫一遍，挑"让所有稳定长度都尽量落在整数倍上"
    的那个 p。半倍/三分之一的伪解会被下限挡掉（牌距不会小于半个牌厚）。

    返回 (pitch, 残差)；残差 > 0.12 说明这批长度本身就脏，不要用。
    """
    if len(blens) < 5 or thick <= 0:
        return None
    L = np.asarray([b for b in blens if b > 1.5 * thick], dtype=np.float64)
    if L.size < 5:
        return None
    best_p, best_res = None, 9.9
    for p in np.arange(0.55 * thick, 1.40 * thick, 0.25):
        k = L / p
        res = float(np.mean(np.abs(k - np.round(k))))
        if res < best_res - 1e-9:
            best_p, best_res = float(p), res
    if best_p is None:
        return None
    return best_p, best_res


def _pitch_estimate(cands: list[float], thick: float, seat: str,
                    blens: list[float] | None = None,
                    tails: list[tuple[float, float]] | None = None) -> tuple[float, str]:
    """从候选里取牌距：先按牌厚做合理性过滤，再取**最大的那个簇**。

    不能直接取全体中位数：候选里混着"顺手捞到的 4px 小碎片"这种垃圾，
    上家实测就被它拉到 4.0，整条链直接崩（牌距 4px 时 13 张牌 = 52 张）。
    牌距和牌厚是同量级的量（对家 22/27、上下家 17~21/19~21），
    所以先用 [0.4, 2.2]×牌厚 把离谱的清掉，再聚类。

    另外（2026-12-13）：**牌距不能小到让"连块"变成 16 张牌以上**。
    压缩截图里牌缝会被抹平，自相关/缝隙间距全失效，候选就会掉到很小的值
    （实测 270px 的连块被判成 pitch=14 → 19.3 张 → 整帧不可用）。
    手牌最多 14 张，用这条硬约束能把它挡掉。
    """
    ratio = {"top": 0.80, "left": 0.95, "right": 1.00}.get(seat, 1.0)
    fallback = 1.0
    if not cands:
        return fallback, "fallback(=1.0)"

    # 独立摸牌自己的宽度 = 一张牌，这是**最干净**的牌距来源：不依赖牌缝、
    # 不依赖张数、也不受透视影响（摸牌就摆在要判的那个位置上）。样本够就直接用。
    if tails:
        tw = np.array([w for w, _ in tails if 0.55 <= w <= 2.0])
        if tw.size >= 5:
            return float(np.median(tw)), f"tail-width(n={tw.size})"

    # 次优先：连块长度必须是牌距的整数倍（上下家牌缝看不见时唯一可靠的来源）
    got = _pitch_from_integrality(blens or [], thick)
    if got is not None and got[1] <= 0.10:
        return got[0], f"integrality(res={got[1]:.3f})"

    med_bl = float(np.median(blens)) if blens else 0.0
    good = sorted(c for c in cands if 0.55 <= c <= 2.0)
    if med_bl > 0.8:
        good = [c for c in good if med_bl / c <= 15.5] or good
    if not good:
        return fallback, "fallback(no candidate)"

    clusters: list[list[float]] = [[good[0]]]
    for c in good[1:]:
        if c <= clusters[-1][-1] * 1.18:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    clusters.sort(key=len, reverse=True)
    best = clusters[0]
    return float(np.median(best)), f"cluster({len(best)}/{len(good)} est)"


def calibrate(masks, seat: str, *, max_frames: int = 240,
              pitch: float | None = None,
              vertical: bool | None = None,
              tail_hint: tuple[float, float] | None = None) -> SeatGeom:
    """标定一个座位：牌行方向、牌厚、牌距、摸牌在哪一头。

    只吃前 `max_frames` 帧（40fps 下 6 秒）：再往后副露会改掉连块长度，
    长度差就读不出牌距了。

    `vertical` / `tail_hint` 只给"已经校正成标准横排的输入"（QuadRow）用。
    """
    ux, uy = fit_axis(masks, seat, vertical=vertical, tail_hint=tail_hint)
    geom0 = SeatGeom(seat=seat, ux=ux, uy=uy, pitch=20.0, thick=20.0, tail_side=0)
    step = max(1, len(masks) // max_frames) if len(masks) > max_frames else 1
    thicks, blens, tails, periods = [], [], [], []
    for i in range(0, len(masks), step):
        p = profile(masks[i], geom0)
        th = thickness(p)
        if th <= 0:
            continue
        thicks.append(th)
        # 粗牌距只用来把牌缝并成组；牌厚在正交方向，跟牌距比例各座不同，粗一点无所谓
        gs = groups_of(p, th, seam_px=max(2.0, 0.22 * th))
        if not gs:
            continue
        blk = max(gs, key=lambda g: g[1] - g[0])
        bl = tile_units(p, blk[0], blk[1])
        if bl > 8:
            blens.append(bl)
        # 自相关只在连块这一段上算，别把旁边的 UI/副露也算进去
        pad = int(0.6 * max(6.0, 0.45 * th))
        seg = p[max(0, blk[0] - pad): min(len(p), blk[1] + pad)]
        per = period_of(seg)
        if per is not None:
            periods.append(per)
        sp = seam_pitch(p, blk[0], blk[1])
        if sp is not None:
            periods.append(sp)          # 直接量缝隙间距，跟自相关互为交叉验证
        bc = 0.5 * (blk[0] + blk[1])
        for g in gs:
            if g is blk:
                continue
            w = float(g[1] - g[0])
            gc = 0.5 * (g[0] + g[1])
            gap = abs(gc - bc) - 0.5 * bl - 0.5 * w
            if 0.5 * th < w < 2.2 * th and 0.1 * th < gap < 3.0 * th:
                tails.append((w, gc - bc))     # 正 = 摸牌在正端

    th_med = float(np.median(thicks)) if thicks else 20.0

    # **优先级 1：稳定状态之间的跨度差**。这是唯一不受"常数偏移"污染的量，
    # 上下家牌缝看不见时全靠它（见 _pitch_from_gaps 的注释）。
    runs = _stable_runs(blens, tol=0.12)      # τ 单位：0.12 张牌
    gaps = [b - a for a, b in zip(runs, runs[1:])]
    got_gap = _pitch_from_gaps(gaps, 0.55, 1.75)

    cands = _pitch_candidates(blens, tails, th_med, seat)
    for per in periods:
        # 自相关/缝隙间距是**像素**，现在整条链都在牌单位 τ 上，要除以牌厚换算
        cands.extend([per / th_med] * 3)
    if pitch is not None:
        p_med, src = float(pitch), "given"
    elif got_gap is not None and got_gap[1] <= 0.12:
        p_med, src = got_gap[0], f"gap-diff(res={got_gap[1]:.3f}, n={len(gaps)})"
    elif got_gap is not None and got_gap[1] <= 0.22:
        # **优先级最高**：跨度差是唯一不受常数偏移污染的量（见 _pitch_from_gaps）
        p_med, src = got_gap[0], f"gap-diff(res={got_gap[1]:.3f}, n={len(gaps)})"
    else:
        p_med, src = _pitch_estimate(cands, th_med, seat, blens, tails)
    # τ 里"一张牌"的长度各座位不同（对家 0.97、上家 1.34——侧家牌在 v 方向被压扁），
    # 所以只做合理性夹取，别硬拉回 1：夹的是"牌距不可能小于 0.9 张或大于 1.5 张"。
    if not src.startswith("given"):
        p_clip = float(np.clip(p_med, 0.90, 1.50))
        if abs(p_clip - p_med) > 0.03:
            src = f"{src}→clip({p_med:.2f})"
        p_med = p_clip

    side = 0
    if tails:
        off = float(np.median([o for _, o in tails]))
        side = 1 if off > 0 else -1      # 正 = 摸牌在正端
    return SeatGeom(seat=seat, ux=ux, uy=uy, pitch=p_med, thick=th_med,
                    tail_side=side, source=src)


# --------------------------------------------------------------------------- #
# 逐帧特征
# --------------------------------------------------------------------------- #
@dataclass
class FrameState:
    """一帧的结构观测。"""

    i: int = -1
    t: float = 0.0
    ok: bool = False              # 这一帧读到了可信的手牌行
    blen: float = 0.0             # 连块长度（像素）
    n_block: float = 0.0          # 连块张数（锚定量化后）
    block_lo: int = 0
    block_hi: int = 0
    tail: bool = False            # 摸牌是否独立摆着
    tail_gap: float = 0.0         # 缝宽（像素）
    tail_len: float = 0.0         # 摸牌沿轴的宽度（像素）
    tail_side: bool = False       # 摸牌是侧放的（立直后）
    settled: bool = False         # 这一帧是不是"安定形态"（实心连块，没在动画里）
    h_lo: float = 0.0             # 连块两端各自的**牌厚**（局部比例尺，用于把 px 位移换成"几张牌"）
    h_hi: float = 0.0
    n_groups: int = 0
    groups: tuple = ()
    prof: object = None          # 原始占用曲线（画面差分的依据）；None=不可用

    @property
    def n_total(self) -> int:
        """总共几张（连块 + 独立摸牌）。"""
        return int(round(self.n_block)) + (1 if self.tail else 0)

    def __str__(self) -> str:
        if not self.ok:
            return f"#{self.i:05d} 不可用"
        tl = ""
        if self.tail:
            tl = (f" 摸牌(gap={self.tail_gap:.0f} w={self.tail_len:.0f}"
                  f"{' 侧放' if self.tail_side else ''})")
        return (f"#{self.i:05d} t={self.t:7.3f} n={self.n_block:5.2f} "
                f"[{self.block_lo},{self.block_hi}]{tl}")


def read(mask: np.ndarray, geom: SeatGeom, *, i: int = -1, t: float = 0.0,
         near: float | None = None, prefer_end: str | None = None) -> FrameState:
    """一帧 → FrameState（纯结构，不含时序判断）。

    `near` 是上一帧连块的中心；给了就在"长度够长的组"里挑离它最近的当连块，
    这样手牌旁边若混进一块副露的牌背（暗杠会有），不会把连块认错。
    """
    p = profile(mask, geom)
    th = thickness(p)
    if th <= 0:
        return FrameState(i=i, t=t)
    # 牌缝合并用"像素尺度"（≈0.22×牌厚）；长度一律用**牌单位 τ**，见下面的 tile_units。
    seam_px = max(2.0, 0.22 * th)
    gs = groups_of(p, th, seam_px)
    if not gs:
        return FrameState(i=i, t=t)

    # **按"牌厚"把副露的牌组剔掉**：杠/副露的牌背比手牌小、在占用曲线上明显更薄。
    # 实测对家两杠之后：手牌组 median 高度 56px，杠的组只有 8~9px —— 但全局
    # thickness() 是中位数 → 被薄组拉到 9px → τ=Σ1/h 爆成 63 → n_raw=42 → ok=False
    # （这就是"之前对家准、现在不行"的原因：那局他两杠，杠把厚度基准拉下来了）。
    if len(gs) > 1:
        hs = []
        for a, b in gs:
            seg = p[a:b]
            seg = seg[seg > 0]
            hs.append(float(np.median(seg)) if seg.size else 0.0)
        hmax = max(hs)
        if hmax > 0:
            keep = [g for g, h in zip(gs, hs) if h >= 0.5 * hmax]
            if keep and len(keep) < len(gs):
                gs = keep
                merged = np.concatenate([p[a:b] for a, b in gs])
                merged = merged[merged > 0]
                if merged.size:
                    th = float(np.median(merged))

    # --- 1) 摸牌候选：只看**标定那一侧最外面的组**（摸牌永远在手牌行的远端） ---
    tail = None
    sides = [geom.tail_side] if geom.tail_side else [-1, 1]
    best_gap = None
    for side in sides:
        if len(gs) < 2:
            break
        outer, rest = (gs[0], gs[1:]) if side < 0 else (gs[-1], gs[:-1])
        gap_px = float(rest[0][0] - outer[1]) if side < 0 else float(outer[0] - rest[-1][1])
        if gap_px < TAIL_GAP_MIN * th:
            continue
        wf = tile_units(p, outer[0], outer[1]) / geom.pitch
        if TAIL_W[0] <= wf <= TAIL_W[1]:
            wide = False
        elif TAIL_W_SIDE[0] <= wf <= TAIL_W_SIDE[1]:
            wide = True
        else:
            continue
        if best_gap is None or gap_px > best_gap:
            best_gap = gap_px
            tail = (outer, gap_px / th, tile_units(p, outer[0], outer[1]), wide, side)
    if tail is not None:
        gs_body = [g for g in gs if g is not tail[0]]
    else:
        gs_body = gs

    # --- 2) 连块 = **手牌端的那一段连续牌背**（不是所有组的外包跨度） ---
    # 用户给的这条是关键：侧家的副露、牌河、UI 碎片都会落在同一行的**另一端**，
    # 取"外包跨度"就会把它们算进手牌长度（实测下家后 88 秒长度恒定在 7~9 张，
    # 因为那一端不断有碎片冒出来）。所以只认**靠手牌那一端**的连续段。
    prefer = prefer_end
    if prefer is not None:
        # 优先只要"≥2 张"的组（侧家连成一片的手牌，碎片都在 1 张以下）；
        # 但如果整行都是分立的单张（对家的牌背面是一张张分开的 13 个组），
        # 那就都收下 —— 否则对家会被筛没（实测打牌数从 15 掉到 7）。
        _big = [g for g in gs_body if tile_units(p, g[0], g[1]) >= 1.5]
        cand = _big if _big else [g for g in gs_body
                                  if tile_units(p, g[0], g[1]) >= 0.55]
        if not cand:
            cand = gs_body
        cand = sorted(cand, key=lambda g: g[0])
        pick = cand[0] if prefer == "lo" else cand[-1]
        # 从这一端往内**顺次把相邻的牌组并进来**：间隙小于 1.2 个牌距的算同一手牌
        # （对家的牌是一张张分开的 13 个组，必须并；副露/碎片之间隔得远，并到那里就停）。
        px_pitch = max(6.0, geom.pitch * (geom.thick or 1.0))
        lo, hi = pick
        if prefer == "lo":
            for g in cand[cand.index(pick) + 1:]:
                if g[0] - hi <= 0.60 * px_pitch:
                    hi = max(hi, g[1])
                else:
                    break
        else:
            for g in reversed(cand[:cand.index(pick)]):
                if lo - g[1] <= 0.60 * px_pitch:
                    lo = min(lo, g[0])
                else:
                    break
        # 并出来还不够"一只手"（少于 2.5 张牌）→ 这一端抓到的多半是碎片，
        # 继续把相邻的组并进来（忽略间隙），直到够大。对家的牌是一张张分立的，
        # 这一步正好把 13 张拼回来。
        if tile_units(p, lo, hi) < 2.5:
            rest = ([g for g in cand[cand.index(pick) + 1:]] if prefer == "lo"
                    else [g for g in reversed(cand[:cand.index(pick)])])
            for g in rest:
                lo, hi = min(lo, g[0]), max(hi, g[1])
                if tile_units(p, lo, hi) >= 2.5:
                    break
    else:
        # 旧行为：外包跨度。手切时那张牌从中间被抽走，块会短暂裂成两段，
        # 外包跨度不会被"裂开"带偏（这是当初改成外包的原因）。
        lo = min(g[0] for g in gs_body)
        hi = max(g[1] for g in gs_body)
    bl = tile_units(p, lo, hi)          # ← 牌单位（透视已除掉）
    n_raw = bl / geom.pitch
    if not (BLOCK_N[0] <= n_raw <= BLOCK_N[1]):
        return FrameState(i=i, t=t, n_groups=len(gs), groups=tuple(gs))

    st = FrameState(i=i, t=t, ok=True, blen=bl, n_block=n_raw,
                    block_lo=lo, block_hi=hi,
                    n_groups=len(gs), groups=tuple(gs_body), prof=p)
    if tail is not None:
        st.tail, st.tail_gap, st.tail_len, st.tail_side = True, tail[1], tail[2], tail[3]

    # --- 3) 「安定了没有」：真手牌是一块实心的（+ 可选的一张小摸牌），
    #        中间不该有洞。动画期间牌在飞、在重排，块会被切开——
    #        这种帧拿来看物证可以，拿它定状态会把锚点带偏。
    hole = 0.0
    for a, b in zip(gs_body, gs_body[1:]):
        hole = max(hole, float(b[0] - a[1]))
    if prefer_end is not None:
        # 已经按"手牌端那一段"取块了：这一块就是一个**连续的组**，没有洞。
        # 不能再要求"整行只有 ≤2 组"——侧家每多一副露就多一组，
        # 用旧判据的话他家一鸣牌之后所有帧都算"不安定"，后面整段事件全丢
        # （实测下家在第 3 副露之后 88 秒一条事件都没有）。
        st.settled = True
    else:
        st.settled = (hole < SETTLE_HOLE * max(3.0, th)) and len(gs) <= 2
    # 两端各自的牌厚（局部比例尺）：端点位移 ÷ 它 = 位移了"几张牌"。
    # 取端点内侧 6px 的中位厚度，避开边缘的抗锯齿。
    def _edge_h(idx0: int, idx1: int) -> float:
        seg = p[max(0, idx0):max(1, idx1)]
        seg = seg[seg > 0]
        return float(np.median(seg)) if seg.size else float(th)
    if st.block_hi - st.block_lo > 12:
        st.h_lo = _edge_h(st.block_lo, st.block_lo + 8)
        st.h_hi = _edge_h(st.block_hi - 8, st.block_hi)
    else:
        st.h_lo = st.h_hi = float(th)
    return st

# --------------------------------------------------------------------------- #
# 锚定量化：把"连块长度"翻译成"张数"，不让 pitch 误差跨整数抖动
# --------------------------------------------------------------------------- #
class Quantizer:
    """长度(px) → 张数，锚点只在稳定时更新。

    为什么不用 round(长度/pitch)：pitch 只要偏 2%，13 张就会算成 13.5 →
    round 成 14，之后 k-base 全是错的（这就是上一版 120 秒只吐出 4 个事件的原因）。
    这里把 (锚点长度, 锚点张数) 一起记住，每帧只算相对偏移，误差不累积。
    """

    def __init__(self, pitch: float, n0: int = 13, stable: int = ANCHOR_STABLE):
        self.pitch = pitch
        self.anchor_len: float | None = None
        self.anchor_n = n0
        self.stable = stable
        self._cnt = 0
        self._last = None
        self._buf: list[float] = []

    def push(self, blen: float) -> float:
        tol = 0.12 * self.pitch
        if self._last is not None and abs(blen - self._last) <= tol:
            self._cnt += 1
        else:
            self._cnt = 1
        self._last = blen
        self._buf.append(blen)
        if len(self._buf) > 2 * self.stable:
            self._buf.pop(0)

        if self._cnt >= self.stable and len(self._buf) >= self.stable:
            med = float(np.median(self._buf[-self.stable:]))
            if self.anchor_len is None:
                self.anchor_len, self.anchor_n = med, 13
            else:
                k = int(round((med - self.anchor_len) / self.pitch))
                if k != 0:
                    self.anchor_len = med
                    self.anchor_n = max(0, self.anchor_n + k)
                else:
                    self.anchor_len = med        # 同张数，长度微调（抖动/透视）
        if self.anchor_len is None:
            return blen / self.pitch
        return self.anchor_n + (blen - self.anchor_len) / self.pitch


def scan(masks, geom: SeatGeom, ts=None) -> list[FrameState]:
    """掩码序列 → FrameState 序列（逐帧 O(1)）。

    **手牌端**先定一次（见 `_hand_end`），之后每帧只认那一端的连续牌背 ——
    侧家的副露/牌河/UI 碎片都在另一端，混进来会让手牌长度看起来恒定不变
    （实测下家后 88 秒一条数据都不动，就是被那一端的碎片顶住了）。
    """
    # 对家不用 prefer="lo"：试过，它的牌是一张张分立的方块，按"手牌端最外那一组"
    # 取块时宽度会在 69~595px 之间乱跳（who_drew 从 6 掉到 1）。
    # 对家靠上面那条"按牌厚剔掉副露组"就够了：手牌厚 56px、杠的组只有 8~9px，
    # 剔完之后剩下的就是"最右边那一段连续的牌背"+摸到的那张。
    prefer = {"top": "lo", "left": "lo", "right": "hi"}.get(geom.seat)
    q = Quantizer(geom.pitch)
    out: list[FrameState] = []
    near = None
    for i, m in enumerate(masks):
        t = float(ts[i]) if ts is not None else float(i)
        st = read(m, geom, i=i, t=t, near=near, prefer_end=prefer)
        if st.ok:
            st.n_block = q.push(st.blen)
            near = 0.5 * (st.block_lo + st.block_hi)
        out.append(st)
    return out


def _hand_end(masks, geom: SeatGeom, probe_n: int = 40) -> str | None:
    """判断手牌落在牌行的哪一端（"lo" / "hi"），给 `read(prefer_end=...)` 用。

    手牌是**一直在的那一段**，副露/牌河/碎片是后加的，而且都在同一行的另一端。
    所以取开头若干帧里最长那段的中心在哪一侧，就认为手牌在那侧（开头还没副露，
    最长的那段必然是手牌）。
    """
    votes = {"lo": 0, "hi": 0}
    step = max(1, len(masks) // max(1, probe_n))
    for k in range(0, min(len(masks), probe_n * step), step):
        p = profile(masks[k], geom)
        th = thickness(p)
        if th <= 0:
            continue
        gs = groups_of(p, th, max(2.0, 0.22 * th))
        if not gs:
            continue
        blk = max(gs, key=lambda g: g[1] - g[0])
        mid = 0.5 * (blk[0] + blk[1])
        span = [st for st in (min(g[0] for g in gs), max(g[1] for g in gs))]
        centre = 0.5 * (span[0] + span[1])
        votes["lo" if mid < centre else "hi"] += 1
    if votes["lo"] == votes["hi"]:
        return None
    return "lo" if votes["lo"] > votes["hi"] else "hi"


# --------------------------------------------------------------------------- #
# 时序：平台 → 事件
# --------------------------------------------------------------------------- #
@dataclass
class Plateau:
    """一段稳定的手牌状态。"""

    i0: int
    i1: int
    n_block: float
    tail: bool
    t0: float = 0.0
    t1: float = 0.0

    @property
    def key(self) -> tuple[int, bool]:
        return (int(round(self.n_block)), self.tail)

    @property
    def n_total(self) -> int:
        return int(round(self.n_block)) + (1 if self.tail else 0)

    def __str__(self) -> str:
        return (f"#{self.i0}-{self.i1} t={self.t0:6.2f} n={int(round(self.n_block))}"
                f"{'+摸' if self.tail else ''}")


@dataclass
class Event:
    """一手事件。kind = init / draw / discard / meld / resync / merge。"""

    kind: str
    i: int
    t: float
    seat: str
    tsumogiri: bool | None = None
    n_before: int = 0
    n_after: int = 0
    conf: float = 0.0
    evidence: str = ""
    merged_frames: int = 0
    tail_frames: int = 0
    tail_seen: bool = False
    retreat: float | None = None      # 连块靠摸牌那端缩了几个牌距（手切的直接物证）
    far_shift: float | None = None    # 另一端位移（应该 ≈0）

    def __str__(self) -> str:
        if self.kind == "discard":
            what = ("摸切" if self.tsumogiri else
                    ("手切" if self.tsumogiri is False else "未知"))
            return (f"  t={self.t:7.3f}s  {what}  {self.n_before}→{self.n_after}张 "
                    f"conf={self.conf:.2f}  [{self.evidence}]")
        if self.kind == "meld":
            return (f"  t={self.t:7.3f}s  副露  {self.n_before}→{self.n_after}张 "
                    f"conf={self.conf:.2f}  [{self.evidence}]")
        if self.kind == "draw":
            return (f"  t={self.t:7.3f}s  摸牌  →{self.n_after}张 conf={self.conf:.2f} "
                    f"[{self.evidence}]")
        return f"  t={self.t:7.3f}s  {self.kind}  {self.n_before}→{self.n_after}张 [{self.evidence}]"


#: 判定一个打牌要看多长的窗口（秒）。实测并块动画 ~0.37s，40fps ≈ 15 帧，
#: 窗口给到 0.7s 前 + 0.3s 后，足够把"先并块再抽牌"完整框进来。
VOTE_BEFORE = 0.70
VOTE_AFTER = 0.30

#: "连块涨了一格"至少要保持多久才算**真的并块**（秒）。
#:
#: 这条阈值是整个判定的命门，实测（docs/ANIM.md + 本次 120 秒回放）：
#:   · 摸切：摸牌会先**贴一下**连块（缝 12→0）再飞走，这个贴一下只有 **1~2 帧**；
#:   · 手切：摸牌是**真的并进**连块，然后才从中间抽走一张，整段 **10~16 帧**。
#: 两者差一个数量级。阈值为 0.12s（40fps 下 5 帧）：短接触不算并块，长并块才算。
MERGE_MIN_SEC = 0.12

#: **摸牌 → 打牌**的时间差（秒）判摸切/手切。这条是给侧家准备的，因为它
#: **只依赖时间、不依赖几何**：侧家的摸牌永远紧贴连块，端点位移对摸切和手切
#: 一模一样（都是远端 -1 张），几何上根本分不开。
#: 实测 2026-12-13（一局 150s，三家同时录）：
#:   摸切 0.61 0.61 0.62 0.63 0.64 0.64 0.65 0.71   ← 一簇，8 次
#:   手切 0.93 0.94 0.98 1.02 1.06 1.06 1.21 1.21 1.22 1.24   ← 另一簇，10 次
#: 和那局的真值（上家 18 打牌 / 手切 10）**完全对上**。取两簇中点 0.82s。
TSUMO_LAG_MAX = 0.82

#: 没有帧率信息时的兜底帧数。
MERGE_MIN_FRAMES = 4


def plateaus_of(states: list[FrameState], *, min_len: int = MIN_PLATEAU,
                tol: float = PLATEAU_TOL) -> list[Plateau]:
    """FrameState 序列 → 平台列表。

    平台内用**浮点张数 + 容差**归并（不再按整张牌取整）：侧家的 τ 跨度是
    13.5 / 12.0 / 10.0 / 8.5 这种**半张牌粒度**的数列，按整数归并会把
    13.5 和 12.0 挤成相邻的两档，再一取整就成了"少 2 张"→ 误判副露。
    """
    raw: list[Plateau] = []
    cur: Plateau | None = None
    vals: list[float] = []
    for st in states:
        if not st.ok or not st.settled:
            continue
        if (cur is not None and st.tail == cur.tail
                and abs(st.n_block - float(np.median(vals))) <= tol):
            vals.append(st.n_block)
            cur.i1 = st.i
            cur.t1 = st.t
            cur.n_block = float(np.median(vals))
            continue
        if cur is not None:
            raw.append(cur)
        cur = Plateau(i0=st.i, i1=st.i, n_block=st.n_block, tail=st.tail,
                      t0=st.t, t1=st.t)
        vals = [st.n_block]
    if cur is not None:
        raw.append(cur)

    keep = [p for p in raw if (p.i1 - p.i0 + 1) >= min_len] or raw
    out = [keep[0]]
    for p in keep[1:]:
        if p.tail == out[-1].tail and abs(p.n_block - out[-1].n_block) <= tol:
            out[-1].i1 = p.i1
            out[-1].t1 = p.t1
        else:
            out.append(p)
    return out


def prune_outliers(ps: list[Plateau], *, min_dur: float = 0.55) -> list[Plateau]:
    """扔掉"不可能的张数跳变"造成的假平台。

    手牌总张数一帧之间只可能：摸牌 +1、打牌 -1、副露 -2/-3/-4、换局重置。
    实测动画期间（尤其副露重排）会出现"13 → 1 → 10"这种 1 帧到几十帧的
    假平台——只要它很短且和前后都对不上，就不是真状态。
    """
    if len(ps) < 3:
        return ps
    out = [ps[0]]
    for p in ps[1:]:
        d = p.n_total - out[-1].n_total
        dur = p.t1 - p.t0
        if abs(d) >= 5 and dur < min_dur:
            continue
        out.append(p)
    return out


def events_of(states: list[FrameState], seat: str = "?",
              geom: SeatGeom | None = None,
              meld_times: list[float] | None = None) -> list[Event]:
    """平台序列 → 事件序列。

    判据（每条都对应一处实测，见 docs/archive/OPP_HANDOFF.md / docs/archive/OPP_TSUMOGIRI.md）：

      · 摸牌   n → n+1（可能是独立摸牌，也可能"一出现就贴着连块"）
      · 摸切   n+1(独立摸牌) → n，**连块长度中间一次都没变**
      · 手切   n+1(独立摸牌) → n+1(并块) → n，**并块这一步被抓到了**
               或者 n → n+1(并块) → n（摸牌一出现就贴着，说明它先并了）
      · 副露   n → n-2/-3/-4，此后那一手必然手切
               （鸣牌后没有摸牌，几何上什么都不变——P1 硬先验）

    **轮次交替校验**是这里最关键的防抖：同一个人的事件流必须是
    摸牌 → 打牌 → 摸牌 → 打牌……（副露另算）。所以任何"连着两个打牌"或
    "连着两个摸牌"都不可能是真的——那一定是动画期间读出来的假平台。
    规则：假平台都很短（实测 0.03~0.2s，真状态 ≥0.5s），短的那个丢掉，
    `last` 不前进，于是下一个平台是相对**上一个真状态**做差。
    """
    ps = prune_outliers(plateaus_of(states))
    # 真状态都活得够久（实测 ≥0.5s），短于 MIN_STATE_SEC 的一律是动画里的中间态：
    # 直接丢掉，别让它产出事件。实测上家 150 秒有 114 个平台，其中大半是 0.02~0.06s 的碎片，
    # 不清掉就会吐出一堆假副露。
    if len(ps) > 3:
        long_ps = [p for p in ps if (p.t1 - p.t0) >= MIN_STATE_SEC]
        if len(long_ps) >= 3:
            ps = long_ps
    ev: list[Event] = []
    if not ps:
        return ev
    by_i = {st.i: st for st in states if st.ok}

    def merge_frames(i0: int, i1: int, base_n: int) -> int:
        """[i0,i1] 里"连块比 base 长、且没有独立摸牌"的帧数 = 并块帧数。"""
        c = 0
        for i in range(i0, i1 + 1):
            st = by_i.get(i)
            if st is not None and round(st.n_block) >= base_n + 1 and not st.tail:
                c += 1
        return c

    last = ps[0]
    ev.append(Event("init", last.i0, last.t0, seat, None, last.n_total, last.n_total,
                    1.0, str(last)))
    expect = "draw"          # 初始状态当作"手牌已就位、等摸牌"
    #: 张数自检改成**相对**的：手牌只会在副露时减少，而一副露固定少 3 张，
    #: 所以所有"静止态（没有独立摸牌）的张数"必须落在同一个"3 为步长"的格子上。
    #: 这条不需要知道绝对张数（录像常常从一局中间开始录，绝对张数无从得知），
    #: 但能直接量出 τ 标定准不准：残差小 = 标定对。
    rest = [p.n_block for p in ps if not p.tail]
    # 用 75 分位而不是 max：单个动画里的假平台（比如 τ=17）会把格子整体带偏
    n_max = float(np.percentile(rest, 75)) if rest else last.n_block
    melds = 0
    legal_ok = legal_bad = 0
    #: **每个座位"一张牌"是多少**（和 n_block 同单位）。对家是 1.00，但侧家不是：
    #: 侧家摸到的那张牌是**隔一个间距**摆在这一端的（下家在上端、上家在下端），
    #: 所以"摸牌/摸切"在跨度上是 1.3~1.5 而不是 1.0，硬按 ±1 判会把大量事件吞掉
    #: （实测下家 7 次 vs 真值 14 次）。这里直接从平台差分里把这个步长量出来。
    diffs = [abs(b.n_block - a.n_block) for a, b in zip(ps, ps[1:])
             if abs(b.n_block - a.n_block) > 0.35]
    step = 1.0
    if len(diffs) >= 4:
        small = [x for x in diffs if x <= 2.6]
        if small:
            step = float(np.clip(np.percentile(small, 25), 0.80, 2.20))
    for cur in ps[1:]:
        af = last.n_block + (step if last.tail else 0.0)
        bf = cur.n_block + (step if cur.tail else 0.0)
        d_f = (bf - af) / step
        d = int(round(d_f))
        a, b = last.n_total, cur.n_total
        dur = cur.t1 - cur.t0
        if meld_times:
            # 副露次数按"时刻表"里已发生的个数数（比直接读计数序列稳）
            kk = sum(1 for t_m in meld_times if t_m <= cur.t0 + 0.3)
            n_expect = 13.0 - 3.0 * kk
            legal = abs((bf - (1.0 if cur.tail else 0.0)) - n_expect) <= 1.2
        else:
            gap_rest = n_max - cur.n_block       # 相对"最大静止态"少了多少张
            legal = (not cur.tail) and abs(gap_rest - 3.0 * round(gap_rest / 3.0)) <= 0.45
        if abs(d_f - d) > 0.5:
            # 张数差不是整数（τ 的量化误差）→ 这一跳不可信，只当状态改写
            d = 0 if dur < 0.5 else d
        if legal:
            legal_ok += 1
        else:
            legal_bad += 1
        gap = cur.i0 - last.i1 - 1
        if gap > MAX_TRANS:
            ev.append(Event("resync", cur.i0, cur.t0, seat, None, a, b, 0.2,
                            f"中间 {gap} 帧不可用（遮挡/动画）"))
            last, expect = cur, "draw"
            continue

        if d == 0:
            # 张数不变但摸牌状态变了：
            if last.tail and not cur.tail:
                ev.append(Event("merge", cur.i0, cur.t0, seat, None, a, b, 0.9,
                                f"摸牌并块 {int(last.n_block)}→{int(cur.n_block)}"))
            elif not last.tail and cur.tail:
                ev.append(Event("unmerge", cur.i0, cur.t0, seat, None, a, b, 0.3,
                                "摸牌又独立了"))
            last = cur
            continue

        if abs(d) >= 5:
            if dur < 0.55:
                continue                      # 动画碎屑，丢掉，last 不动
            ev.append(Event("resync", cur.i0, cur.t0, seat, None, a, b, 0.2,
                            f"看不懂的跳变 {a}→{b}"))
            last, expect = cur, "draw"
            continue

        if d == 1:
            if expect == "draw":
                ev.append(Event("draw", cur.i0, cur.t0, seat, None, a, b,
                                1.0 if cur.tail else 0.8,
                                "独立摸牌" if cur.tail else "摸牌直接贴着连块"))
                last, expect = cur, "discard"
            elif dur < 0.30:
                continue                      # 连着两个摸牌 → 假平台
            else:
                ev.append(Event("resync", cur.i0, cur.t0, seat, None, a, b, 0.3,
                                f"本该打牌却又摸牌 {a}→{b}"))
                last, expect = cur, "discard"
            continue

        if d == -1:
            if expect != "discard":
                # 没先摸牌就直接少一张：正常情况下不可能（鸣牌后那张已经由 P1 补过），
                # 实测都是副露/打牌动画里读出来的假平台。短的直接吸收，长的只改写状态。
                if dur < 0.50:
                    continue
                ev.append(Event("rebase", cur.i0, cur.t0, seat, None, a, b, 0.3,
                                f"没先摸牌就少一张（{a}→{b}），当状态改写"))
                last, expect = cur, "draw"
                continue
            mf = merge_frames(last.i1 + 1, cur.i0, int(round(last.n_block)))
            if mf > 0:
                ev.append(Event("discard", cur.i0, cur.t0, seat, False, a, b,
                                min(0.99, 0.78 + 0.02 * mf),
                                f"并块 {mf} 帧后抽牌 → 手切",
                                merged_frames=mf, tail_seen=last.tail))
            elif last.tail and not cur.tail:
                ev.append(Event("discard", cur.i0, cur.t0, seat, True, a, b, 0.97,
                                "独立摸牌直接飞走、连块没变 → 摸切",
                                tail_seen=True))
            else:
                ev.append(Event("discard", cur.i0, cur.t0, seat, False, a, b, 0.55,
                                "没看到摸牌、从连块抽走 → 手切（低置信）"))
            last, expect = cur, "draw"
            continue

        # d in (-2, -3, -4)：副露（连块一次少一大截）。
        # |d| == 3 说明"鸣牌 + 紧跟着的那张打牌"被并成了一次跳变——鸣牌后必打一张，
        # 且必然是手切（没摸牌），所以这里直接把那张补出来（P1 硬先验）。
        if d > 0:
            ev.append(Event("rebase", cur.i0, cur.t0, seat, None, a, b, 0.3,
                            f"连块跳 +{d} 张（换局/杠后补牌/动画）"))
            last, expect = cur, "draw"
            continue
        # ---- d ≤ -2：可能是副露，也可能只是动画 ----
        # 用副露模块给的**时刻表**确认：±0.6s 内它也没记到副露 → 不是副露，只当状态改写。
        # 用"时刻"而不是"张数"，是因为它的计数在实时流上会飘（见 meld_change_times）。
        if meld_times:
            if not any(abs(t_m - cur.t0) <= 0.6 for t_m in meld_times):
                ev.append(Event("rebase", cur.i0, cur.t0, seat, None, a, b, 0.3,
                                f"连块少 {-d} 张，副露模块附近没记录 → 当状态改写"))
                last, expect = cur, "draw"
                continue
        ev.append(Event("meld", cur.i0, cur.t0, seat, None, a, b,
                        0.92, f"连块一次性少 {-d} 张"))
        melds += 1
        if d <= -3:
            ev.append(Event("discard", cur.i0, cur.t0, seat, False, a, b, 0.93,
                            "副露紧接的那张打牌 → 手切（P1 硬先验）"))
            last, expect = cur, "draw"
        else:
            last, expect = cur, "discard"

    # 张数合法性小结（"能不能跑"和"对不对"是两件事，这里给后者一个数）
    tot = legal_ok + legal_bad
    ev.append(Event("check", ps[-1].i1, ps[-1].t1, seat, None, 0, 0,
                    (legal_ok / tot) if tot else 0.0,
                    f"张数自检（相对）：最大静止态 {n_max:.1f} 张；"
                    f"平台 {tot} 个里 {legal_ok} 个落在 3 张的格子上"
                    f"（{100.0 * legal_ok / tot if tot else 0:.0f}%）；"
                    f"副露跳变 {melds} 次"))
    return vote_discards(states, ev, geom)


def _end_medians(states: list[FrameState], t0: float, t1: float):
    """一段时间内"安定帧"的连块两端位置中位数（绝对索引，跨帧可比）。"""
    rows = [st for st in states if st.ok and st.settled and t0 <= st.t <= t1]
    if len(rows) < 2:
        return None
    return (float(np.median([st.block_lo for st in rows])),
            float(np.median([st.block_hi for st in rows])),
            sum(1 for st in rows if st.tail))


def draw_discard_lags(states: list[FrameState], pitch_px: float,
                      *, min_dur: float = 0.15) -> list[tuple[float, float]]:
    """稳定段序列 → **(打牌时刻, 摸牌→打牌间隔)** 列表。

    必须基于**稳定段**而不是"事件平台"：事件那边为了防抖会丢掉短平台，
    时间戳跟着漂，测出来的间隔就变成 1.8~2.6 秒（把两段动画算进去了）。
    稳定段是原始的时间线，实测同一局给出的间隔是清晰的两簇：
        摸切 0.61 0.61 0.62 0.63 0.64 0.64 0.65 0.71
        手切 0.93 0.94 0.98 1.02 1.06 1.06 1.21 1.21 1.22 1.24
    """
    runs: list[list[float]] = []
    for s in states:
        if not s.ok or not s.settled:
            continue
        n = abs(s.block_hi - s.block_lo) / max(pitch_px, 1.0)
        if runs and abs(runs[-1][1] - n) <= 0.35:
            runs[-1][2] = s.t
        else:
            runs.append([s.t, n, s.t])
    runs = [r for r in runs if r[2] - r[0] >= min_dur]
    out: list[tuple[float, float]] = []
    for a, b in zip(runs, runs[1:]):
        dn = b[1] - a[1]
        if -2.2 < dn < -0.55:                  # 少一张 = 打牌
            out.append((b[0], b[0] - a[0]))
    return out


def vote_discards(states: list[FrameState], ev: list[Event],
                  geom: SeatGeom | None = None) -> list[Event]:
    """对每个打牌事件，用**打牌前后一段窗口**投票定摸切/手切。

    两条独立物证，谁在场都算数：

    **A. 连块靠摸牌那一端退了一格**（2026-12-13 实拍新发现，最可靠）
       摸切 = 那张独立摸牌自己飞走，**连块两端一动不动**：
             实测 `[3759,4057] → [3759,4057]`（13 张变 13 张，位置不变）。
       手切 = 打的是手里的牌，摸到的那张**原地不动**、连块靠它那一端缩一格：
             实测 `[3759,4057] → [3783,4057]`（298px → 274px，正好一个牌距）。
       这一条不依赖"摸牌先并块"这个假设——实测有些桌子根本不并块。

    **B. 并块**（连块涨到 n_before 并稳住 ≥ MERGE_MIN_SEC）
       那是"摸牌先并进连块再抽牌"的动画形态，看到就是手切。

    两条都没有 → 保留平台给的结论，置信度压到 0.5，交给核对图。
    """
    ok = [st for st in states if st.ok]
    dt = 1.0 / 40.0
    if len(ok) > 20:
        deltas = np.diff([st.t for st in ok[: 400]])
        deltas = deltas[deltas > 0]
        if deltas.size:
            dt = float(np.median(deltas))
    up_min = max(MERGE_MIN_FRAMES, int(round(MERGE_MIN_SEC / max(1e-3, dt)))) if dt > 0 else 4
    # 端点位移是**像素**，要除的是"一张牌多少像素"。
    # τ 单位下 geom.pitch = 每张牌的 τ，乘上牌厚就还原成像素（τ 的定义使然）。
    if geom is None:
        pitch = 20.0
    else:
        pitch = max(6.0, geom.pitch * (geom.thick or 1.0))
    tail_high = (geom.tail_side >= 0) if geom is not None else True
    #: **哪一端是"摸牌端"：让数据自己说。** 全程位置方差大的那一端就是它 ——
    #: 实测对家/上家/下家都是 hi 端（lo 端的 std 只有 0~10px，hi 端 70~85px）。
    #: 有了这个就不用再靠 TAIL_AT 猜，也不会因为猜错而把摸切判成手切。
    ok_all = [st for st in states if st.ok]
    if len(ok_all) > 50:
        v_lo = float(np.std([st.block_lo for st in ok_all]))
        v_hi = float(np.std([st.block_hi for st in ok_all]))
        tail_high = v_hi >= v_lo

    for e in ev:
        if e.kind != "discard":
            continue
        win = [st for st in ok if e.t - VOTE_BEFORE <= st.t <= e.t + VOTE_AFTER]
        if not win:
            continue
        up = sum(1 for st in win if (not st.tail) and round(st.n_block) >= e.n_before)
        tf = sum(1 for st in win if st.tail)
        e.merged_frames, e.tail_frames = up, tf

        # --- A. 端点位移 ---
        pre = _end_medians(ok, e.t - 0.50, e.t - 0.08)
        post = _end_medians(ok, e.t + 0.12, e.t + 0.60)
        near_shift = far_shift = None
        if pre and post:
            if tail_high:
                near_shift = (pre[1] - post[1]) / pitch    # 靠摸牌那端（应 ≈0）
                far_shift = (post[0] - pre[0]) / pitch     # 远离摸牌那端（手切 = +1）
            else:
                near_shift = (post[0] - pre[0]) / pitch
                far_shift = (pre[1] - post[1]) / pitch
        e.retreat = near_shift
        e.far_shift = far_shift

        # --- **A′. 摸牌端动没动**（这是用户给的、也是最本质的一条判据）--------
        # 摸切 = 那张分离的摸牌自己飞走 → **摸牌端的位置明显变了**；
        # 手切 = 摸牌并进连块、从块里抽走一张 → **摸牌端的位置不变**。
        # 注意这跟"远离摸牌那端缩一格"是同一条事实的两种表述：
        # 侧家的摸牌永远在摸牌端晃（幅度≈1.4 张），而手牌那端（块内缘）根本不参与。
        if near_shift is not None:
            if near_shift >= 0.55:
                e.tsumogiri = True
                e.conf = min(0.99, 0.86 + 0.03 * min(3.0, near_shift))
                e.evidence = (f"摸牌端动了 {near_shift:+.2f} 张（分离的摸牌飞走）"
                              f"→ 摸切")
                continue
            if abs(near_shift) <= 0.40:
                e.tsumogiri = False
                e.conf = min(0.99, 0.84)
                e.evidence = (f"摸牌端没动（{near_shift:+.2f} 张，摸牌并进连块了）"
                              f"→ 手切")
                continue

        if far_shift is not None and far_shift >= 0.5 and abs(near_shift) <= 0.45:
            e.tsumogiri = False
            e.conf = min(0.99, 0.82 + 0.05 * min(2.5, far_shift - 0.5))
            e.evidence = (f"远离摸牌那端缩了 {far_shift:.2f} 牌距、靠摸牌那端动 "
                          f"{near_shift:+.2f} → 打的是手里的牌 → 手切")
        elif far_shift is not None and abs(far_shift) <= 0.35 and abs(near_shift) <= 0.35 \
                and tf >= 2:
            e.tsumogiri = True
            e.conf = 0.96
            e.evidence = (f"独立摸牌 {tf} 帧、连块两端都没动"
                          f"（远 {far_shift:+.2f} / 近 {near_shift:+.2f} 牌距）→ 摸切")
        elif up >= up_min:
            e.tsumogiri = False
            e.conf = min(0.99, 0.72 + 0.02 * up)
            e.evidence = (f"连块涨到 {e.n_before} 张并稳住 {up} 帧"
                          f"（{up*dt*1000:.0f}ms）再回落 → 手切")
        else:
            e.conf = min(e.conf, 0.5)
            e.evidence += (f"（证据不足：摸牌{tf}帧 / 涨格{up}帧 / 远端"
                           f"{'—' if far_shift is None else f'{far_shift:+.2f}'}）")

    # ---- 最后一票：**摸牌→打牌的间隔**。这条只依赖时间，不看几何，
    # 是侧家唯一能把摸切和手切分开的证据（侧家的摸牌永远紧贴连块）。
    # 摸切 ≈ 0.6s（就是一个出牌动画的时长），手切 ≥0.9s（要选牌）。
    # 间隔从**稳定段时间线**上量（见 draw_discard_lags 的注释），再按时间最近匹配。
    pitch_px = 40.0
    if geom is not None:
        pitch_px = max(6.0, geom.pitch * (geom.thick or 1.0))
    lags = draw_discard_lags(states, pitch_px)
    if lags:
        for e in ev:
            if e.kind != "discard":
                continue
            near = min(lags, key=lambda it: abs(it[0] - e.t))
            if abs(near[0] - e.t) > 0.45:
                continue
            lag = near[1]
            if not (0.25 <= lag <= 3.0):
                continue
            e.tsumogiri = bool(lag <= TSUMO_LAG_MAX)
            e.conf = max(e.conf, 0.90)
            e.evidence = (f"摸牌→打牌间隔 {lag:.2f}s"
                          f"（≤{TSUMO_LAG_MAX:.2f}s 判摸切，否则手切）→ "
                          f"{'摸切' if e.tsumogiri else '手切'}；原判据：{e.evidence}")
    return ev


# --------------------------------------------------------------------------- #
# 牌河对齐：用牌河"多了一张"来给打牌时刻盖章
# --------------------------------------------------------------------------- #
def river_events(counts, ts, *, min_frac: float = 0.55) -> list[tuple[float, int]]:
    """牌河米白像素数序列 → [(时刻, 增量)]，每个元素是"又落了一张牌"。

    为什么要这一步：手牌那边只能告诉你"少了一张"，**什么时候少**最好由牌河说，
    因为牌河的像素数是单调的、不受手牌动画影响。
    两路对得上（时间差 < 0.4s）才把事件写进最终事件流，这是最省事的自检。
    """
    c = np.asarray(counts, dtype=np.float64)
    if c.size < 3:
        return []
    d = np.diff(c)
    pos = d[d > 0]
    if pos.size == 0:
        return []
    unit = float(np.median(pos))       # 一张牌大约多少米白像素
    if unit <= 1:
        return []
    out = []
    for i, v in enumerate(d):
        if v >= min_frac * unit:
            out.append((float(ts[i + 1]), int(round(v / unit))))
    return out


def align_river(ev: list[Event], riv: list[tuple[float, int]], *, tol: float = 0.40):
    """把手牌事件流和牌河事件流对上，返回 (匹配表, 统计)。

    匹配表每行：手牌事件的时刻、牌河最近的增量时刻、时间差。
    统计里 matched/unmatched 就是这一段的**准确率下限**——
    手牌判"少一张"但牌河没动，或者牌河动了手牌没动，都说明有一边错了。
    """
    rows = []
    used = set()
    for e in ev:
        if e.kind != "discard":
            continue
        best, bd = None, None
        for j, (t, n) in enumerate(riv):
            if j in used:
                continue
            d = abs(t - e.t)
            if bd is None or d < bd:
                best, bd = j, d
        if best is not None and bd <= tol:
            used.add(best)
            rows.append((e, riv[best][0], bd, True))
        else:
            rows.append((e, None, None, False))
    stat = {
        "discard": sum(1 for r in rows),
        "matched": sum(1 for r in rows if r[3]),
        "river_total": len(riv),
        "river_matched": len(used),
        "river_extra": len(riv) - len(used),
    }
    return rows, stat


def summary(states: list[FrameState], seat: str = "?",
            geom: SeatGeom | None = None) -> dict:
    """验收统计。"""
    ev = events_of(states, seat, geom)
    d = {"draw": 0, "discard": 0, "meld": 0, "resync": 0, "merge": 0,
         "tsumogiri": 0, "tedashi": 0, "unknown": 0, "events": ev}
    for e in ev:
        if e.kind in d:
            d[e.kind] += 1
        if e.kind == "discard":
            if e.tsumogiri is True:
                d["tsumogiri"] += 1
            elif e.tsumogiri is False:
                d["tedashi"] += 1
            else:
                d["unknown"] += 1
    return d


# --------------------------------------------------------------------------- #
# 图文核对
# --------------------------------------------------------------------------- #
def render_review(masks, states: list[FrameState], ev: Event, path: Path, *,
                  geom: SeatGeom | None = None, win: int = 8, scale: int = 2) -> None:
    """一个事件出一张核对图：事件前后的连续帧竖着拼，标注每帧的张数与缝。

    人眼核对应该一眼看出"摸牌有没有先并块"——这正是判据本身。
    """
    from PIL import Image, ImageDraw, ImageFont

    idx = [i for i, st in enumerate(states) if st.ok]
    if not idx:
        return
    i_ev = min(max(ev.i, idx[0]), idx[-1])
    before = [i for i in idx if i < i_ev][-win:]
    after = [i for i in idx if i >= i_ev][:win]
    picks = before + after
    if not picks:
        return

    # 裁切用**图像坐标**而不是 s 坐标：轴可能反号（对家的轴指向 −x），
    # 拿 s 当列号会左右反过来，人眼核对时容易看错"摸牌在哪一头"。
    lo_s = min(states[i].block_lo for i in picks) - 0.8 * (geom.pitch if geom else 20)
    hi_s = max(states[i].block_hi for i in picks) + 2.0 * (geom.pitch if geom else 20)
    x0 = y0 = 10 ** 9
    x1 = y1 = -1
    for i in picks:
        m = np.asarray(masks[i]) > 127
        yy, xx = np.nonzero(m)
        if xx.size == 0:
            continue
        s = xx.astype(np.float32) * geom.ux + yy.astype(np.float32) * geom.uy
        s = np.floor(s) + S_OFFSET    # 和 profile() 同源（带绝对原点），才能跟 block_lo/hi 比
        keep = (s >= lo_s) & (s <= hi_s)
        if not keep.any():
            continue
        x0, x1 = min(x0, int(xx[keep].min())), max(x1, int(xx[keep].max()))
        y0, y1 = min(y0, int(yy[keep].min())), max(y1, int(yy[keep].max()))
    if x1 < 0:
        return
    pad = 6
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)

    imgs = []
    for i in picks:
        m = np.asarray(masks[i])
        if geom is not None and abs(geom.uy) > abs(geom.ux):
            m = m.T
            m = m[max(0, y0 - pad): y1 + pad, max(0, x0 - pad): x1 + pad]
        else:
            m = m[max(0, y0 - pad): y1 + pad, max(0, x0 - pad): x1 + pad]
        imgs.append((i, m))

    cw = max(m.shape[1] for _, m in imgs) * scale
    ch = max(m.shape[0] for _, m in imgs) * scale
    head = 26
    row_head = 16
    canvas = np.zeros((head + len(imgs) * (ch + row_head), cw, 3), np.uint8)
    canvas[:] = (14, 14, 18)
    y = head
    for i, m in imgs:
        rgb = np.stack([m] * 3, axis=2) if m.ndim == 2 else m
        im = Image.fromarray(rgb.astype(np.uint8)).resize(
            (m.shape[1] * scale, m.shape[0] * scale), Image.NEAREST)
        if i == i_ev:
            im = Image.blend(im, Image.new("RGB", im.size, (60, 0, 0)), 0.30)
        canvas[y:y + im.height, 0:im.width] = np.asarray(im)
        y += im.height + row_head

    pic = Image.fromarray(canvas)
    dr = ImageDraw.Draw(pic)
    font = None
    for cand in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "C:/Windows/Fonts/simsun.ttc", "consola.ttf"):
        try:
            font = ImageFont.truetype(cand, 13)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    verdict = ""
    if ev.kind == "discard":
        verdict = "摸切" if ev.tsumogiri else ("手切" if ev.tsumogiri is False else "未知")
    dr.text((3, 2), f"{ev.seat} t={ev.t:.2f}s {ev.kind} {verdict} conf={ev.conf:.2f}",
            fill=(255, 235, 150), font=font)
    dr.text((3, 14), ev.evidence[:120], fill=(150, 220, 255), font=font)
    y = head
    for i, m in imgs:
        st = states[i]
        tag = (f"#{i} n={st.n_block:.1f}{' +摸' if st.tail else ''}"
               f"{' gap=%.0f' % st.tail_gap if st.tail else ''}")
        dr.text((3, y + m.shape[0] * scale), tag, fill=(180, 255, 180), font=font)
        y += m.shape[0] * scale + row_head
    path.parent.mkdir(parents=True, exist_ok=True)
    pic.save(path)


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #
def synth_from_profile(prof: np.ndarray) -> np.ndarray:
    """一维占用曲线 → 等价的 2-D 掩码（只用于复用 read() 和出核对图）。

    每列有 prof[u] 个置位像素，那么沿"另一条轴"求和的结果和原曲线**完全一致**，
    所以 read() 拿到的信息一点没少。索引映射的成本也省了。

    支持 (W,) 和 (N,W) 两种输入（probe 里是按 chunk 存的）。
    """
    p = np.asarray(prof, dtype=np.int16)
    squeeze = p.ndim == 1
    if squeeze:
        p = p[None, :]
    h = max(1, int(p.max()) if p.size else 1)
    yy = np.arange(h, dtype=np.int16)[:, None]
    m = (yy < p[:, None, :]).astype(np.uint8) * 255
    return m[0] if squeeze else m


def load_dir(d: Path, seat: str) -> tuple[list[np.ndarray], list[float], bool]:
    """读一个 probe 目录 → (掩码帧列表, 时间轴, 是不是校正后的标准横排)。

    三种格式都认（按优先级）：
      · `prof_<seat>`  —— 新的首选：沿牌行的一维占用曲线（**不做重采样**，缝不会丢）
      · `hand_<seat>`  —— 四边形校正后的 2-D 标准横排掩码
      · `<seat>`       —— 老的矩形裁剪掩码
    """
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    masks, ts, canon = [], [], False
    for f in files:
        z = np.load(f)
        pk, hk = f"prof_{seat}", f"hand_{seat}"
        ek = f"pext_{seat}"
        if pk in z:
            # 有 extent 就用 extent（更接近"牌有多高"），否则退回像素计数
            src = z[ek] if ek in z else z[pk]
            masks.append(synth_from_profile(src))
            canon = True
        elif hk in z:
            masks.append(z[hk])
            canon = True
        elif seat in z:
            masks.append(z[seat])
        else:
            return [], [], False
        ts.extend(float(x) for x in z["t"])
    if not masks:
        return [], [], False
    if not canon:
        return list(np.concatenate(masks)), ts, canon
    # prof_* 合成出来的 2-D 掩码高度 = 该 chunk 里曲线的最大值，各段可能不同，
    # 补齐到统一高度再拼接（补的是空白，不影响沿轴求和的结果）。
    hmax = max(m.shape[-2] for m in masks)
    padded = []
    for m in masks:
        if m.shape[-2] < hmax:
            m = np.pad(m, ((0, 0), (0, hmax - m.shape[-2]), (0, 0)))
        padded.append(m)
    out_masks = list(np.concatenate(padded))
    # **切掉副露那一段**（用 mboxu_<seat>）。必须在拆成"每帧 (h,W)"之后做：
    # 上面 masks[] 里装的是**整个 chunk** 的 (n,h,W)，在那儿切会切到高度轴、
    # 把整块清零（实测整帧清零）。
    mu = load_mboxu(d, seat)
    # 默认关：实测对家的副露(杠)和手牌在 u 上是**重叠**的（不同 v、同一段 u），
    # 按 u 区间切会把手牌的左 3 张也切掉 → 谁摸 从 8 掉到 1、判定反而更差。
    # 要切只能按 (u,v) 矩形切，或者限制只在手牌那条 v 带里积分。
    if mu and os.environ.get("MAJS_MELD_CUT", "0") == "1":
        cut = 0
        for i in range(min(len(out_masks), len(mu))):
            u0, u1 = mu[i]
            if u1 - u0 >= 4:
                a = max(0, int(u0))
                b = min(out_masks[i].shape[-1], int(u1) + 1)
                if b > a:
                    out_masks[i][:, a:b] = 0
                    cut += 1
        if cut:
            print(f"  （{seat}: 按副露包围盒切掉了 {cut} 帧的副露段）")
    return out_masks, ts, canon


def load_mboxu(d: Path, seat: str) -> list[tuple[int, int]]:
    """每帧的副露 **u 区间**（没副露就是 (-1,-1)）。

    对家两副露（杠）之后，杠的 4 张和手牌在同一行，外包跨度会被撑爆 →
    ok=False（实测对家 100s 之后 6 手全没读数）。有了这个区间，
    `load_dir` 在合成 2-D 掩码之前把副露那一段的列清零，手牌段就回来了。
    """
    out: list[tuple[int, int]] = []
    for f in sorted(glob.glob(str(d / "zones_*.npz"))):
        z = np.load(f)
        k = f"mboxu_{seat}"
        if k not in z:
            return []
        a = z[k]
        if a.ndim == 1:
            out.append((int(a[0]), int(a[1])))
        else:
            out.extend((int(a[i][0]), int(a[i][1])) for i in range(len(a)))
    return out


def load_river(d: Path, seat: str) -> tuple[list[int], list[float]]:
    """读牌河计数（新版 probe 才有 river_<seat> 键；老数据返回空）。"""
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    counts, ts = [], []
    for f in files:
        z = np.load(f)
        key = f"river_{seat}"
        if key not in z:
            return [], []
        counts.extend(int(v) for v in z[key])
        ts.extend(float(x) for x in z["t"])
    return counts, ts


def load_melds(d: Path, seat: str) -> list[int]:
    """读每帧的**副露牌数**（新版 probe 才有 meld_<seat> 键；老数据返回 []）。

    这个数来自项目自己的副露模块（`extract.extract_melds(save=False)`），
    是"这家现在几副露"的**权威值**：手牌张数 = 13 − 3×副露数（杠另外 +1）。
    有了它，侧家就不需要靠几何去猜"这次少 2 张到底是不是副露"了。
    """
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    out: list[int] = []
    for f in files:
        z = np.load(f)
        key = f"meld_{seat}"
        if key not in z:
            return []
        out.extend(int(v) for v in z[key])
    return out


def meld_change_times(d: Path, seat: str, *, hold: float = 0.30) -> list[float]:
    """副露模块的计数序列 → **"副露变了"的时刻表**（不当作张数用）。

    为什么不用它的绝对值：实测这条序列在实时流上很脏——同一家会在 0/3/6/9/10
    之间来回跳，累计还能到 15~16 张（4 副露最多 12 张）。它本来是给**单张截图**
    设计的，帧间的牌在飞、在重排，静态副露框就会多抓几块。
    但"**副露那一刻**"这件事它给得准，所以这里只提取"计数变大"的时刻，
    再用 ±0.6s 的窗口去确认手牌那边的跳变——这才是这条信号能提供的价值。
    """
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    vals, ts = [], []
    for f in files:
        z = np.load(f)
        key = f"meld_{seat}"
        if key not in z:
            return []
        vals.extend(int(v) for v in z[key])
        ts.extend(float(x) for x in z["t"])
    if not vals:
        return []
    mono = np.maximum.accumulate(np.asarray(vals, dtype=float))
    cur, since, out = 0.0, ts[0], []
    for i, v in enumerate(mono):
        if v > cur + 0.5:
            if ts[i] - since >= hold:
                cur = v
                since = ts[i]
                out.append(float(ts[i]))
            continue
        since = ts[i]
    return out


def tau_between(prof: np.ndarray, a: int, b: int) -> float:
    """两个位置之间有多少**张牌**（τ 单位，和绝对张数无关）。

    这是"端点位移判据"的尺子：不管这手牌一共几张、牌在透视里多大，
    一个端点从 a 挪到 b，挪过的距离用 τ 量就是"挪了几张牌"。
    """
    lo, hi = (a, b) if a <= b else (b, a)
    return tile_units(prof, lo, hi)


def events_from_ends(states: list[FrameState], seat: str,
                     geom: SeatGeom, *,
                     meld_times: list[float] | None = None,
                     min_state: float = MIN_STATE_SEC) -> list[Event]:
    """**只用连块两端的位移**产事件（不依赖"这手牌有几张"）。

    为什么改成这样：侧家的张数最多只能量到 ±0.5 张（背面牌没有牌缝，
    只能靠牌厚积分），±1 和 ±2 分不开。但摸切/手切这件事**不需要知道张数**：

      · 摸切：独立摸牌那张自己飞走 —— **连块两端一动不动**
      · 手切：打的是手里的牌 —— **远离摸牌那一端缩进正好 1 张**（近端不动）
      · 摸牌：独立摸牌出现，或者近端多出 1 张
      · 副露：整排重排（两端都动、或位移 ≥ 1.8 张）

    端点位移用**局部的牌厚**换算成"几张牌"（`h_lo` / `h_hi` 是两端各自的牌厚），
    所以透视、牌大小、这家有几张牌都不影响 —— 这是它绕开"张数量不准"的原因。

    `meld_times`（副露模块给的"副露变了"的时刻表）只用来**确认**副露；
    没给就按几何出低置信度的副露。它不参与摸切/手切的判定。
    """
    ok = [st for st in states if st.ok and st.settled]
    if len(ok) < 10:
        return []
    near_high = (geom.tail_side >= 0)
    #: 每张牌在 u 方向占多少**像素**：用"连块跨度 / 这张数是几"直接量。
    #: 各座位差很多（实测对家 44px、上家 39px、下家 ~45px），而且和牌厚不是一个比例，
    #: 所以"动没动"的阈值必须用它，不能拿牌厚去顶（牌厚顶出来会把抖动当移动）。
    ratios = [(st.block_hi - st.block_lo) / st.n_block
              for st in ok if st.n_block > 3]
    pitch_px = float(np.median(ratios)) if ratios else 20.0
    MOVED = 0.45 * pitch_px      # 挪过半张牌才算"动了"
    STILL = 0.25 * pitch_px      # 小于四分之一张牌算"没动"

    plats: list[dict] = []
    for st in ok:
        near = st.block_hi if near_high else st.block_lo
        far = st.block_lo if near_high else st.block_hi
        h_near = st.h_hi if near_high else st.h_lo
        h_far = st.h_lo if near_high else st.h_hi
        if plats and plats[-1]["tail"] == st.tail and \
                abs(plats[-1]["near"] - near) <= 0.25 * max(1.0, h_near) and \
                abs(plats[-1]["far"] - far) <= 0.25 * max(1.0, h_far):
            plats[-1]["t1"] = st.t
            plats[-1]["n"] += 1
            continue
        plats.append({"t0": st.t, "t1": st.t, "near": near, "far": far,
                      "h_near": h_near, "h_far": h_far, "tail": st.tail, "n": 1})
    # 真状态都活得够久（实测 ≥0.5s），短的一律是动画中间态
    kept = [p for p in plats if (p["t1"] - p["t0"]) >= min_state]
    if len(kept) >= 2:
        plats = kept
    if len(plats) < 2:
        return []

    def idx_at(t: float) -> int:
        for k, st in enumerate(states):
            if st.t >= t:
                return k
        return len(states) - 1

    ev: list[Event] = [Event("init", 0, plats[0]["t0"], seat, None, 0, 0, 1.0,
                             f"起点：{'有' if plats[0]['tail'] else '无'}独立摸牌")]
    n_draw = n_disc = n_meld = n_rebase = 0
    for prev, cur in zip(plats, plats[1:]):
        h_far = 0.5 * (prev["h_far"] + cur["h_far"])
        h_near = 0.5 * (prev["h_near"] + cur["h_near"])
        # **只问"动没动"，不问"动了多少张"**。
        # 阈值取牌厚的 0.22 倍：各座位的"一张牌"在 u 上的长度不一样（侧家 52px、
        # 对家 44px），但牌厚是按同一把尺子量的，用相对量就不用换算成张数，
        # 也就绕开了"侧家张数量到 ±0.5 张"这个绕不过去的精度问题。
        moved_far = abs(cur["far"] - prev["far"]) > MOVED
        moved_near = abs(cur["near"] - prev["near"]) > MOVED
        d_far = (cur["far"] - prev["far"]) / max(h_far, 4.0)
        d_near = (cur["near"] - prev["near"]) / max(h_near, 4.0)
        ev_t = cur["t0"]
        i = idx_at(ev_t)
        tag = (f"远 {'动' if moved_far else '静'} {cur['far'] - prev['far']:+4d}px"
               f" / 近 {'动' if moved_near else '静'} {cur['near'] - prev['near']:+4d}px")

        if prev["tail"] and not cur["tail"]:
            if not moved_far and not moved_near:
                n_disc += 1
                ev.append(Event("discard", i, ev_t, seat, True, 0, 0, 0.95,
                                f"独立摸牌消失、连块两端都没动（{tag}）→ 摸切"))
            elif moved_far and not moved_near:
                n_disc += 1
                ev.append(Event("discard", i, ev_t, seat, False, 0, 0, 0.90,
                                f"远端动了、近端没动（{tag}）→ 手切"))
            else:
                n_rebase += 1
                ev.append(Event("rebase", i, ev_t, seat, None, 0, 0, 0.3,
                                f"两端都动/都不动，判不了（{tag}）"))
        elif not prev["tail"] and cur["tail"]:
            n_draw += 1
            ev.append(Event("draw", i, ev_t, seat, None, 0, 0, 0.9, "独立摸牌出现"))
        elif moved_far and not moved_near:
            n_disc += 1
            ev.append(Event("discard", i, ev_t, seat, False, 0, 0, 0.72,
                            f"没看到摸牌、远端动了（{tag}）→ 手切"))
        elif not moved_far and moved_near:
            n_draw += 1
            ev.append(Event("draw", i, ev_t, seat, None, 0, 0, 0.70,
                            f"近端动了、远端没动（{tag}）→ 摸牌（贴着）"))
        elif moved_far and moved_near:
            near_mod = None
            if meld_times:
                cand = [t_m for t_m in meld_times if abs(t_m - ev_t) <= 0.8]
                near_mod = min(cand, key=lambda t_m: abs(t_m - ev_t)) if cand else None
            src = (f"副露模块 {near_mod:.1f}s 也记录了" if near_mod is not None
                   else "副露模块附近没记录（低置信）")
            n_meld += 1
            ev.append(Event("meld", i, ev_t, seat, None, 0, 0,
                            0.85 if near_mod is not None else 0.55,
                            f"整排重排（{tag}）；{src}"))
        else:
            n_rebase += 1
            ev.append(Event("rebase", i, ev_t, seat, None, 0, 0, 0.3, tag))
    ev.append(Event("check", 0, plats[-1]["t1"], seat, None, 0, 0,
                    (n_disc / max(1, n_disc + n_rebase)),
                    f"端点判据小结：摸牌 {n_draw} 打牌 {n_disc} 副露 {n_meld} "
                    f"看不懂 {n_rebase}（{len(plats)} 个平台）"))
    return ev


def seams_of(gp: np.ndarray, pitch: float) -> list[float]:
    """灰度剖面 → **牌缝位置**（u 坐标）。数一数就知道这手牌几张。

    判据：牌缝是"比牌面明显暗、而且很窄"的坑。牌面亮度用 80 分位做基准、
    20 分位做谷底，阈值取 `基准 − 0.35×(基准−谷底)`——这样对浅缝（上家 −11%）
    和深缝（对家 −50%）用同一套参数就够。
    宽度超过 0.45 个牌距的坑不算缝（那是牌河/副露那种大块空白）。
    """
    p = np.asarray(gp, dtype=np.float64)
    nz = np.nonzero(p > 0)[0]
    if nz.size < 40 or pitch <= 4:
        return []
    lo, hi = int(nz.min()), int(nz.max())
    seg = p[lo:hi + 1]
    hiq = float(np.percentile(seg, 80))
    loq = float(np.percentile(seg, 20))
    if hiq - loq < 3.0:                 # 完全没有起伏 → 量不出来
        return []
    thr = hiq - 0.35 * (hiq - loq)
    below = seg < thr
    runs: list[tuple[int, int]] = []
    i = 0
    while i < below.size:
        if below[i]:
            j = i
            while j + 1 < below.size and below[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    centers = [lo + 0.5 * (a + b) for a, b in runs
               if (b - a) <= 0.45 * pitch]
    keep: list[float] = []
    for c in centers:
        if not keep or c - keep[-1] > 0.55 * pitch:
            keep.append(c)
    return keep


def count_from_seams(gp: np.ndarray, pitch: float) -> int | None:
    """张数 = **内部牌缝数 + 1**（两端的缝是牌行的外边缘，不算）。"""
    seams = seams_of(gp, pitch)
    if not seams:
        return None
    nz = np.nonzero(np.asarray(gp, dtype=np.float64) > 0)[0]
    lo, hi = int(nz.min()), int(nz.max())
    inner = [s for s in seams if lo + 0.35 * pitch < s < hi - 0.35 * pitch]
    return len(inner) + 1 if inner else None


def comb_count(marks, pitch: float, *, tol: float = 0.35) -> int | None:
    """一堆位置（白带中心/牌缝）→ 拟合成**等距梳子**后剩几条。

    为什么要拟合：白带里混着零星假带（桌面高光、边缘），直接数会多 1~3 条。
    真白带是等距的（间距=牌距），假带不在梳子上，会被自动丢掉。

    ⚠️ 返回的是**落在梳子上的标记个数**，不是"梳子被占了几格"——后者会因为
    两端的窗口边界把边缘那一条真带算丢（实测会少 1 条，13 变 12）。
    """
    ms = sorted(float(m) for m in marks)
    if len(ms) < 2 or pitch <= 5:
        return None
    best = 0
    for m0 in ms:
        phi = m0 % pitch
        hits = 0
        for m in ms:
            # m 到 phi+k·pitch 这张格子的最近距离
            d = abs((m - phi) / pitch - round((m - phi) / pitch)) * pitch
            if d <= tol * pitch:
                hits += 1
        best = max(best, hits)
    return best if best >= 2 else None


def count_by_comb(gp: np.ndarray, pitch: float,
                  lo: int | None = None, hi: int | None = None
                  ) -> tuple[int | None, float]:
    """把缝的位置**拟合成等距梳子**，返回 (张数, 拟合残差)。

    为什么不能直接数缝：实测会多出零星的假缝（对家 656 处多一个、下家前半段
    间距只有 27~33px 的双频），直接数会多 1~2 张。改成"找一条等距梳子"：
    枚举相位 φ，保留落在 φ+k·pitch 上（容差 0.35 个牌距）的缝，取覆盖最多那条；
    张数 = 梳子上被占住的格数 + 1。假缝因为不在梳子上会被自动丢掉。

    `lo/hi` 是**牌行**的范围（从占用曲线取的），必须给：灰度剖面在整个四边形里
    都非零（含桌布），拿它自己的非零范围当牌行会把两端的桌布也算进梳子。

    残差是这次测量的质量指标（<0.25 就可信）。
    """
    seams = seams_of(gp, pitch)
    if lo is None or hi is None:
        nz = np.nonzero(np.asarray(gp, dtype=np.float64) > 0)[0]
        if nz.size == 0:
            return None, 1.0
        lo, hi = int(nz.min()), int(nz.max())
    if len(seams) < 3 or pitch <= 5 or hi - lo < 2 * pitch:
        return None, 1.0
    tol = 0.35 * pitch
    lo2, hi2 = lo + 0.40 * pitch, hi - 0.40 * pitch
    if hi2 - lo2 < 0.8 * pitch:
        return None, 1.0
    best: tuple[int, float] | None = None
    for s0 in seams:
        phi = s0 % pitch
        hits, res = [], []
        k0 = int(np.floor((lo2 - phi) / pitch)) - 1
        k1 = int(np.ceil((hi2 - phi) / pitch)) + 1
        for k in range(k0, k1 + 1):
            pos = phi + k * pitch
            if not (lo2 <= pos <= hi2):
                continue
            d = min((abs(x - pos) for x in seams), default=9e9)
            if d <= tol:
                hits.append(pos)
                res.append(d / pitch)
        if len(hits) >= 2 and (best is None or len(hits) > best[0]):
            best = (len(hits), float(np.mean(res)))
    if best is None:
        return None, 1.0
    return best[0] + 1, best[1]


def _fundamental_period(p: np.ndarray, lo: int = 12, hi: int = 80) -> float | None:
    """灰度剖面的**基频**周期（自相关第一个足够高的峰）。

    不能直接用"最高峰"：实测上家的基频 38.7 会在 77.4（二次谐波）处冒出一个更高的峰，
    取最高峰就会把牌距算大一倍。所以取"第一个 ≥0.55×最高峰 的局部极大"。
    """
    q = np.asarray(p, dtype=np.float64)
    q = q - q.mean()
    n = q.size
    if n < 4 * lo:
        return None
    f = np.fft.rfft(q, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    seg = ac[lo:min(hi, n - 1)]
    if seg.size < 5:
        return None
    top = float(seg.max())
    if top < 0.10:
        return None
    for i in range(1, seg.size - 1):
        if seg[i] >= 0.55 * top and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            k = i + lo
            y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
            den = (y0 - 2 * y1 + y2)
            return float(k + (0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0))
    return None


def load_gray(d: Path, seat: str) -> list[np.ndarray]:
    """读每帧的**灰度剖面**（新版 probe 才有 gprof_<seat>；老数据返回 []）。"""
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    out: list[np.ndarray] = []
    for f in files:
        z = np.load(f)
        key = f"gprof_{seat}"
        if key not in z:
            return []
        out.extend(np.asarray(gp, dtype=np.float32) for gp in z[key])
    return out


def load_gray_pitch(d: Path, seat: str) -> float | None:
    """从灰度剖面量**牌距（像素）**：牌背皮肤的花纹沿牌行是周期性的，周期就是牌距。

    实测（`frame0.png`，三个座位）：对家 45.9、上家 38.7、下家 44.1 px，
    与真值（45.5 / 39 / ~45）差 1% 以内 —— 这是整条链里**最准**的一把尺子，
    因为它量的是画面纹理，不是掩码边缘。有了它，张数就是 `连块跨度 / 牌距`。
    """
    files = sorted(glob.glob(str(d / "zones_*.npz")))
    pers: list[float] = []
    for f in files:
        z = np.load(f)
        key = f"gprof_{seat}"
        if key not in z:
            continue
        for gp in z[key]:
            p = gp.astype(np.float32)
            if p.max() <= 0:
                continue
            detr = p - np.convolve(p, np.ones(31) / 31.0, mode="same")
            per = _fundamental_period(detr, lo=12, hi=80)
            if per is not None and 12.0 <= per <= 80.0:
                pers.append(per)
        break                       # 只在第一段里有
    if len(pers) < 3:
        return None
    return float(np.median(pers))


def export_csv(ev: list[Event], path: Path, seat: str) -> int:
    """事件表 → CSV（喂 mortal 的最终格式）。返回写了多少行。

    列：seat, t, kind, tsumogiri, conf, evidence
    `tsumogiri` 只对打牌事件有意义（1=摸切 0=手切 空=未定）。
    """
    import csv as _csv
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["seat", "t", "kind", "tsumogiri", "conf", "evidence"])
        for e in ev:
            if e.kind in ("init", "check"):
                continue
            tg = "" if e.tsumogiri is None else int(bool(e.tsumogiri))
            w.writerow([seat, f"{e.t:.3f}", e.kind, tg, f"{e.conf:.2f}", e.evidence])
            rows += 1
    return rows


def snap_to_lattice(states: list[FrameState], pitch_px: float) -> dict:
    """把每帧的张数**吸附到手牌张数的物理格子**上，返回统计信息。

    物理事实：静止的手牌只能是 13 − 3k 张（每副露少 3 张），摸牌态再 +1。
    所以张数不是连续量，而是这张格子上的离散点。跨度/牌距量出来总有 ±0.5 张的
    噪声（牌缝不可见、白边时有时无），但一旦知道"只能落在 13/10/7/4"，
    吸附一步就把噪声消掉了 —— 这比继续提高测量精度有效得多。

    实现：先用"静止态张数的 90 分位"当作 13 张定标（录像常从中局开始，绝对值不可信），
    再把每一帧吸附到最近的格点。
    """
    rest = []
    for st in states:
        if st.ok:
            r = abs(st.block_hi - st.block_lo) / max(pitch_px, 1.0)
            if r > 1.0:
                rest.append(r - (1.0 if st.tail else 0.0))
    if len(rest) < 20:
        return {}
    n13 = float(np.percentile(rest, 90))
    scale = n13 / 13.0 if n13 > 6.0 else 1.0
    snapped = 0
    for st in states:
        if not st.ok:
            continue
        r = (abs(st.block_hi - st.block_lo) / max(pitch_px, 1.0)) / scale
        r -= (1.0 if st.tail else 0.0)
        k = int(round((13.0 - r) / 3.0))
        k = max(0, min(4, k))
        st.n_block = float(13 - 3 * k)
        snapped += 1
    return {"n13_px": n13, "scale": scale, "frames": snapped,
            "k_max": max(0, min(4, int(round((13.0 - float(np.percentile(rest, 10)) / scale) / 3.0))))}


def events_lattice(states: list[FrameState], seat: str,
                   pitch_px: float, *, min_state: float = 0.30) -> list[Event]:
    """用**(静止张数, 有没有独立摸牌)** 这对状态产事件 —— 最省、最稳的一种写法。

    物理事实只有两条：
      · 静止的手牌只能是 13 − 3k 张（每副露少 3 张）；
      · 摸到的那张在本家之外单独占一格（`tail`）。

    所以状态只有 (13,0) (13,1) (10,0) (10,1) … 这么几个，
    事件也只有三种：
      (n,0) → (n,1)  摸牌
      (n,1) → (n,0)  打牌（摸切/手切另由"摸牌→打牌间隔"判）
      (13,0) → (10,0)  副露（少 3 张）
    不再去碰"跨度变化了 1.3 还是 1.5 张"这种被间距和噪声污染的量。
    """
    ok = [st for st in states if st.ok]
    if len(ok) < 20:
        return []
    rest = [abs(st.block_hi - st.block_lo) / max(pitch_px, 1.0) - (1.0 if st.tail else 0.0)
            for st in ok]
    n13 = float(np.percentile(rest, 90))
    scale = n13 / 13.0 if n13 > 6.0 else 1.0

    plats: list[dict] = []
    for st in ok:
        r = (abs(st.block_hi - st.block_lo) / max(pitch_px, 1.0)) / scale
        r -= (1.0 if st.tail else 0.0)
        k = max(0, min(4, int(round((13.0 - r) / 3.0))))
        key = (13 - 3 * k, bool(st.tail))
        if plats and plats[-1]["key"] == key:
            plats[-1]["t1"] = st.t
            plats[-1]["i1"] = st.i
            continue
        plats.append({"key": key, "t0": st.t, "t1": st.t, "i0": st.i, "i1": st.i})
    plats = [p for p in plats if (p["t1"] - p["t0"]) >= min_state]
    if len(plats) < 3:
        return []

    ev: list[Event] = [Event("init", plats[0]["i0"], plats[0]["t0"], seat, None, 0, 0, 1.0,
                             f"起点：{plats[0]['key'][0]} 张"
                             f"{'，有独立摸牌' if plats[0]['key'][1] else ''}")]
    n_draw = n_disc = n_meld = n_re = 0
    for prev, cur in zip(plats, plats[1:]):
        (n0, t0f), (n1, t1f) = prev["key"], cur["key"]
        ev_t, i = cur["t0"], cur["i0"]
        if not t0f and t1f:
            n_draw += 1
            ev.append(Event("draw", i, ev_t, seat, None, n0, n1, 0.92, "独立摸牌出现"))
        elif t0f and not t1f:
            if n1 == n0:
                n_disc += 1
                ev.append(Event("discard", i, ev_t, seat, False, n0, n1, 0.70,
                                "摸牌消失、手牌张数不变 → 打牌"))
            else:
                n_re += 1
                ev.append(Event("rebase", i, ev_t, seat, None, n0, n1, 0.3,
                                f"摸牌消失同时手牌 {n0}→{n1} 张"))
        elif n1 == n0 - 3:
            n_meld += 1
            ev.append(Event("meld", i, ev_t, seat, None, n0, n1, 0.92,
                            f"手牌 {n0}→{n1} 张（少 3 张）→ 副露"))
        elif n1 == n0:
            n_re += 1
            ev.append(Event("rebase", i, ev_t, seat, None, n0, n1, 0.2,
                            f"状态没变但时间断开了（{prev['t1']:.1f}→{ev_t:.1f}s）"))
        else:
            n_re += 1
            ev.append(Event("rebase", i, ev_t, seat, None, n0, n1, 0.3,
                            f"手牌 {n0}→{n1} 张"))
    ev.append(Event("check", 0, plats[-1]["t1"], seat, None, 0, 0,
                    n_disc / max(1, n_disc + n_re),
                    f"格子判据小结：摸牌 {n_draw} 打牌 {n_disc} 副露 {n_meld} "
                    f"看不懂 {n_re}（{len(plats)} 个平台，定标 {n13:.1f}px/13 张）"))
    return ev


def bench(masks, geom: SeatGeom, n: int = 500) -> float:
    import time

    n = min(n, len(masks))
    t0 = time.perf_counter()
    for i in range(n):
        read(masks[i], geom, i=i)
    return (time.perf_counter() - t0) / max(1, n) * 1000


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="别家摸切/手切判定")
    ap.add_argument("--dir", required=True, help="probe 目录（含 zones_*.npz）")
    ap.add_argument("--seat", default=None, choices=["top", "left", "right"])
    ap.add_argument("--pitch", type=float, default=None, help="强制牌距（调试用）")
    ap.add_argument("--review", default=None, help="核对图输出目录")
    ap.add_argument("--review-limit", type=int, default=0)
    ap.add_argument("--tail", type=float, default=None, help="只看某段时间（秒）内的事件")
    ap.add_argument("--trace", nargs=2, type=float, default=None,
                    metavar=("T0", "T1"), help="逐帧打印这段时间的原始特征（诊断用）")
    ap.add_argument("--plateaus", action="store_true", help="打印平台表（状态时间线）")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--river", action="store_true", help="打印牌河对齐的逐条明细")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--csv", default=None,
                    help="导出事件表 CSV（喂 mortal 的最终格式）；给目录则一座一个文件")
    args = ap.parse_args()

    seats = [args.seat] if args.seat else ["top", "left", "right"]
    for seat in seats:
        masks, ts, canon = load_dir(Path(args.dir), seat)
        if not masks:
            print(f"[x] {seat}: 没数据")
            continue
        if canon:
            # τ 单位的长度**已经**是"牌数 × 该座位的一张牌"了，所以牌距就是 1：
            # 各座位 τ 的绝对比例不同（对家 0.97 / 上家 1.34，侧家牌在 v 方向被压扁），
            # 但比例由锚定量化自己吸收（首帧按 13 张定锚，之后只算 Δ）。
            # 再去做"全局牌距估计"只会在侧家被透视带偏，反而更差。
            tpt = tau_per_tile(masks, seat)
            geom = calibrate(masks, seat, pitch=(tpt or 1.0),
                             vertical=False, tail_hint=(-1.0, 0.0))
        else:
            geom = calibrate(masks, seat, pitch=args.pitch)
        dur = max(1e-6, ts[-1] - ts[0])
        print(f"===== {seat}  {len(masks)} 帧  {len(masks)/dur:.1f}fps  {dur:.1f}s"
              f"  {'标准横排(四边形校正)' if canon else '矩形裁剪'} =====")
        print(f"  {geom}")
        if args.bench:
            print(f"  单帧 cost {bench(masks, geom):.3f} ms（半分辨率，纯结构）")

        states = scan(masks, geom, ts)
        # **绝对张数**：牌距用灰度纹理量（误差 <2%），张数 = 跨度 / 牌距 —— 一次除法。
        # 不用 τ 积分、不用梳子拟合、不用锚点，侧家也不会再有 ±0.5 张的噪声。
        ppitch = load_gray_pitch(Path(args.dir), seat) if canon else None
        if ppitch:
            for st in states:
                if st.ok:
                    span_u = abs((S_OFFSET - st.block_hi) - (S_OFFSET - st.block_lo))
                    st.n_block = span_u / ppitch
            print(f"  牌距（灰度纹理周期）{ppitch:.1f}px → 张数 = 跨度/牌距")
        bad = sum(1 for st in states if not st.ok)
        print(f"  可用帧 {len(states)-bad}/{len(states)}"
              f"（{100.0*(len(states)-bad)/max(1,len(states)):.1f}%）")

        if args.trace:
            t0, t1 = args.trace
            for st in states:
                if not st.ok or not (t0 <= st.t <= t1):
                    continue
                print(f"    {st}  n_tot={st.n_total} blen={st.blen:5.1f} "
                      f"组={st.n_groups} 安定={int(st.settled)} {st.groups}")

        ev = events_of(states, seat, geom, load_melds(Path(args.dir), seat) or None)
        if args.plateaus:
            for p in plateaus_of(states):
                print(f"    {p}  n_tot={p.n_total} 持续{p.t1-p.t0:6.2f}s")
        for e in ev:
            if args.tail is not None and e.t > args.tail:
                break
            if e.kind in ("merge", "unmerge", "init") and not args.verbose:
                continue
            print(str(e))
        s = summary(states, seat, geom)
        print(f"  合计：摸牌 {s['draw']}  打牌 {s['discard']}"
              f"（摸切 {s['tsumogiri']} / 手切 {s['tedashi']} / 未知 {s['unknown']}）"
              f"  副露 {s['meld']}  重同步 {s['resync']}")

        rc, rt = load_river(Path(args.dir), seat)
        if rc:
            riv = river_events(rc, rt)
            rows, stat = align_river(ev, riv)
            print(f"  牌河对齐：牌河有 {stat['river_total']} 张，手牌判 {stat['discard']} 次打牌，"
                  f"对上 {stat['matched']}；牌河多出 {stat['river_extra']}")
            if args.verbose:
                for e, t_r, d, ok in rows:
                    mark = "✓" if ok else "✗"
                    print(f"    {mark} 手牌 t={e.t:7.3f}  牌河 "
                          f"{'—' if t_r is None else f't={t_r:7.3f} Δ={d*1000:4.0f}ms'}")
        elif args.river:
            print("  （这段 probe 没有牌河计数，重录一次才有：python scripts/probe_opp.py）")

        if args.csv:
            base = Path(args.csv)
            target = base / f"{seat}.csv" if (base.suffix == "" ) else base
            if base.suffix == "":
                base.mkdir(parents=True, exist_ok=True)
            n_rows = export_csv(ev, target, seat)
            print(f"  事件表 → {target}（{n_rows} 行）")

        if args.review:
            out = Path(args.review)
            out.mkdir(parents=True, exist_ok=True)
            n = 0
            for e in ev:
                if e.kind != "discard":
                    continue
                if args.review_limit and n >= args.review_limit:
                    break
                render_review(masks, states, e, out / f"{seat}_{e.i:05d}.png", geom=geom)
                n += 1
            print(f"  核对图 {n} 张 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
