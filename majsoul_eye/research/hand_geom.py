"""hand_geom.py —— 手牌区几何：网格标定、逐帧观测、摸切/手切判定

这一层只回答三个问题，别的都不管：

    1. 我这张手牌**现在有几张**、**摸牌在不在**
    2. 这 13 个槽位里，**每个槽位画着什么**（不是"是什么牌"，只要指纹）
    3. 相邻两次观测之间，手牌**动了没有**、**动的是第几格**

第 3 条就是摸切/手切的判定。它之所以能在这里判死，是因为实测：

    · 摸切时雀魂**根本不重绘手牌行**，前后帧逐像素完全相同（差 = 0.00）
    · 手切时是「第 k 格被抽走，k+1..12 依次左移一格，摸到的那张补进第 12 格」
      实测 c0004：B[i] 与 A[i+1] 的残差 1.3~3.4，而同位置 B[i] 与 A[i] 差 40~65

所以这不是"识别"问题，是"两次观测的比对"问题。详见 docs/ANIM.md。

三条实测得来的坑（都踩过）
--------------------------
1. **连块宽度是常数**。13 张永远是 13×牌宽，打牌时不会涨到 14 张宽。
   所以"并块撑宽"那条判据不存在，别再用连块宽度判摸切。
2. **比对只能取牌面中段**。牌行上方 y 0..55（227 高条带内）有一条 UI 带
   （友人场里是 AI 提示横幅），每巡都在变；拿整块比会把它算成手切。
3. **网格左锚定**。手牌行的左端固定，副露多了从右边缩：
   13 张 243..1440、10 张 243..1163、7 张 243..886（1920 宽下）。
   所以槽位坐标可以直接用固定网格，不用每帧重测。

用法
----
    import hand_geom as HG

    grid = HG.DEFAULT_GRID                  # 先验网格
    # 或者量一次更准的：
    # grid = HG.measure_grid(frame) or HG.DEFAULT_GRID

    s1 = HG.read(frame_a, grid)             # 摸牌后、打牌前的稳定帧
    s2 = HG.read(frame_b, grid)             # 打牌后的稳定帧
    v  = HG.compare(s1, s2)
    print(v.tsumogiri, v.k, v.score)        # True/False, 打的是第几格, 置信度

单独验证：

    python hand_geom.py --clip probe/xxxx/clips/c0004.npz
    python hand_geom.py --clip probe/xxxx/clips/c0016.npz --verbose
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- #
# 实测常量（1920×1080 客户端，见 docs/ANIM.md）
# --------------------------------------------------------------------------- #
#: 手牌网格。全部归一化，换分辨率自动跟随——这是项目的第一条设计约束。
GRID_X0 = 243 / 1920        # 第 0 槽左边界
GRID_PITCH = 92.08 / 1920   # 牌宽
GRID_Y0 = 0.856             # 牌面中段（比对只用这一段）
GRID_Y1 = 0.974
N_SLOTS = 13

#: 摸牌独立张：实测 88~89px 宽，与连块间隔 32~33px，在右端。
DRAWN_GAP_MIN = 0.010       # 归一化，约 19px @1920（实测缝 32~33px）
DRAWN_W_MIN = 0.018
DRAWN_W_MAX = 0.075

#: 底图底部条带（找手牌行用）
BOTTOM_Y0 = 0.790

#: 判定阈值。实测摸切是精确的 0.00，手切是 13~130，中间是空的。
SAME_TOL = 1.0              # 单槽"没变"的上限
SHIFT_TOL = 5.0             # 单槽"这一格是左边那格挪过来的"的上限


@dataclass(frozen=True)
class Grid:
    """手牌槽位网格（归一化）。source 标明是实测还是先验。"""

    x0: float = GRID_X0
    pitch: float = GRID_PITCH
    y0: float = GRID_Y0
    y1: float = GRID_Y1
    n_slots: int = N_SLOTS
    source: str = "prior"

    def slots_px(self, width: int, *, inset: float = 0.06) -> list[tuple[int, int]]:
        """每个槽位的像素列区间 (left, right)，左右各内缩一点避开牌缝。"""
        p = self.pitch * width
        dx = max(2, int(p * inset))
        out = []
        for i in range(self.n_slots):
            left = int(round((self.x0 + i * self.pitch) * width)) + dx
            right = int(round((self.x0 + (i + 1) * self.pitch) * width)) - dx
            out.append((left, right))
        return out

    def rows_px(self, height: int) -> tuple[int, int]:
        return (int(round(self.y0 * height)), int(round(self.y1 * height)))

    def row_px(self, width: int) -> tuple[int, int]:
        """整排手牌的像素范围 (left, right)。"""
        left = int(round(self.x0 * width))
        return (left, int(round((self.x0 + self.n_slots * self.pitch) * width)))

    def drawn_px(self, width: int) -> tuple[int, int]:
        """摸牌独立位的搜索窗口（像素）。从连块右边界往右两个牌宽。"""
        _l, r = self.row_px(width)
        p = self.pitch * width
        return (r, int(round(r + 2.0 * p)))


#: 先验网格（1920×1080 实测标定，其他分辨率按比例缩放）。
DEFAULT_GRID = Grid()


# --------------------------------------------------------------------------- #
# 观测结果
# --------------------------------------------------------------------------- #
@dataclass
class HandState:
    """一帧手牌区的观测。"""

    n: int                      # 连块张数（不含摸牌）
    drawn: bool                 # 右端是否有独立的摸牌
    drawn_box: tuple[float, float] | None
    faces: np.ndarray           # (n_slots, F_H, F_W) uint8 —— 每槽的牌面中段
    occupancy: np.ndarray       # (n_slots,) float —— 每槽的牌面亮度
    strength: float             # 网格可信度 0..1
    source: str                 # 网格来源
    t: float = 0.0

    def __post_init__(self) -> None:
        pass


@dataclass
class Verdict:
    """两次观测的比对结论。"""

    tsumogiri: bool
    k: int | None               # 手切时打的是第几格；摸切为 None
    same: np.ndarray            # (13,) 每个槽位"原位未变"的程度
    shift: np.ndarray           # (13,) 每个槽位"是左边那格挪过来"的程度
    score: float                # 置信度 0..1
    resolved: bool = True       # False = 输入不可用，别信这个结论

    def __str__(self) -> str:
        if not self.resolved:
            return f"未知（输入不可用）  score={self.score:.2f}"
        head = "摸切" if self.tsumogiri else f"手切 第{self.k}格"
        mn = np.min(self.shift[self.shift >= 0]) if (self.shift >= 0).any() else -1
        return (f"{head}  score={self.score:.2f}  "
                f"max_same={self.same.max():.2f}  min_shift={mn:.2f}")


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def as_gray(frame: np.ndarray) -> np.ndarray:
    """任意帧 → (H, W) uint8 灰度。

    只取绿通道：实测这一项就把每帧 CPU 从 36fps 的瓶颈降到 60fps 以上，
    而且雀魂的米白牌面 / 深色桌布在绿通道上本来对比度就够（牌面 ~150，桌布 ~50）。
    """
    if frame.ndim == 2:
        return frame.astype(np.uint8, copy=False)
    return frame[:, :, 1].astype(np.uint8, copy=False)


def _runs(mask: np.ndarray, min_len: int = 3) -> list[tuple[int, int]]:
    """布尔序列里的连续 True 区间。"""
    if not mask.any():
        return []
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    idx = np.flatnonzero(np.diff(padded) != 0)
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def _felt_level(gray: np.ndarray, prof: np.ndarray) -> float:
    """桌布亮度基准：取"条带顶部几行"和"曲线 5% 分位"的较小值。

    取 min 是因为桌布一定比牌暗，任何一条偏高都只会让阈值虚高、把牌切碎。
    """
    h = gray.shape[0]
    top = float(np.median(gray[: max(4, h // 8)].astype(np.float32)))
    return min(top, float(np.percentile(prof, 5)))


# --------------------------------------------------------------------------- #
# 网格标定（慢：只在开局 / 状态可疑时调用）
# --------------------------------------------------------------------------- #
def measure_grid(frame: np.ndarray) -> Grid | None:
    """用项目自己的 detect.find_blocks 量一次手牌网格。

    为什么需要：先验网格是 1920×1080 标定的，但实测不同模式布局不同
    （牌谱回放手牌在 243..1440，友人场带副露时整排会挪位置、牌也变小）。
    量一次比信先验稳。

    做法：在底部条带里找所有牌块，取"高度相同且够高"的那一组（= 手牌行，
    它的牌高 142px；副露/UI 的块高只有 68~86px，天然被筛掉），
    然后拿它们的 x0 和相邻间距的中位数当网格。
    """
    from ..vision import detect

    gray = as_gray(frame)
    h, w = gray.shape
    y0 = int(round(BOTTOM_Y0 * h))
    strip = gray[y0:, :]

    from PIL import Image

    img = Image.fromarray(np.stack([strip] * 3, axis=2))
    boxes = detect.find_blocks(img, None, ref_width=w)
    if len(boxes) < 4:
        return None

    heights = sorted(b.height for b in boxes)
    med_h = heights[len(heights) // 2]
    row = [b for b in boxes if abs(b.height - med_h) <= 6 and b.height >= 60]
    if len(row) < 8:            # 手牌行至少 8 张，少于这个数说明抓到的是别的东西
        return None

    row.sort(key=lambda b: b.x0)
    xs = [b.x0 for b in row]
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    if not gaps:
        return None
    pitch = float(np.median(gaps))
    if not (0.02 * w < pitch < 0.09 * w):
        return None
    # 网格一致性：所有间距都应接近中位数（牌是等距排的）。
    # 不满足说明这一堆块里混进了别的东西（副露、UI），宁可不给网格。
    off = [g for g in gaps if abs(g - pitch) > 0.2 * pitch]
    if len(off) > max(1, len(gaps) // 4):
        return None

    # 牌面中段：牌块自身高度的中间 70%（避开桌布和牌上下的描边）
    top = row[0].y0 + y0 + int(med_h * 0.25)
    bottom = row[0].y0 + y0 + int(med_h * 0.80)
    return Grid(
        x0=xs[0] / w,
        pitch=pitch / w,
        y0=top / h,
        y1=bottom / h,
        n_slots=13,
        source="measured",
    )


def measure_grid_multi(frames, max_frames: int = 12) -> Grid | None:
    """多帧各量一次，取中位数。

    单帧量一次不稳：某帧最左那张牌被特效压暗时 find_blocks 会漏掉它，
    x0 就整体右移一格（实测 c0019 量成 0.1750，真值 0.1266）。
    多帧取中位数能把这种偶发漏检挡掉。
    """
    got = []
    for i in range(0, len(frames), max(1, len(frames) // max_frames)):
        g = measure_grid(frames[i])
        if g is not None:
            got.append(g)
        if len(got) >= max_frames:
            break
    if len(got) < 3:
        return None
    x0 = float(np.median([g.x0 for g in got]))
    pitch = float(np.median([g.pitch for g in got]))
    y0 = float(np.median([g.y0 for g in got]))
    y1 = float(np.median([g.y1 for g in got]))
    # 一致性：太多帧和共识差太远 → 不信
    close = sum(1 for g in got if abs(g.x0 - x0) < 0.005 and abs(g.pitch - pitch) < 0.002)
    if close < max(2, len(got) // 2):
        return None
    return Grid(x0=x0, pitch=pitch, y0=y0, y1=y1, n_slots=13, source=f"measured({close}/{len(got)})")


# --------------------------------------------------------------------------- #
# 每帧观测（快）
# --------------------------------------------------------------------------- #
def read(frame: np.ndarray, grid: Grid = DEFAULT_GRID, *, t: float = 0.0) -> HandState:
    """读一帧手牌区。不做任何识别，只做几何 + 指纹。"""
    gray = as_gray(frame)
    h, w = gray.shape
    y0, y1 = grid.rows_px(h)
    if y1 <= y0:
        return HandState(0, False, None, np.zeros((0, 1, 1), np.uint8),
                         np.zeros(grid.n_slots, np.float32), 0.0, grid.source, t)

    row_l, row_r = grid.row_px(w)
    prof = gray[y0:y1].astype(np.float32).mean(axis=0)

    # 桌布基准：取手牌行正上方那一带（y 0.79..牌面顶）在行范围内的中位亮度。
    # 再和曲线 5% 分位取小 —— 桌布一定比牌暗，取小只可能让阈值偏低、
    # 把牌判成整块，不会把牌切碎（切碎才是致命的）。
    above_top = int(round(0.79 * h))
    above = gray[above_top:y0, row_l:max(row_l + 1, row_r)]
    felt = float(np.median(above.astype(np.float32))) if above.size else float(np.percentile(prof, 5))
    felt = min(felt, float(np.percentile(prof[max(0, row_l):min(w, row_r)], 5)))
    tile = float(np.percentile(prof[max(0, row_l):min(w, row_r)], 90))
    if tile - felt < 20.0:
        # 桌布和牌差不多亮 → 这一帧大概不在牌局里（大厅/结算/被遮挡）
        return HandState(0, False, None, np.zeros((0, 1, 1), np.uint8),
                         np.zeros(grid.n_slots, np.float32), 0.0, grid.source, t)

    thr = felt + 0.45 * (tile - felt)

    # --- 每槽占用与指纹 ---
    slots = grid.slots_px(w)
    occ = np.zeros(grid.n_slots, np.float32)
    faces = []
    widths = [s[1] - s[0] for s in slots]
    fw = max(1, min(widths))
    for i, (left, right) in enumerate(slots):
        if right <= left:
            faces.append(np.zeros((max(1, y1 - y0), 1), np.uint8))
            continue
        patch = gray[y0:y1, left:right]
        occ[i] = float(patch.mean())
        faces.append(patch[:, :fw])

    on = occ > thr
    # 连续占用前缀 = 连块张数（左锚定，空槽只可能在右边）
    n = 0
    for v in on:
        if v:
            n += 1
        else:
            break

    # 网格自检：手牌左锚定，第 0 槽必然有牌。
    # 如果第 0 槽是空的、后面的槽却有牌，说明网格整体右移了（标定错了），
    # 这个观测不可信，直接判 0 分让上层走 measure_grid 重标。
    if n == 0 or (not on[0] and on.any()):
        return HandState(0, False, None, np.zeros((0, 1, 1), np.uint8),
                         occ, 0.0, grid.source + "/misaligned", t)

    # --- 右端摸牌独立张 ---
    dl, dr = grid.drawn_px(w)
    dl = max(dl, row_r)
    dr = min(dr, w)
    drawn = False
    drawn_box = None
    if dr - dl > 4:
        dprof = prof[dl:dr]
        don = _runs(dprof > thr, min_len=4)
        p = grid.pitch * w
        for a, b in don:
            width = b - a
            if not (DRAWN_W_MIN * w <= width <= DRAWN_W_MAX * w):
                continue
            if a < 0.2 * p:          # 贴着连块的不算独立
                continue
            drawn, drawn_box = True, ((dl + a) / w, (dl + b) / w)
            break

    # 可信度：连块张数合理 + 占用率对比明显
    contrast = (float(np.mean(occ[on])) - float(np.mean(occ[~on]))) if (~on).any() and on.any() else 50.0
    strength = float(np.clip(contrast / 80.0, 0.0, 1.0)) * (1.0 if 1 <= n <= 14 else 0.0)

    faces_arr = np.stack(faces) if faces else np.zeros((0, 1, 1), np.uint8)
    return HandState(n, drawn, drawn_box, faces_arr, occ, strength, grid.source, t)


# --------------------------------------------------------------------------- #
# 比对（判摸切 / 手切）
# --------------------------------------------------------------------------- #
def _slot_diff(a: np.ndarray, b: np.ndarray) -> float:
    """两小块牌面的平均绝对差。尺寸不一致时取公共部分。"""
    hh = min(a.shape[0], b.shape[0])
    ww = min(a.shape[1], b.shape[1])
    if hh <= 0 or ww <= 0:
        return 255.0
    return float(np.abs(a[:hh, :ww].astype(np.int16) - b[:hh, :ww].astype(np.int16)).mean())


def compare(a: HandState, b: HandState, *,
            same_tol: float = SAME_TOL, shift_tol: float = SHIFT_TOL) -> Verdict:
    """比对两次观测，判定摸切还是手切，并给出打的是第几格。

    判据来自实测（docs/ANIM.md）：

        摸切  ⇔ 13 个槽位逐格相同（差值精确为 0，雀魂摸切时根本不重绘手牌行）
        手切  ⇔ 从第 k 格起满足 B[i] ≈ A[i+1]（整段左移一格）

    `same[i]` = |A[i] - B[i]|，`shift[i]` = |A[i+1] - B[i]|。
    实测手切时 shift 残差 1.3~3.4、same 同名位置 40~65，两者的间隔极大，
    所以阈值不用调，取 1.0 / 5.0 就够。
    """
    ns = min(a.faces.shape[0], b.faces.shape[0])
    if ns == 0 or a.strength <= 0.0 or b.strength <= 0.0:
        # 有一帧根本没读懂手牌（不在牌局里 / 网格错位 / 被遮挡）。
        # 这时任何结论都是编的，明确报未知，别让上层拿去污染事件流。
        empty = np.zeros(0, np.float32)
        return Verdict(True, None, empty, empty, 0.0, resolved=False)
    same = np.full(ns, 255.0, np.float32)
    shift = np.full(ns, -1.0, np.float32)
    for i in range(ns):
        same[i] = _slot_diff(a.faces[i], b.faces[i])
        if i + 1 < ns:
            shift[i] = _slot_diff(a.faces[i + 1], b.faces[i])

    if same.max() < same_tol:
        # 一次都没变 → 摸切。置信度按"离阈值多远"给
        score = float(np.clip(1.0 - same.max() / same_tol, 0.0, 1.0))
        return Verdict(True, None, same, shift, max(0.05, score))

    # 手切：找最小的 k，使 k 及之后都能用"左移一格"解释
    k = None
    for i in range(ns):
        # 第 i 格必须"确实变了"但又"等于左边那格"
        if same[i] <= shift_tol:
            continue
        if shift[i] < 0 or shift[i] > shift_tol:
            continue
        tail = [j for j in range(i, ns) if shift[j] >= 0]
        if tail and all(shift[j] <= shift_tol for j in tail):
            k = i
            break

    if k is None:
        # 有变化但对不上"左移一格"（可能被副露/立直横置打断）。
        # 仍然可以确定不是摸切，只是说不清打的是第几格。
        k = int(np.argmax(same))
        score = 0.5
    else:
        score = float(np.clip(1.0 - shift[k] / shift_tol, 0.0, 1.0))
    return Verdict(False, k, same, shift, max(0.05, score))


def render_review(band: np.ndarray, i_before: int, i_after: int, verdict: Verdict,
                  name: str, path: Path, grid: Grid, *, scale: int = 2) -> None:
    """把"打牌前 / 打牌后 / 差异图"三行并排画出来，供人眼核对判定。

    行的划分和 compare() 完全一致：上面是摸牌态那一帧，中间是打牌后的稳定帧，
    下面是逐像素差异（放大 4 倍）。绿色竖线是槽位边界，红框标出判定的第 k 格。
    """
    from PIL import Image, ImageDraw, ImageFont

    h, w = band.shape[1], band.shape[2]
    x_lo = max(0, int(round(grid.x0 * w)) - 20)
    x_hi = min(w, int(round((grid.x0 + grid.n_slots * grid.pitch) * w)) + 110)
    a = band[i_before][:, x_lo:x_hi]
    b = band[i_after][:, x_lo:x_hi]
    d = np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 4, 0, 255).astype(np.uint8)

    cw = (x_hi - x_lo) * scale
    ch = h * scale
    head = 24
    gap = 6
    canvas = np.zeros((head + ch * 3 + gap * 2, cw, 3), np.uint8)
    for k, block in enumerate((a, b, d)):
        top = head + k * (ch + gap)
        rgb = np.stack([block] * 3, axis=2)
        img = Image.fromarray(rgb).resize((cw, ch))
        canvas[top:top + ch] = np.asarray(img)

    pic = Image.fromarray(canvas)
    dr = ImageDraw.Draw(pic)
    font = None
    for cand in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "C:/Windows/Fonts/simsun.ttc", "consola.ttf"):
        try:
            font = ImageFont.truetype(cand, 14)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    # 槽位竖线
    for i in range(grid.n_slots + 1):
        x = int(round(((grid.x0 + i * grid.pitch) * w - x_lo) * scale))
        if 0 <= x < cw:
            dr.line([(x, head), (x, pic.height)], fill=(0, 200, 90), width=1)
            if i < grid.n_slots:
                dr.text((x + 2, head + 1), str(i), fill=(0, 220, 100), font=font)
    # 判定的第 k 格加红框
    if verdict.resolved and not verdict.tsumogiri and verdict.k is not None:
        x0 = int(round(((grid.x0 + verdict.k * grid.pitch) * w - x_lo) * scale))
        x1 = int(round(((grid.x0 + (verdict.k + 1) * grid.pitch) * w - x_lo) * scale))
        dr.rectangle([x0, head + 2, x1, pic.height - 1], outline=(255, 60, 60), width=2)

    title = (f"{name}  #{i_before}→#{i_after}   {verdict}"
             f"   max_same={verdict.same.max():.1f}")
    dr.text((4, 4), title, fill=(255, 255, 160), font=font)
    dr.text((4, head + 2), "打牌前(摸牌态)", fill=(160, 255, 160), font=font)
    dr.text((4, head + ch + gap + 2), "打牌后", fill=(160, 220, 255), font=font)
    dr.text((4, head + 2 * (ch + gap) + 2), "差异 ×4", fill=(255, 170, 170), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    pic.save(path)


# --------------------------------------------------------------------------- #
# 自检：直接跑一个 probe 片段
# --------------------------------------------------------------------------- #
def _clip_check(path: Path, verbose: bool, review: Path | None = None) -> int:
    """拿 probe 片段验证：逐帧读状态，找出"摸牌态→打牌态"的那一对帧并判定。"""
    z = np.load(path)
    band = z["band"]
    ts = z["t"]
    # probe 存的是屏幕底部整条（半分辨率）。贴回一张 960×540 的画布，
    # 让归一化网格能正确落位。
    bh, bw = band.shape[1], band.shape[2]
    # 片段存的是"屏幕底部整条"，本来就横跨整个画面宽度（半分辨率）。
    # 贴回一张完整画布：高度按条带占画面的比例 (1 - 0.79) 反推。
    pw = bw
    ph = int(round(bh / (1.0 - BOTTOM_Y0)))
    canvas = np.zeros((ph, pw), np.uint8)
    top = int(round(BOTTOM_Y0 * ph))
    canvas[top:top + bh] = band[0]
    frame0 = canvas

    grid = measure_grid_multi([np.stack([f] * 3, 2) for f in band[:24]]) or DEFAULT_GRID
    print(f"片段 {path.name}  band={bh}x{bw}  网格 {grid.source} "
          f"x0={grid.x0:.4f} pitch={grid.pitch:.5f}")

    states = []
    for i in range(len(band)):
        canvas[top:top + bh] = band[i]
        states.append(read(canvas, grid, t=float(ts[i])))

    for i, s in enumerate(states):
        if verbose:
            print(f"  #{i:03d} t={ts[i]*1000:6.0f}ms n={s.n:2d} drawn={int(s.drawn)} "
                  f"str={s.strength:.2f}")

    # 找最后一次「摸牌态」的连续段，再看它之后是否回到无摸牌态。
    # 不能直接取"最后一个有摸牌的帧"：片段尾部可能又摸了一次牌，
    # 那样比较的就成了一对相隔 4 帧的帧（实测把一次手切判成了摸切）。
    drawn_idx = [i for i, s in enumerate(states) if s.drawn]
    if not drawn_idx:
        print("  → 本片段没有摸牌态，无法判定")
        return 1
    # 连续段
    episodes, cur = [], [drawn_idx[0]]
    for i in drawn_idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            episodes.append(cur)
            cur = [i]
    episodes.append(cur)
    episodes = [e for e in episodes if len(e) >= 3]
    if not episodes:
        print("  → 摸牌态太短（<3 帧），不可靠")
        return 1
    ep = episodes[-1]
    # 取这一段的**最后一帧稳定帧**（和前一帧逐像素相同），而不是段尾。
    # 段尾经常正好压在动画上：实测那几帧里牌块会读成 n=3 / n=7 这种残缺值。
    stable = [i for i in ep[1:] if np.array_equal(band[i], band[i - 1])]
    last_drawn = stable[-1] if stable else ep[-1]

    # 打牌后：连续 5 帧都没有摸牌，且最后一帧是稳定帧
    after = None
    for i in range(last_drawn + 1, len(states) - 4):
        if all(not states[j].drawn for j in range(i, i + 5)):
            after = i + 4
    if after is not None:
        back = [j for j in range(last_drawn + 1, after + 1)
                if j > 0 and np.array_equal(band[j], band[j - 1])]
        if back:
            after = back[-1]
    if after is None:
        print("  → 摸牌之后没有回到稳定无摸牌态，片段没覆盖打牌")
        return 1

    before = states[last_drawn]
    after_state = states[after]
    v = compare(before, after_state)
    print(f"  摸牌态 #{last_drawn} (n={before.n}) → 打牌后 #{after} (n={after_state.n})")
    print(f"  → {v}")
    print("    same  " + " ".join(f"{x:5.1f}" for x in v.same))
    print("    shift " + " ".join((" %5.1f" % x) if x >= 0 else "    -" for x in v.shift))
    if review is not None:
        out = review / f"{path.stem}.png"
        render_review(band, last_drawn, after, v, path.stem, out, grid)
        print(f"    图文核对 -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="手牌几何 / 摸切判定 自检")
    ap.add_argument("--clip", help="probe 片段 .npz 路径")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--review", help="出图文核对图的目录")
    args = ap.parse_args()
    if not args.clip:
        ap.print_help()
        return 2
    return _clip_check(Path(args.clip), args.verbose,
                       Path(args.review) if args.review else None)


if __name__ == "__main__":
    raise SystemExit(main())
