"""scripts/probe_anim.py —— 第①步：动画时序探针（量尺，不是产品代码）

目的
----
用 60fps 采集，把「摸牌 → 并块 → 出牌 → 落河」这段动画逐帧录下来，
回答 docs/ANIM.md 里的未知量：

    A1  手切时摸牌「并块」动画是否真实存在、持续几帧
    A2  并块与出牌飞出的先后（先并后打 / 先打后并 / 同帧）
    A3  打牌飞行动画帧数、是否匀速
    A5  摸牌独立张在手牌行的哪一端
    A7  30fps 渲染 × 60fps 采集是否出重复帧

和 archive/legacy_scripts/burst.py 的分工
------------------------
burst.py 是「手动连拍 N 帧，离线用 PIL 慢慢分析」——适合看清一张静态图。
本工具是「按运动自动触发，60fps 连续录，边录边算一维几何」——适合看**时序**。
两者共用 layout.py 的坐标和 detect.py 的牌块判据，数字可以互相核对。

怎么用
------
    python scripts/probe_anim.py --seconds 90 --delay 12

流程：先把雀魂切到前台并进到牌局 → 敲命令 → 听到两声短响代表开始录 →
照常打牌 90 秒 → 听到三声长响代表结束。输出在 probe/<时间戳>/。

为什么要 --delay
----------------
BitBlt 抓的是「屏幕上此刻的像素」。雀魂被别的窗口挡住时，抓到的是挡住它的窗口
（本机实测 PrintWindow 返回 0，抓不到被遮挡的 D3D 窗口）。所以必须留出
Alt-Tab 切到游戏的时间。

输出
----
    probe/<ts>/frame0.png            开始时整窗截图（核 ROI 有没有框偏）
    probe/<ts>/trace.csv             逐帧数值（最重要，标定用的原始量）
    probe/<ts>/clips/cNNNN.png       手牌带 16 帧对照图（看 A1/A2/A5）
    probe/<ts>/clips/cNNNN_river.png 牌河带 16 帧对照图（看 A3 飞行）
    probe/<ts>/clips/cNNNN.npz       原始帧，想重算不用重录
    probe/<ts>/summary.txt           本次统计

三个设计取舍
------------
1. **只抓手牌带**（60fps），牌河带只在触发之后跟着抓。
   实测 BitBlt 有一次约 4~5ms 的固定开销，两次抓就是两遍。手牌带 1400x184 约
   6.5ms，牌河带 461x319 约 5ms。常驻只抓手牌带 → 稳稳 60fps；
   片段那 1 秒两路都抓（约 12ms），仍在 60fps 边上。
2. **每帧只算一维投影，不算连通域。**
   detect.find_blocks 要 5~8ms/帧（掩码 + 开运算 + 游程并查集），那是离线分析该付的钱。
   60fps 路径只付 1.5ms：沿牌行方向取列亮度均值，切开连块和间隙。
   主指标是 block_w（连块宽度的像素数）—— 13 张变 14 张只差 7.7%，但那是实打实
   的 ~92 像素，比「猜出几张牌」可靠得多。
3. **落盘在后台线程。** 渲染对照图 + 存 npz 要 100~300ms，放主循环里就等于丢掉
   6~18 帧，而丢的恰好是判并块的关键帧（实测同步落盘时最大帧间隔 340ms）。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes as wt
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from majsoul_eye.vision import layout  # noqa: E402
from majsoul_eye.capture import winfind  # noqa: E402

winfind.enable_dpi_awareness()  # 必须在任何截屏之前

PROCESS = "Jantama_MahjongSoul.exe"

#: 默认 ROI，全部是 layout.py 里**实测标定**的数值，不是估计值。
#: 手牌带 = SELF_HAND_AREA 外扩一点，覆盖 13 张 + 摸牌独立张；
#: 牌河带 = SELF_RIVER_AREA 外扩一点，覆盖 6x3 全格。
#: 默认 ROI。
#: 手牌带头两次实测都翻车了（牌谱回放 243..1440、友人场 243..1255 且副露在左侧，
#: 位置随副露张数变），说明**固定一条手牌带这条路走不通**。
#: 现在改成整条屏幕底部：几何不在采集时算，离线用 detect.find_blocks 算。
#: 1920x227 的 BitBlt 约 9.5ms，仍够 55fps 以上。
DEFAULT_HAND = "0.000,0.790,1.000,0.210"
DEFAULT_RIVER = "0.383,0.478,0.244,0.296"


# --------------------------------------------------------------------------- #
# 采集：自建 DIB section + GDI BitBlt
# --------------------------------------------------------------------------- #
class _BMIH(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
    ]


class _BMI(ctypes.Structure):
    _fields_ = [("bmiHeader", _BMIH), ("bmiColors", wt.DWORD * 3)]


class Grabber:
    """GDI BitBlt 直采：自己建 DIB section 并**反复复用**（每个尺寸一块）。

    本机实测（1920x1080）：

        PIL.ImageGrab   全屏 42ms
        mss             全屏 29ms     带子 922x432 13.5ms
        本类            全屏 21ms     带子 922x432  7.5ms

    差别不在 BitBlt 本身，而在「每帧新建/销毁一块 DIB」。这里按尺寸缓存缓冲区，
    每帧只改 BitBlt 的源坐标。另外只取绿通道当灰度：我们测的是「牌在哪、多宽、
    什么时候动」，颜色没有信息量，省下三次乘加。
    """

    SRCCOPY = 0x00CC0020

    def __init__(self, window):
        self.window = window
        self.backend = "gdi"
        self._u = ctypes.WinDLL("user32", use_last_error=True)
        self._g = ctypes.WinDLL("gdi32", use_last_error=True)
        u, g = self._u, self._g
        u.GetDC.restype = wt.HDC
        u.GetDC.argtypes = [wt.HWND]
        u.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
        g.CreateCompatibleDC.restype = wt.HDC
        g.CreateCompatibleDC.argtypes = [wt.HDC]
        g.CreateDIBSection.restype = wt.HBITMAP
        g.CreateDIBSection.argtypes = [
            wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
            wt.HANDLE, wt.DWORD,
        ]
        g.SelectObject.restype = wt.HGDIOBJ
        g.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
        g.DeleteObject.argtypes = [wt.HGDIOBJ]
        g.DeleteDC.argtypes = [wt.HDC]
        g.BitBlt.restype = wt.BOOL
        g.BitBlt.argtypes = [
            wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD,
        ]

        self._screen = u.GetDC(0)          # 桌面 DC（= 屏幕上此刻的合成结果）
        self._slots: dict[tuple[int, int], tuple] = {}

    def _slot(self, width: int, height: int):
        key = (width, height)
        got = self._slots.get(key)
        if got is not None:
            return got
        bi = _BMI()
        hdr = bi.bmiHeader
        hdr.biSize = ctypes.sizeof(_BMIH)
        hdr.biWidth = width
        hdr.biHeight = -height            # 负高度 = 自上而下，行序和 numpy 一致
        hdr.biPlanes = 1
        hdr.biBitCount = 32
        hdr.biCompression = 0             # BI_RGB
        ppv = ctypes.c_void_p()
        bmp = self._g.CreateDIBSection(
            self._screen, ctypes.byref(bi), 0, ctypes.byref(ppv), None, 0
        )
        memdc = self._g.CreateCompatibleDC(self._screen)
        self._g.SelectObject(memdc, bmp)
        raw = np.ctypeslib.as_array(
            ctypes.cast(ppv, ctypes.POINTER(ctypes.c_uint8)), shape=(height * width * 4,)
        )
        slot = (bmp, memdc, raw.reshape(height, width, 4))   # BGRA，B 在最前
        self._slots[key] = slot
        return slot

    def grab_gray(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """box=(left, top, width, height) → (h, w) uint8 灰度（绿通道）。"""
        left, top, width, height = box
        _bmp, memdc, buf = self._slot(width, height)
        ok = self._g.BitBlt(memdc, 0, 0, width, height, self._screen, left, top, self.SRCCOPY)
        if not ok:
            raise OSError("BitBlt 失败（桌面 DC 拿不到）")
        return np.ascontiguousarray(buf[:, :, 1])

    def grab_bgra(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """box → (h, w, 4) uint8 **BGRA 视图**（不拷贝、不换序）。

        给只需要做几个通道比较的场合用。实测 `[:, :, 2::-1]` 换个通道顺序
        在 1920x1080 上要多花 ~10ms（6MB 的倒序 gather），把帧率从 43 拉到 22。
        调用方自己按下标取 R/G/B 就行（BGRA 里 R=2, G=1, B=0）。
        """
        left, top, width, height = box
        _bmp, memdc, buf = self._slot(width, height)
        ok = self._g.BitBlt(memdc, 0, 0, width, height, self._screen, left, top, self.SRCCOPY)
        if not ok:
            raise OSError("BitBlt 失败（桌面 DC 拿不到）")
        return buf

    def close(self) -> None:
        for bmp, memdc, _buf in self._slots.values():
            self._g.DeleteObject(bmp)
            self._g.DeleteDC(memdc)
        self._slots.clear()
        if self._screen:
            self._u.ReleaseDC(0, self._screen)
            self._screen = None


def snapshot_full(window, path: Path) -> bool:
    """整窗截一张图，用来核 ROI 标定。只在开头调一次，慢也没关系。"""
    try:
        from PIL import ImageGrab

        ImageGrab.grab(bbox=window.bbox).save(path)
        return True
    except Exception as exc:
        print(f"! 整窗截图失败：{exc}")
        return False


# --------------------------------------------------------------------------- #
# 手牌几何（60fps 快路径：一维投影，正式版仍走 detect.find_blocks）
# --------------------------------------------------------------------------- #
@dataclass
class HandObs:
    """一帧手牌条带的几何观测。像素单位，坐标系是「条带内」。"""

    block_l: int = -1          # 连块左边界
    block_r: int = -1          # 连块右边界
    gap_l: int = -1            # 摸牌独立张左边界
    gap_r: int = -1            # 摸牌独立张右边界
    n_tiles: int = 0           # 连块张数（由 块宽/牌宽 反推）
    pitch: float = 0.0         # 牌宽估计
    strength: float = 0.0      # 检测置信度（0..1），低就别信

    @property
    def block_w(self) -> int:
        return self.block_r - self.block_l if self.block_l >= 0 else -1

    @property
    def gap(self) -> bool:
        return self.gap_l >= 0

    @property
    def gap_w(self) -> int:
        return self.gap_r - self.gap_l if self.gap_l >= 0 else 0


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """布尔序列里所有 True 的连续区间。"""
    if not mask.any():
        return []
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    idx = np.flatnonzero(np.diff(padded) != 0)
    return [(int(a), int(b)) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def _close1d(mask: np.ndarray, k: int) -> np.ndarray:
    """一维闭运算（先膨胀后腐蚀），用来桥接 ≤k 像素的窄缝。

    为什么必须做：实测这一排 13 张牌是**紧挨着**摆的，牌与牌之间只有 1~3px 的
    深色缝。不闭运算，一维投影会把它们切成 13 段亮区，最长的那段 = 一张牌，
    于是 block_w 拿到 90（一张）而不是 1160（一排）。
    而摸牌和手牌之间的缝有 ~38px，远超 k，闭运算吃不掉它 —— 这正是我们要留的信号。
    """
    if k < 3:
        return mask
    from numpy.lib.stride_tricks import sliding_window_view

    pad = k // 2
    v = sliding_window_view(np.pad(mask.astype(np.uint8), pad, mode="edge"), k)
    grown = v.any(axis=1)
    v2 = sliding_window_view(np.pad(grown.astype(np.uint8), pad, mode="edge"), k)
    return v2.all(axis=1)


def _otsu_threshold(v: np.ndarray, bins: int = 64) -> float:
    """一维 Otsu：把曲线分成「牌」和「桌布」两簇的分界点。

    为什么不用百分位：手牌占满条带时（13 张无副露，实测占 87.6%），
    10% 分位会落进手牌内部，阈值被抬到牌面刻字的亮度上，
    一整排牌就被切成一堆碎片。Otsu 只看两簇的类间方差，跟面积占比无关。
    """
    lo = float(v.min())
    hi = float(v.max())
    if hi - lo < 1e-6:
        return lo
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi + 1e-6))
    centers = (edges[:-1] + edges[1:]) / 2
    total = float(hist.sum())
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = total - w0
    m0 = np.cumsum(hist * centers)
    mt = float(m0[-1])
    mu0 = m0 / np.maximum(w0, 1.0)
    mu1 = (mt - m0) / np.maximum(w1, 1.0)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between[:-1]))])


def _felt_level(gray: np.ndarray, prof: np.ndarray) -> float:
    """桌布亮度基准。

    取两条证据的较小值：
      1. 条带**最上面几行**的中位亮度 —— 手牌上方永远是桌面（实测 186 高的条带
         里，牌从第 31 行才开始），这是不受手牌张数影响的地基；
      2. 曲线 5% 分位 —— 手牌缩到很少张时，两侧会露出大片桌面。
    取 min 是因为「桌布一定比牌暗」，任何一条偏高都只会让阈值虚高、把牌切碎。
    """
    h = gray.shape[0]
    top = float(np.median(gray[:max(4, h // 8)].astype(np.float32)))
    return min(top, float(np.percentile(prof, 5)))


def analyze_hand(gray: np.ndarray, *, min_run: int = 10,
                 gap_ratio: float = 0.25, close_w: int | None = None) -> HandObs:
    """手牌条带 → 几何观测。

    沿牌行方向取「列亮度均值」曲线，牌（米白，亮）和桌布（深色）分成两簇，
    阈值切开 → 闭运算桥接牌缝 → 找连续段。手牌这种「一排连续的亮块 + 一个隔开的
    亮块」的结构，一维投影就能切得很准。这条曲线同时给出「连块从哪到哪」
    （并块的直接证据）和「有没有独立的那张摸牌」（摸切的前提）。

    阈值不能用百分位：13 张无副露时手牌占条带 87.6%，10% 分位会落进牌面内部；
    也不能用 Otsu：背景只剩 4.5% 时它会漂到牌面刻字的亮度上（两个都实测翻车过）。
    所以桌布基准从「条带顶部几行」取，牌面亮度从曲线的 90% 分位取。
    """
    h, w = gray.shape
    prof = gray[::2].astype(np.float32).mean(axis=0)   # 抽行平均，成本减半
    if prof.size < 32:
        return HandObs()
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")

    felt = _felt_level(gray, prof)
    tile = float(np.percentile(prof, 90))
    if tile - felt < 20.0:      # 桌布和牌差不多亮 → 大概率不在牌局里
        return HandObs(strength=0.0)
    on = prof > felt + 0.45 * (tile - felt)
    # 闭运算窗口按实测取 w/90（1367 宽带子 → 15px）：
    #   回放布局的牌缝 2~3px，友人场布局的牌缝最大到 10px（牌带立体阴影），
    #   窗口取 9 会在友人场把整排切成两段（实测 blk 515 / 张数 2）。
    #   而摸牌独立张与连块的间隔是 32~38px，15px 吃不掉它。
    on_raw = on
    on = _close1d(on, close_w if close_w is not None else max(5, int(w / 90)))

    runs = _runs(on, min_len=min_run)
    if not runs:
        return HandObs(strength=0.0)

    block_l, block_r = max(runs, key=lambda r: r[1] - r[0])
    obs = HandObs(block_l=block_l, block_r=block_r)

    seg = prof[block_l:block_r]
    if seg.size >= 24:
        s = seg - seg.mean()
        spec = np.abs(np.fft.rfft(s * np.hanning(s.size)))
        # k 只允许 2..16：手牌一排最多 14 张，放宽到 16 足够。
        # 不限范围的话 FFT 会锁到 k=51 这种谐波上（实测过，pitch 变成 23），
        # 于是「几张牌」和「摸牌缝够不够宽」全跟着错。
        k_min, k_max = 2, min(16, spec.size - 1)
        if k_max >= k_min:
            k = int(np.argmax(spec[k_min:k_max + 1]) + k_min)
            obs.pitch = float(seg.size / k)
            peak = float(spec[k] / (spec[k_min:k_max + 1].mean() + 1e-6))
            obs.strength = float(np.clip((peak - 1.0) / 3.0, 0.0, 1.0))

    # 张数不要靠数牌缝：牌面有深色刻字，一张牌会被刻字切成两段。
    # 用「块宽 / 牌宽」反推最稳——实测 1197 / 92.08 = 13.0。
    if obs.pitch > 1.0:
        n = int(round(obs.block_w / obs.pitch))
        obs.n_tiles = n if 1 <= n <= 14 else 0
    if obs.n_tiles <= 0:
        # 牌宽估计不可信时，宁可不报 gap 也不要报错 —— 一个假 gap=1 会让
        # 状态机误判成「摸牌还在」，直接把一次手切记成摸切。
        obs.strength = 0.0
        return obs

    # 摸牌独立张：在**未闭运算**的原始亮段里找，并要求它自身宽度像一张牌。
    # 用原始段而不是闭运算后的段，是因为闭运算会把 10px 的牌缝也吃掉，
    # 结果连"哪些亮块本来就是分开的"这个信息都丢了。
    # 宽度限制 [0.45, 1.70] 牌宽：防止把副露那三张一组当成摸牌（假摸切）。
    min_gap = 0.15 * obs.pitch if obs.pitch > 0 else 0.015 * w
    for a, b in _runs(on_raw, min_len=10):
        if obs.pitch > 1.0 and not (0.45 * obs.pitch <= (b - a) <= 1.70 * obs.pitch):
            continue
        if a >= block_r and a - block_r >= min_gap:
            obs.gap_l, obs.gap_r = a, b
            break
        if b <= block_l and block_l - b >= min_gap:
            obs.gap_l, obs.gap_r = a, b     # 摸牌在左边也记下来
            break
    return obs


# --------------------------------------------------------------------------- #
# 片段录制与落盘
# --------------------------------------------------------------------------- #
@dataclass
class Clip:
    index: int
    t0: float
    #: (t, hand_half, hand_full, obs, river_half|None)
    frames: list = field(default_factory=list)

    def span_s(self) -> float:
        return self.frames[-1][0] - self.frames[0][0] if self.frames else 0.0


def render_sheet(clip: Clip, path: Path, *, mode: str, cell_w: int, cols: int = 4) -> None:
    """把片段抽 16 帧画成一张对照图，人眼一次看完整个动画。

    mode="hand"  → 画手牌带，并把测到的连块边界/间隙边界画成竖线
    mode="river" → 画牌河带，只标时间，看飞牌落点
    """
    from PIL import Image, ImageDraw, ImageFont

    picks = [f for f in clip.frames if (f[4] is not None if mode == "river" else True)]
    if not picks:
        return
    src = picks[0][4] if mode == "river" else picks[0][1]
    bh, bw = src.shape
    scale = cell_w / bw
    cell_h = max(1, int(bh * scale))
    n = len(picks)
    picks = [picks[min(n - 1, i * n // 16)] for i in range(min(16, n))]
    rows = max(1, (len(picks) + cols - 1) // cols)
    pad, label_h = 4, 15
    sheet = Image.new(
        "RGB", (cols * (cell_w + pad) + pad, rows * (cell_h + label_h + pad) + pad),
        (18, 18, 18),
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("consola.ttf", 11)
    except OSError:
        font = ImageFont.load_default()

    for slot, fr in enumerate(picks):
        t, hand_half, _hand, obs, river_half = fr
        arr = river_half if mode == "river" else hand_half
        img = Image.fromarray(np.ascontiguousarray(arr), "L").convert("RGB")
        img = img.resize((cell_w, cell_h))
        d = ImageDraw.Draw(img)
        if mode == "hand" and obs.block_l >= 0:
            sx = cell_w / bw
            for x in (obs.block_l, obs.block_r):
                d.line([(x * sx, 0), (x * sx, cell_h)], fill=(0, 255, 120), width=1)
            if obs.gap:
                for x in (obs.gap_l, obs.gap_r):
                    d.line([(x * sx, 0), (x * sx, cell_h)], fill=(255, 210, 0), width=1)
        cx = pad + (slot % cols) * (cell_w + pad)
        cy = pad + (slot // cols) * (cell_h + label_h + pad)
        sheet.paste(img, (cx, cy))
        dt = (t - clip.frames[0][0]) * 1000.0
        if mode == "hand":
            tag = f"#{slot:02d} {dt:+6.0f}ms blk={obs.block_w:>4} gap={obs.gap_w:>3}"
        else:
            tag = f"#{slot:02d} {dt:+6.0f}ms"
        draw.text((cx + 1, cy + cell_h), tag, fill=(200, 220, 200), font=font)
    sheet.save(path)


class Saver:
    """后台落盘线程（渲染对照图 + 存 npz 都是几百毫秒的事，不能占主循环）。"""

    def __init__(self, out_dir: Path, keep_npz: bool):
        self.out_dir = out_dir
        self.keep_npz = keep_npz
        self._q: queue.Queue = queue.Queue(maxsize=3)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.errors = 0

    def submit(self, clip: Clip) -> None:
        try:
            self._q.put_nowait(clip)
        except queue.Full:      # 磁盘跟不上就同步做，宁可卡一下也别丢片段
            self._save(clip)

    def _run(self) -> None:
        while True:
            clip = self._q.get()
            if clip is None:
                return
            self._save(clip)

    def _save(self, clip: Clip) -> None:
        try:
            base = self.out_dir / "clips" / f"c{clip.index:04d}"
            render_sheet(clip, base.with_suffix(".png"), mode="hand", cell_w=420)
            render_sheet(clip, Path(f"{base}_river.png"), mode="river", cell_w=420)
            if self.keep_npz:
                # 牌河不是每帧都有（只在触发后跟着抓），所以单独存 + 单独的时间轴，
                # 不能和 hand 硬 stack 到一起（形状不齐会直接抛异常）。
                riv = [f for f in clip.frames if f[4] is not None]
                np.savez_compressed(
                    Path(f"{base}.npz"),
                    t=np.array([f[0] - clip.frames[0][0] for f in clip.frames]),
                    band=np.stack([np.ascontiguousarray(f[2]) for f in clip.frames]),
                    river_t=np.array([f[0] - clip.frames[0][0] for f in riv]),
                    river=np.stack([np.ascontiguousarray(f[4]) for f in riv])
                    if riv else np.zeros((0,), np.uint8),
                )
        except Exception as exc:        # 落盘失败不该带崩采集
            self.errors += 1
            print(f"! 片段 c{clip.index:04d} 落盘失败：{exc}")

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=120)


# --------------------------------------------------------------------------- #
# 主循环
# --------------------------------------------------------------------------- #
def norm_rect(rect, win):
    """归一化矩形（x,y,w,h 全部 0..1）→ 屏幕物理像素 box=(left,top,w,h)。"""
    x, y, w, h = rect
    return (
        win.left + round(x * win.width),
        win.top + round(y * win.height),
        round(w * win.width),
        round(h * win.height),
    )


def beep(freq: int, ms: int) -> None:
    """录制的开始/结束提示音。游戏全屏时这是唯一的反馈渠道。"""
    try:
        import winsound

        winsound.Beep(freq, ms)
    except Exception:
        pass


def main() -> int:
    try:                     # Windows 控制台默认 GBK，先兜住编码
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="第①步：摸切/手切动画时序探针")
    ap.add_argument("--seconds", type=float, default=90.0, help="录多久（0 = 到 Ctrl+C 为止）")
    ap.add_argument("--delay", type=float, default=12.0, help="开始前等几秒（留给 Alt-Tab）")
    ap.add_argument("--fps-cap", type=float, default=60.0, help="采集帧率上限")
    ap.add_argument("--hand", default=DEFAULT_HAND, help="手牌带归一化 x,y,w,h")
    ap.add_argument("--river", default=DEFAULT_RIVER, help="牌河带归一化 x,y,w,h")
    ap.add_argument("--motion-thr", type=float, default=1.2,
                    help="--trigger motion 时的阈值：手牌带缩略图平均绝对帧差（0..255）")
    ap.add_argument("--trigger", default="state", choices=["state", "motion"],
                    help="state=按手牌状态变化触发（默认，实测有效）；motion=按帧差能量触发")
    ap.add_argument("--pre", type=float, default=0.80, help="触发点前保留几秒")
    ap.add_argument("--post", type=float, default=3.50,
                    help="触发后继续录几秒（必须 > 一次思考时间，否则打牌那一帧会掉出片段）")
    ap.add_argument("--max-clips", type=int, default=30, help="最多存几个片段")
    ap.add_argument("--full-shots", type=int, default=99,
                    help="每段都存一张整窗截图（诊断用：看得到牌桌/巡目）")
    ap.add_argument("--no-npz", action="store_true", help="不存原始帧（省磁盘）")
    args = ap.parse_args()

    win = winfind.find_majsoul()
    if win is None:
        print(f"[x] 没找到雀魂窗口（进程名 {PROCESS}）。先启动游戏再跑。")
        return 2
    print(f"[ok] 目标窗口：{win}")

    hand_box = norm_rect(tuple(float(v) for v in args.hand.split(",")), win)
    river_box = norm_rect(tuple(float(v) for v in args.river.split(",")), win)

    out_dir = REPO / "probe" / time.strftime("%m%d_%H%M%S")
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)

    grabber = Grabber(win)
    print(f"[ok] 采集后端 {grabber.backend}")
    print(f"[ok] 手牌带 {hand_box[2]}x{hand_box[3]} @ {hand_box[:2]}   "
          f"牌河带 {river_box[2]}x{river_box[3]} @ {river_box[:2]}")
    print(f"[ok] 输出目录 {out_dir}")

    # 倒计时留给 Alt-Tab；整窗截图必须放在倒计时之后，否则截到的是挡在前面的窗口
    for left in range(int(args.delay), 0, -1):
        print(f"  {left:2d} 秒后开始录制（现在切到雀魂，别让它被挡住）", end="\r", flush=True)
        time.sleep(1.0)
    print(" " * 74, end="\r")
    if snapshot_full(win, out_dir / "frame0.png"):
        print("[ok] 已存整窗截图 frame0.png")
    beep(880, 120)
    time.sleep(0.09)
    beep(1320, 120)
    print(">> 录制中 ...")

    min_dt = 1.0 / args.fps_cap if args.fps_cap > 0 else 0.0
    pre_n = max(2, int(args.pre * max(args.fps_cap, 30.0)))
    post_n = max(2, int(args.post * max(args.fps_cap, 30.0)))
    ring: deque = deque(maxlen=pre_n)
    saver = Saver(out_dir, not args.no_npz)

    t_begin = time.perf_counter()
    t_end = t_begin + args.seconds if args.seconds > 0 else None
    t_next_status = t_begin + 5.0

    prev_tiny: np.ndarray | None = None
    prev_state: tuple | None = None
    prev2_state: tuple | None = None
    clips_saved = 0
    frames = 0
    unique_frames = 0
    dts: list[float] = []
    active: Clip | None = None
    remaining = 0
    cooldown_until = 0.0
    trace_rows: list[tuple] = []

    try:
        while True:
            if t_end and time.perf_counter() >= t_end:
                break

            # --- 采集（60fps 路径只有手牌带） ---
            t0 = time.perf_counter()
            hand = grabber.grab_gray(hand_box)
            t1 = time.perf_counter()
            obs = analyze_hand(hand)
            tiny16 = hand[::4, ::4].astype(np.int16)

            frames += 1
            dts.append(t1 - t0)

            energy = 0.0
            if prev_tiny is not None:
                energy = float(np.abs(tiny16 - prev_tiny).mean())
                if energy > 0.0:
                    unique_frames += 1     # 帧差为 0 == 和上一帧逐像素相同 == 重复帧
            else:
                unique_frames += 1
            prev_tiny = tiny16

            trace_rows.append((
                frames, round(t1 - t_begin, 4), round((t1 - t0) * 1000, 2),
                obs.block_l, obs.block_r, obs.block_w, obs.n_tiles,
                int(obs.gap), obs.gap_l, obs.gap_r, obs.gap_w,
                round(obs.pitch, 2), round(obs.strength, 3), round(energy, 3),
            ))

            # --- 触发 ---
            # 实测教训之一：真正的摸牌/打牌在手牌带上 motion 只有 1.3，
            # 一块滑过的 UI 高亮有 5~7。用帧差能量当触发等于专挑噪声。
            # 教训之二：带子固定不了，所以几何量（gap/block 边界）也不可靠。
            # 于是触发只用**整条底部的内容指纹**：变了、且连续 2 帧稳定，就是一次事件。
            river = None
            state = hash(hand[::6, ::6].tobytes())
            settled = (state == prev_state != prev2_state)
            fire = settled if args.trigger == "state" else energy > args.motion_thr
            prev2_state, prev_state = prev_state, state

            if active is None and fire and t1 > cooldown_until and frames > 40 \
                    and clips_saved < args.max_clips:
                river = grabber.grab_gray(river_box)[::2, ::2]
                active = Clip(index=clips_saved + 1, t0=t1)
                active.frames.extend(ring)        # 补上 pre 秒的前情
                active.frames.append((t1, hand[::2, ::2], hand[::2, ::2], obs, river))
                remaining = post_n
                print(f"  >> 触发 c{active.index:04d}  gap={int(obs.gap)} blk={obs.block_w} "
                      f"motion={energy:.2f}")
                # 头几个片段顺手存整窗，出问题时能一眼看出"当时在哪个界面"
                if clips_saved < args.full_shots:
                    try:
                        from PIL import Image

                        full = grabber.grab_gray(
                            (win.left, win.top, win.width, win.height)
                        )
                        Image.fromarray(full, "L").save(
                            out_dir / "clips" / f"c{active.index:04d}_full.png"
                        )
                    except Exception as exc:
                        print(f"! 整窗截图失败：{exc}")
            elif active is not None:
                river = grabber.grab_gray(river_box)[::2, ::2]
                # 存半分辨率：片段从 1.6s 拉到 3.5s 后，全分辨率 npz 会到 100MB/段，
                # 而牌宽 92px 减半后还有 46px，判「牌面有没有变」绰绰有余。
                active.frames.append((t1, hand[::2, ::2], hand[::2, ::2], obs, river))
                remaining -= 1
                if remaining <= 0:
                    saver.submit(active)
                    clips_saved += 1
                    print(f"  [clip] c{active.index:04d}  {len(active.frames)} 帧  "
                          f"{active.span_s() * 1000:.0f}ms")
                    cooldown_until = t1 + 0.6
                    active = None

            ring.append((t1, hand[::2, ::2], hand[::2, ::2], obs, river))

            if t1 >= t_next_status:
                t_next_status = t1 + 5.0
                print(f"  {t1 - t_begin:5.1f}s  {frames / max(1e-6, t1 - t_begin):4.1f}fps  "
                      f"blk={obs.block_w:>4} gap={int(obs.gap)}  clip={clips_saved}")

            # 定帧率：先粗睡，最后 1ms 忙等（Windows 的 sleep 粒度不够细）
            if min_dt > 0:
                target = t0 + min_dt
                while True:
                    gap = target - time.perf_counter()
                    if gap <= 0.0012:
                        break
                    time.sleep(gap - 0.001)
                while time.perf_counter() < target:
                    pass
    except KeyboardInterrupt:
        print("\n! 手动中断，照常收尾")

    beep(660, 200)
    time.sleep(0.25)
    beep(660, 200)
    time.sleep(0.25)
    beep(660, 380)
    grabber.close()
    saver.close()

    # --- 统计 ---
    span = trace_rows[-1][1] - trace_rows[0][1] if len(trace_rows) >= 2 else 1e-6
    fps = frames / span
    uniq = unique_frames / span

    with (out_dir / "trace.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "idx", "t", "grab_ms", "block_l", "block_r", "block_w", "n_tiles",
            "gap", "gap_l", "gap_r", "gap_w", "pitch", "strength", "motion",
        ])
        writer.writerows(trace_rows)

    motions = np.array([r[-1] for r in trace_rows], dtype=np.float32)
    motions = motions[1:] if motions.size > 1 else motions
    dt_ms = np.diff([r[1] for r in trace_rows]) * 1000 if frames > 1 else np.array([0.0])
    blocks = np.array([r[5] for r in trace_rows], dtype=np.int32)
    tiles = np.array([r[6] for r in trace_rows], dtype=np.int32)
    pitches = np.array([r[11] for r in trace_rows], dtype=np.float32)
    good = tiles > 0
    plausible = tiles[good] if good.any() else np.array([0])
    lines = [
        f"窗口       {win}",
        f"手牌带     {hand_box[2]}x{hand_box[3]} @ {hand_box[:2]}   后端 {grabber.backend}",
        f"时长       {span:.1f}s    {frames} 帧 / {fps:.1f} fps",
        f"grab       {np.mean(dts) * 1000:.2f}ms ± {np.std(dts) * 1000:.2f}",
        f"帧间隔     p50={np.percentile(dt_ms, 50):.1f}ms  p90={np.percentile(dt_ms, 90):.1f}ms  "
        f"max={dt_ms.max():.1f}ms",
        f"唯一帧     {uniq:.1f} /s   <- A7：接近 30 说明渲染 30fps；接近 {fps:.0f} 说明跟随采集",
        f"重复帧比例 {100 * (1 - uniq / max(fps, 1e-6)):.1f}%",
        f"motion     p50={np.percentile(motions, 50):.3f}  p90={np.percentile(motions, 90):.3f}  "
        f"p99={np.percentile(motions, 99):.3f}  max={motions.max():.3f}   (阈值 {args.motion_thr})"
        if motions.size else "motion     n/a",
        f"block_w    min={blocks.min()}  p50={int(np.percentile(blocks, 50))}  max={blocks.max()}",
        f"牌宽 pitch p50={np.percentile(pitches[good], 50):.1f}px" if good.any() else "牌宽 pitch n/a",
        f"张数 n     p50={int(np.percentile(plausible, 50))}  分布="
        f"{dict(sorted(zip(*np.unique(plausible, return_counts=True)))[:8])}",
        f"片段       {clips_saved} 个（落盘失败 {saver.errors}）",
        "",
        "怎么读：实测结论是「手牌行的槽位是固定网格，连块边界永远不变」——",
        "  摸牌 = 右侧多出一个独立 89px 块（gap=1）；打牌 = 它飞走，连块像素级不变。",
        "  所以摸切/手切只能靠**连块内容的逐像素比较**判：",
        "  打牌前（gap=1 稳定帧）vs 打牌后（gap=0 稳定帧）",
        "    整片相同（差 ≈ 0）→ 摸切；有变化 → 手切，且变化从第 k 格开始 = 打了第 k 张。",
        "",
        "看 clips/*.png：",
        "  A1  gap 1→0 的那一帧，连块 region 有没有任何像素变化",
        "  A2  变化是「从某格起整段左移」还是「只有一格被换掉」",
        "  A3  cNNNN_river.png 里新牌第几帧出现（飞行时间）",
        "  A5  gap 出现在 block 的右边（实测在右）",
    ]
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n-> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
