"""采集层：把"屏幕的一块区域"变成 Frame。

设计目标
--------
1. **后端可换**：现在用 PIL.ImageGrab（BitBlt，零依赖，~25ms/帧）。
   以后要 3ms/帧 就换 dxcam（DXGI Desktop Duplication）或
   Windows Graphics Capture，**上层代码一行不改**。
2. **Frame 自描述**：每帧带时间戳和来源窗口，方便后面做"稳定帧判定"。
3. **不关心内容**：采集层不认识牌，只负责把像素搬过来。

已知限制（M0 阶段可接受，M1 前必须解决）
--------------------------------------
BitBlt 抓不到 **被遮挡** 的窗口——雀魂窗口必须在最前面。
如果以后要"后台挂机抓帧"，必须换 DXGI/WGC，它们是读 DWM 的合成结果，
被遮挡也能抓到。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageGrab

from .win32 import Window, enable_dpi_awareness

enable_dpi_awareness()  # 必须在任何截屏之前


@dataclass(frozen=True)
class Frame:
    """一帧画面。

    image : PIL RGB 图，尺寸 = 抓取区域的物理像素尺寸
    t     : time.perf_counter() 时间戳，用于算延迟 / 判稳定帧
    window: 来源窗口（全屏抓取时为 None）
    """

    image: Image.Image
    t: float
    window: Window | None = None

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height

    @property
    def array(self) -> np.ndarray:
        """(H, W, 3) uint8，RGB 顺序。每次调用都会拷贝，别在热循环里反复取。"""
        return np.asarray(self.image, dtype=np.uint8)

    def crop(self, bbox: tuple[int, int, int, int]) -> "Frame":
        """按像素裁剪，返回新 Frame（时间戳和窗口信息保留）。"""
        return Frame(self.image.crop(bbox), self.t, self.window)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(p)
        return p


class Capture:
    """截图器。用法：

        cap = Capture.from_window(Capture.find_majsoul())
        frame = cap.grab()

    或者全屏：

        cap = Capture.fullscreen()
    """

    def __init__(self, bbox: tuple[int, int, int, int] | None = None, window: Window | None = None):
        self._bbox = bbox
        self._window = window

    # -- 构造 ------------------------------------------------------------- #
    @classmethod
    def fullscreen(cls) -> "Capture":
        return cls(bbox=None, window=None)

    @classmethod
    def from_window(cls, window: Window) -> "Capture":
        return cls(bbox=window.bbox, window=window)

    @staticmethod
    def find_majsoul() -> Window | None:
        """找雀魂窗口（Steam 版进程名 Jantama_MahjongSoul.exe）。"""
        from .win32 import find_window

        return find_window(process_name="Jantama_MahjongSoul.exe") or find_window(
            title_contains="雀魂"
        )

    # -- 抓取 ------------------------------------------------------------- #
    def grab(self) -> Frame:
        t0 = time.perf_counter()
        image = ImageGrab.grab(bbox=self._bbox, all_screens=False)
        return Frame(image=image.convert("RGB"), t=t0, window=self._window)

    @property
    def window(self) -> Window | None:
        return self._window


@dataclass
class FpsMeter:
    """滑动窗口 FPS + 单帧耗时统计。"""

    window: int = 30
    _times: list[float] = field(default_factory=list)

    def tick(self, t: float | None = None) -> None:
        self._times.append(time.perf_counter() if t is None else t)
        if len(self._times) > self.window:
            del self._times[0]

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    @property
    def last_ms(self) -> float:
        if len(self._times) < 2:
            return 0.0
        return (self._times[-1] - self._times[-2]) * 1000.0
