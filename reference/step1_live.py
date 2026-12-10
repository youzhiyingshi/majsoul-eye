"""Step 1 —— 实时预览窗口（调试驾驶舱）。

这是你后面几周最常开的一个窗口：它显示"程序看到的画面"，
并把 geometry.py 里定义的 ROI 画上去。**所有识别问题都靠它定位。**

跑法：

    python step1_live.py              # 自动找雀魂窗口；找不到就抓全屏
    python step1_live.py --fps 15     # 限帧，省 CPU
    python step1_live.py --duration 8 # 8 秒后自动关闭（测脚本用）

快捷键：
    S   保存当前帧到 out/（含/不含框各存一张，用来做标定）
    Q / Esc   退出

为什么用 tkinter 而不是 OpenCV 的 imshow：
    本机还没装 opencv，tkinter 是 Python 自带的，零依赖就能跑起来。
    等 M1 装了 opencv，这个文件可以原地替换，不影响其他模块。
"""

from __future__ import annotations

import argparse
import tkinter as tk
import time
from pathlib import Path

from PIL import ImageDraw, ImageTk

from majsoul import geometry as G
from majsoul.capture import Capture, FpsMeter, Frame

OUT = Path(__file__).parent / "out"

# 各类 ROI 的配色：(框颜色, 用途说明)
LAYERS: list[tuple[str, G.Rect, str, int]] = [
    ("#00ff88", G.SELF_HAND, "自家手牌", 14),
    ("#ffdd00", G.SELF_RIVER, "自家牌河", 6 * 3),
    ("#ff9900", G.RIGHT_RIVER, "右家牌河", 6 * 3),
    ("#ff9900", G.TOP_RIVER, "上家牌河", 6 * 3),
    ("#ff9900", G.LEFT_RIVER, "左家牌河", 6 * 3),
    ("#00ccff", G.SELF_MELD, "自家副露", 5),
    ("#00ccff", G.RIGHT_MELD, "右家副露", 5),
    ("#00ccff", G.TOP_MELD, "上家副露", 5),
    ("#00ccff", G.LEFT_MELD, "左家副露", 5),
    ("#ff44ff", G.DORA_INDICATORS, "宝牌指示", 5),
    ("#8888ff", G.CENTER_INFO, "中央信息", 1),
    ("#ff4444", G.SELF_SCORE, "自家点数", 1),
    ("#ff4444", G.RIGHT_SCORE, "右家点数", 1),
    ("#ff4444", G.TOP_SCORE, "上家点数", 1),
    ("#ff4444", G.LEFT_SCORE, "左家点数", 1),
]


def draw_overlay(image, *, draw_grid: bool = True):
    """在图上画出所有 ROI，返回新图（不改原图）。"""
    canvas = image.copy()
    pen = ImageDraw.Draw(canvas)
    w, h = canvas.size

    for color, rect, _label, cells in LAYERS:
        left, top, right, bottom = rect.to_pixels(w, h)
        pen.rectangle([left, top, right - 1, bottom - 1], outline=color, width=2)

        if not draw_grid or cells <= 1:
            continue
        # 按网格画细线，方便肉眼核对"格子对不对齐牌"
        cols = 6 if cells in (18,) else cells
        rows = 3 if cells == 18 else 1
        if cells == 14:  # 手牌 13 + 摸牌
            cols, rows = 15, 1
        for c in range(1, cols):
            x = left + (right - left) * c / cols
            pen.line([(x, top), (x, bottom - 1)], fill=color, width=1)
        for r in range(1, rows):
            y = top + (bottom - top) * r / rows
            pen.line([(left, y), (right - 1, y)], fill=color, width=1)

    return canvas


class LiveViewer:
    def __init__(self, *, fps: float, scale: float, duration: float | None, grid: bool):
        self.cap = self._make_capture()
        self.meter = FpsMeter(window=30)
        self.scale = scale
        self.grid = grid
        self.deadline = time.perf_counter() + duration if duration else None
        self.interval_ms = max(1, int(1000 / fps))
        self._last: Frame | None = None

        # 先抓一帧，用它决定窗口尺寸（避免 tk 先显示一个空窗口再跳变）
        probe = self.cap.grab()
        vw = max(400, int(probe.width * scale))
        vh = max(300, int(probe.height * scale))

        self.root = tk.Tk()
        self.root.title(f"majsoul-eye | M0 采集预览  {probe.width}x{probe.height}")
        self.root.configure(bg="#101010")
        self.root.geometry(f"{vw}x{vh}+40+40")

        self.label = tk.Label(self.root, bd=0, bg="#101010")
        self.label.pack(fill="both", expand=True)

        self.status = tk.Label(
            self.root,
            text="",
            anchor="w",
            bg="#101010",
            fg="#00ff88",
            font=("Consolas", 10),
        )
        self.status.pack(fill="x")

        self.root.bind("<KeyPress-s>", self._on_save)
        self.root.bind("<KeyPress-q>", lambda _e: self.root.destroy())
        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        print("窗口已打开。S 存图 / Q 退出。")

    def _make_capture(self) -> Capture:
        majsoul = Capture.find_majsoul()
        if majsoul is None:
            print("! 没找到雀魂窗口，改为全屏抓取。请启动雀魂后重跑。")
            return Capture.fullscreen()
        print(f"✓ 采集目标：{majsoul}")
        return Capture.from_window(majsoul)

    def _on_save(self, _event=None) -> None:
        if self._last is None:
            return
        OUT.mkdir(exist_ok=True)
        stamp = time.strftime("%H%M%S")
        raw = self._last.save(OUT / f"raw_{stamp}.png")
        boxed = self._last.image.copy()
        draw_overlay(boxed, draw_grid=self.grid).save(OUT / f"box_{stamp}.png")
        print(f"已保存 {raw.name} / box_{stamp}.png")

    def _tick(self) -> None:
        try:
            frame = self.cap.grab()
            self._last = frame
            self.meter.tick()

            canvas = draw_overlay(frame.image, draw_grid=self.grid)
            vw = int(canvas.width * self.scale)
            vh = int(canvas.height * self.scale)
            photo = ImageTk.PhotoImage(canvas.resize((vw, vh)))
            self.label.configure(image=photo)
            self.label.image = photo  # 关键：防止被 GC 掉，否则窗口一片空白

            self.status.configure(
                text=(
                    f"{frame.width}x{frame.height}  "
                    f"{self.meter.fps:5.1f} fps  "
                    f"{self.meter.last_ms:5.1f} ms/frame   "
                    f"目标 {self.cap.window.process if self.cap.window else 'fullscreen'}"
                )
            )
        except Exception as exc:  # 抓帧偶尔会失败（窗口关掉/最小化），不能让 UI 崩
            self.status.configure(text=f"抓帧失败：{exc}")

        if self.deadline and time.perf_counter() >= self.deadline:
            self.root.destroy()
            return
        self.root.after(self.interval_ms, self._tick)

    def run(self) -> None:
        self.root.after(self.interval_ms, self._tick)
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="majsoul-eye M0 实时预览")
    parser.add_argument("--fps", type=float, default=20.0, help="目标帧率（默认 20）")
    parser.add_argument("--scale", type=float, default=0.5, help="显示缩放（默认 0.5）")
    parser.add_argument("--duration", type=float, default=None, help="N 秒后自动退出")
    parser.add_argument("--no-grid", action="store_true", help="只画外框，不画格线")
    args = parser.parse_args()

    LiveViewer(
        fps=args.fps,
        scale=args.scale,
        duration=args.duration,
        grid=not args.no_grid,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
