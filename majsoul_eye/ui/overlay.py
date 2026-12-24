"""Windows 置顶 HUD。

使用 Tkinter 原生窗口，设置 WDA_EXCLUDEFROMCAPTURE，使 HUD 在屏幕截图中
不可见，避免提示框污染视觉识别。需要在主线程创建并运行 mainloop；其他
线程只通过 ``push()`` 投递 HudState。
"""

from __future__ import annotations

import ctypes
import os
import queue
import sys
from pathlib import Path

from .advice import HudState

_TONES = {
    "neutral": ("#9fb3c8", "#2a3342"),
    "good": ("#7ee787", "#16301f"),
    "warning": ("#f2cc60", "#332a12"),
    "danger": ("#ff7b72", "#361719"),
}


def _prepare_tcl_env() -> None:
    """venv 里 Tcl 库可能在 base prefix 的 tcl/ 下；自动补环境变量。"""
    if os.name != "nt":
        return
    base = Path(sys.base_prefix)
    for var, sub in (("TCL_LIBRARY", "tcl/tcl8.6"),
                     ("TK_LIBRARY", "tcl/tk8.6")):
        if os.environ.get(var):
            continue
        p = base / sub
        if p.exists():
            os.environ[var] = str(p)


def exclude_from_capture(window) -> bool:
    """把 Tk 窗口排除在屏幕截图之外（WDA_EXCLUDEFROMCAPTURE）。

    HUD 和日志窗口都会盖在游戏画面上，必须在截图里不可见，否则会被
    视觉识别当成画面内容。
    """
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = int(window.winfo_id())
        parent = int(user32.GetParent(hwnd))
        target = parent or hwnd
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p,
                                                     ctypes.c_uint]
        user32.SetWindowDisplayAffinity.restype = ctypes.c_bool
        return bool(user32.SetWindowDisplayAffinity(target, 0x00000011))
    except Exception:
        return False


class AdviceOverlay:
    def __init__(self, *, x: int = 40, y: int = 40, width: int = 560,
                 height: int = 190):
        _prepare_tcl_env()
        import tkinter as tk
        import tkinter.font as tkfont

        self._tk = tk
        self._closed = False
        self._performance = None
        self._queue: queue.Queue[tuple[HudState, float]] = queue.Queue()
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.90)
        self.root.configure(bg="#0e131a")

        family = "Microsoft YaHei UI"
        self._title_font = tkfont.Font(family=family, size=10, weight="bold")
        self._big_font = tkfont.Font(family=family, size=20, weight="bold")
        self._detail_font = tkfont.Font(family=family, size=9)
        self._history_font = tkfont.Font(family=family, size=8)
        # 同一字号留出三行建议和右侧权重列，适配系统显示缩放。
        height = max(height, self._title_font.metrics("linespace")
                     + 3 * self._big_font.metrics("linespace")
                     + self._history_font.metrics("linespace") + 52)
        width = max(width, self._big_font.measure("3. 用 5mr 5m 碰 5m    <0.1%") + 56)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

        frame = tk.Frame(self.root, bg="#0e131a", padx=14, pady=10,
                         highlightbackground="#303b4d", highlightthickness=1)
        frame.pack(fill="both", expand=True)
        header = tk.Frame(frame, bg="#0e131a")
        header.pack(fill="x")
        self._save_button = tk.Button(
            header, text="保存报错", font=self._detail_font, command=self._save,
            fg="#b6e0ff", bg="#203853", activeforeground="#ffffff",
            activebackground="#30547c", disabledforeground="#b2c2d8",
            relief="flat", bd=0, padx=10, pady=2, cursor="hand2")
        # 按钮保留 Tk 默认点击行为，但不传播到根窗口的拖动和双击关闭。
        self._save_button.bindtags(tuple(
            tag for tag in self._save_button.bindtags() if tag != str(self.root)))
        self._capture = None
        self._saving = None
        self._title = tk.Label(header, text="", font=self._title_font,
                               fg="#9fb3c8", bg="#0e131a", anchor="w")
        body = tk.Frame(frame, bg="#0e131a")
        body.pack(fill="x", pady=2)
        self._weights = tk.Label(body, font=self._big_font, bg="#0e131a",
                                 justify="right", anchor="e")
        self._weights.pack(side="right")
        self._headline = tk.Label(body, text="", font=self._big_font, justify="left",
                                  fg="#e6edf3", bg="#0e131a", anchor="w")
        self._headline.pack(side="left", fill="x", expand=True)
        self._detail = tk.Label(frame, text="", font=self._detail_font,
                                fg="#9aa7b8", bg="#0e131a", anchor="w",
                                justify="left", wraplength=width - 40)
        self._history = tk.Label(frame, text="", font=self._history_font,
                                 fg="#728196", bg="#0e131a", anchor="w",
                                 justify="left")
        self._footer = tk.Label(frame, text="拖动移动 · 双击关闭",
                                font=self._history_font, fg="#4f5d70",
                                bg="#0e131a", anchor="e")
        self._title.pack(side="left", fill="x", expand=True)
        self._detail.pack(fill="x")
        self._history.pack(fill="x", pady=(8, 0))
        self._footer.pack(fill="x")

        self._drag_origin: tuple[int, int, int, int] | None = None
        self.root.bind("<ButtonPress-1>", self._drag_start)
        self.root.bind("<B1-Motion>", self._drag_move)
        self.root.bind("<Double-Button-1>", lambda _e: self.close())

        self.root.update_idletasks()
        self.excluded = self._exclude_from_capture()
        self._apply(HudState(
            "雀魂眼 · 等待开局", "等待干净发牌帧",
            "请从下一局发牌开始，保持游戏窗口可见"))
        self.root.after(60, self._poll)

    def _exclude_from_capture(self) -> bool:
        return exclude_from_capture(self.root)

    def enable_capture(self, capture, notify):
        self._capture = capture
        self._notify_save = notify
        self._save_button.pack(side="right", before=self._title)

    def _save(self):
        if self._saving is not None or self._capture is None:
            return
        self._save_button.configure(state="disabled", text="保存中…")
        try:
            self._saving = self._capture.request()
        except Exception as exc:
            self._save_feedback("暂无画面" if isinstance(exc, ValueError) else "保存失败",
                                f"未能保存报错 · {exc}", False)

    def _save_feedback(self, text, message, success):
        self._saving = None
        self._save_button.configure(text=text, disabledforeground=(
            "#7ee787" if success else "#ffbb82"))
        self.root.after(1800, lambda: self._save_button.configure(
            text="保存报错", state="normal", disabledforeground="#b2c2d8"))
        self._notify_save(message, success)

    def _drag_start(self, event) -> None:
        self._drag_origin = (event.x_root, event.y_root,
                             self.root.winfo_x(), self.root.winfo_y())

    def _drag_move(self, event) -> None:
        if self._drag_origin is None:
            return
        x0, y0, wx, wy = self._drag_origin
        self.root.geometry(f"+{wx + event.x_root - x0}+{wy + event.y_root - y0}")

    def enable_performance(self, monitor):
        self._performance = monitor
        self._footer.configure(fg="#a9bed4", anchor="w", justify="left")
        height = self.root.winfo_height() + 2 * self._history_font.metrics("linespace") + 4
        self.root.geometry(f"{self.root.winfo_width()}x{height}")

    def push(self, state: HudState, t: float = 0.0) -> None:
        if not self._closed:
            self._queue.put((state, float(t)))

    def _apply(self, state: HudState) -> None:
        fg, bg = _TONES.get(state.tone, _TONES["neutral"])
        self._title.configure(text=state.title)
        if state.choices:
            names, weights = zip(*state.choices)
            self._headline.configure(text="\n".join(names), fg=fg)
            self._weights.configure(text="\n".join(weights), fg=fg)
            self._detail.pack_forget()
            self._history.pack_forget()
        else:
            self._headline.configure(text=state.headline, fg=fg)
            self._weights.configure(text="")
            self._detail.configure(text=state.detail)
            self._detail.pack(fill="x", before=self._footer)
            self._history.configure(text="\n".join(state.history[-4:]))
            self._history.pack(fill="x", pady=(8, 0), before=self._footer)

    def _poll(self) -> None:
        if self._closed:
            return
        if self._saving is not None and self._saving.done():
            try:
                path = self._saving.result()
            except Exception as exc:
                self._save_feedback("保存失败", f"保存报错失败 · {exc}", False)
            else:
                self._save_feedback("已保存", f"手动报错已保存到 {path}", True)
        latest = None
        while True:
            try:
                item = self._queue.get_nowait()
                if latest is not None and self._performance:
                    self._performance.display(latest[1], skipped=True)
                latest = item
            except queue.Empty:
                break
        if latest is not None:
            self._apply(latest[0])
            if self._performance:
                self._footer.configure(text=self._performance.display(latest[1]))
        try:
            self.root.after(60, self._poll)
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.root.destroy()
        except Exception:
            pass
