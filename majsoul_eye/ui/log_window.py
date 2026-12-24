"""Windows 局内日志窗口。

和实时建议 HUD 一起出现的第二个置顶小窗：实时列出本局的开局、摸打、
鸣牌、立直、宝牌、和牌/流局、Mortal 建议、暂停原因等。与 HUD 共用同一个
Tk mainloop（作为 HUD 根窗口的 ``Toplevel``），并同样用
``WDA_EXCLUDEFROMCAPTURE`` 排除在屏幕截图之外，避免被视觉识别读进去。

采集线程只调用 ``push()`` 投递 :class:`LogLine`；Tk 操作全部在主线程的
``_poll()`` 里完成。
"""

from __future__ import annotations

import queue

from .event_log import LOG_TONES, LogLine
from .overlay import _prepare_tcl_env, exclude_from_capture

_TONES = {
    "neutral": "#c9d1d9",
    "muted": "#7d8590",
    "info": "#79c0ff",
    "good": "#7ee787",
    "warning": "#f2cc60",
    "danger": "#ff7b72",
    "advice": "#d2a8ff",
}
for _tone in LOG_TONES:
    _TONES.setdefault(_tone, _TONES["neutral"])


class LogOverlay:
    """置顶的局内日志窗口；可拖动、可调整大小、可清空或单独关闭。"""

    def __init__(self, *, master=None, x: int = 620, y: int = 40,
                 width: int = 560, height: int = 360,
                 max_lines: int = 800, alpha: float = 0.93):
        _prepare_tcl_env()
        import tkinter as tk
        import tkinter.font as tkfont

        self._tk = tk
        self._closed = False
        self._queue: queue.Queue[LogLine] = queue.Queue()
        self.max_lines = max(100, int(max_lines))
        self._line_count = 0
        self._width = max(320, int(width))
        self._height = max(160, int(height))
        self._drag_origin: tuple[int, int, int, int] | None = None
        self._resize_origin: tuple[int, int, int, int] | None = None

        if master is None:
            self._owns_root = True
            self.root = tk.Tk()
            master = self.root
        else:
            self._owns_root = False
            self.root = master

        self.window = tk.Toplevel(master)
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", float(alpha))
        self.window.configure(bg="#0e131a")
        self.window.geometry(
            f"{self._width}x{self._height}+{int(x)}+{int(y)}")

        family = "Microsoft YaHei UI"
        self._title_font = tkfont.Font(root=master, family=family, size=10,
                                       weight="bold")
        self._text_font = tkfont.Font(root=master, family=family, size=9)
        self._hint_font = tkfont.Font(root=master, family=family, size=8)

        outer = tk.Frame(self.window, bg="#0e131a", highlightbackground="#303b4d",
                         highlightthickness=1)
        outer.pack(fill="both", expand=True)

        header = tk.Frame(outer, bg="#141b24", padx=10, pady=5)
        header.pack(fill="x")
        title = tk.Label(header, text="雀魂眼 · 局内日志", font=self._title_font,
                         fg="#9fb3c8", bg="#141b24", anchor="w")
        title.pack(side="left")
        self._count = tk.Label(header, text="0 条", font=self._hint_font,
                               fg="#4f5d70", bg="#141b24")
        self._count.pack(side="left", padx=(10, 0))

        close_btn = tk.Label(header, text="×", font=self._title_font,
                             fg="#9aa7b8", bg="#141b24", cursor="hand2", padx=6)
        close_btn.pack(side="right")
        clear_btn = tk.Label(header, text="清空", font=self._hint_font,
                             fg="#9aa7b8", bg="#141b24", cursor="hand2", padx=6)
        clear_btn.pack(side="right")
        close_btn.bind("<Button-1>", lambda _e: self.close())
        clear_btn.bind("<Button-1>", lambda _e: self.clear())
        for widget in (close_btn, clear_btn):
            widget.bind("<Enter>", lambda _e, w=widget: w.configure(fg="#e6edf3"))
            widget.bind("<Leave>", lambda _e, w=widget: w.configure(fg="#9aa7b8"))

        # 标题栏拖动；按钮不在这些控件里，不会误触发拖动。
        for widget in (header, title, self._count):
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)

        body = tk.Frame(outer, bg="#0b1016")
        body.pack(fill="both", expand=True)
        self._text = tk.Text(
            body, bg="#0b1016", fg="#c9d1d9", insertbackground="#c9d1d9",
            relief="flat", borderwidth=0, highlightthickness=0,
            font=self._text_font, wrap="char", state="disabled",
            padx=10, pady=8, cursor="arrow", selectbackground="#264f78")
        scrollbar = tk.Scrollbar(body, command=self._text.yview, width=12)
        self._text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._text.pack(side="left", fill="both", expand=True)
        for tone, color in _TONES.items():
            self._text.tag_configure(tone, foreground=color)
        self._text.tag_configure("stamp", foreground="#4f5d70")

        footer = tk.Frame(outer, bg="#0e131a")
        footer.pack(fill="x")
        hint = tk.Label(footer, text="自动滚动到最新 · 拖动标题栏移动 · 右下角调整大小",
                        font=self._hint_font, fg="#4f5d70", bg="#0e131a", anchor="w")
        hint.pack(side="left", padx=10, pady=2)
        self._grip = tk.Label(footer, text="◢", font=self._hint_font,
                              fg="#5c6a7d", bg="#0e131a", cursor="size_nw_se")
        self._grip.pack(side="right", padx=(0, 4))
        self._grip.bind("<ButtonPress-1>", self._resize_start)
        self._grip.bind("<B1-Motion>", self._resize_move)

        self.window.update_idletasks()
        self.excluded = exclude_from_capture(self.window)
        self.window.after(80, self._poll)

    # -- 拖动 -------------------------------------------------------------
    def _drag_start(self, event) -> None:
        self._drag_origin = (event.x_root, event.y_root,
                             self.window.winfo_x(), self.window.winfo_y())

    def _drag_move(self, event) -> None:
        if self._drag_origin is None:
            return
        x0, y0, wx, wy = self._drag_origin
        self.window.geometry(
            f"+{wx + event.x_root - x0}+{wy + event.y_root - y0}")

    def _resize_start(self, event) -> None:
        self._resize_origin = (event.x_root, event.y_root,
                               self._width, self._height)

    def _resize_move(self, event) -> None:
        if self._resize_origin is None:
            return
        x0, y0, w0, h0 = self._resize_origin
        self._width = max(320, w0 + event.x_root - x0)
        self._height = max(160, h0 + event.y_root - y0)
        self.window.geometry(
            f"{self._width}x{self._height}"
            f"+{self.window.winfo_x()}+{self.window.winfo_y()}")

    # -- 日志输入 ---------------------------------------------------------
    def push(self, line: LogLine) -> None:
        if not self._closed:
            self._queue.put(line)

    def push_many(self, lines) -> None:
        for line in lines:
            self.push(line)

    def clear(self) -> None:
        if self._closed:
            return
        try:
            self._text.configure(state="normal")
            self._text.delete("1.0", "end")
            self._text.configure(state="disabled")
            self._line_count = 0
            self._count.configure(text="0 条")
        except Exception:
            pass

    def _at_bottom(self) -> bool:
        try:
            return self._text.yview()[1] >= 0.999
        except Exception:
            return True

    def _append(self, batch: list[LogLine]) -> None:
        text = self._text
        at_bottom = self._at_bottom()
        text.configure(state="normal")
        for line in batch:
            text.insert("end", f"{float(line.t):8.1f}s  ", ("stamp",))
            tone = line.tone if line.tone in _TONES else "neutral"
            body = " ".join(str(line.text).splitlines())
            text.insert("end", f"{body}\n", (tone,))
            self._line_count += 1
        if self._line_count > self.max_lines:
            over = self._line_count - self.max_lines
            text.delete("1.0", f"{over + 1}.0")
            self._line_count = self.max_lines
        text.configure(state="disabled")
        if at_bottom:
            text.see("end")
        self._count.configure(text=f"{self._line_count} 条")

    def _poll(self) -> None:
        if self._closed:
            return
        batch: list[LogLine] = []
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            self._append(batch)
        try:
            self.window.after(80, self._poll)
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.window.destroy()
        except Exception:
            pass
        if self._owns_root:
            try:
                self.root.destroy()
            except Exception:
                pass
