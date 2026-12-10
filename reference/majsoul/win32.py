"""最小 Win32 窗口查询封装。

只封装本项目用到的 6 个 API，不引入 pywin32 / pygetwindow 这类额外依赖。
理由：这个项目最终要跟着游戏版本跑很久，依赖越少越好维护。

所有坐标都是 **物理像素**（不是"缩放后的逻辑像素"）。
前提是调用过 enable_dpi_awareness()，否则 125% 缩放下你会看到
窗口矩形和截图对不上——这是 Windows 视觉项目的第一号坑。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


# --------------------------------------------------------------------------- #
# DPI
# --------------------------------------------------------------------------- #
def enable_dpi_awareness() -> None:
    """声明本进程"按物理像素思考"。

    必须在创建任何窗口、调用任何截屏 API **之前** 调用，且只需调用一次。

    背景：Windows 在 125% / 150% 缩放下会对未声明 DPI 感知的进程撒谎——
    GetClientRect 返回 1536x864，实际像素是 1920x1080；ImageGrab 截出来的
    图也是 1920x1080。两边坐标系不一致，框就会画歪。
    """
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE（Win8.1+，多显示器不同缩放也正确）
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    except (OSError, AttributeError):
        user32.SetProcessDPIAware()  # 老系统退化方案


# --------------------------------------------------------------------------- #
# 窗口信息
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Window:
    """一个可见的顶层窗口，附带 **客户区** 在屏幕上的物理像素矩形。

    客户区 = 去掉标题栏和边框、真正画游戏画面的那块（截屏就截这块）。
    """

    hwnd: int
    title: str
    class_name: str
    process: str
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(left, top, right, bottom)，直接喂给 PIL.ImageGrab.grab(bbox=...)。"""
        return (self.left, self.top, self.right, self.bottom)

    def __str__(self) -> str:
        return (
            f"[{self.process}] {self.title!r} "
            f"client={self.width}x{self.height} @({self.left},{self.top})"
        )


def _process_name(hwnd: int) -> str:
    """取窗口所属进程的可执行文件名（不含路径）。失败返回空串。"""
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    if pid.value == 0:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _client_bbox(hwnd: int) -> tuple[int, int, int, int]:
    """客户区矩形，换算到屏幕坐标。"""
    rect = wintypes.RECT()
    user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect))
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin))
    return (
        origin.x,
        origin.y,
        origin.x + rect.right,
        origin.y + rect.bottom,
    )


def list_windows(*, min_width: int = 200, min_height: int = 200) -> list[Window]:
    """枚举所有可见、带标题、尺寸够大的顶层窗口。"""
    found: list[Window] = []

    def _callback(hwnd, _lparam) -> bool:
        try:
            if not user32.IsWindowVisible(wintypes.HWND(hwnd)):
                return True
            length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
            if length == 0:
                return True

            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(wintypes.HWND(hwnd), title, length + 1)

            cls = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(wintypes.HWND(hwnd), cls, 256)

            left, top, right, bottom = _client_bbox(hwnd)
            if right - left < min_width or bottom - top < min_height:
                return True

            found.append(
                Window(
                    hwnd=int(hwnd),
                    title=title.value,
                    class_name=cls.value,
                    process=_process_name(hwnd),
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                )
            )
        except Exception:
            # 枚举过程中窗口可能刚好被销毁，忽略即可
            pass
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    return found


def find_window(*, process_name: str | None = None, title_contains: str | None = None) -> Window | None:
    """按进程名或标题子串找窗口（不区分大小写）。

    雀魂 Steam 版的进程名是 `Jantama_MahjongSoul.exe`。
    """
    proc = process_name.lower() if process_name else None
    title = title_contains.lower() if title_contains else None

    for win in list_windows(min_width=400, min_height=300):
        if proc is not None and win.process.lower() != proc:
            continue
        if title is not None and title not in win.title.lower():
            continue
        return win
    return None
