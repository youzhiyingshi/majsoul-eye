# winfind.py
from dataclasses import dataclass
from pathlib import Path
import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_dpi_enabled = False
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# 回调类型定义
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


@dataclass(frozen=True)
class Window:
    hwnd: int
    title: str
    class_name: str
    process: str  # 可执行文件名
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
        return (self.left, self.top, self.right, self.bottom)


def enable_dpi_awareness() -> None:
    """进程只需成功设置一次，重复调用 Windows API 会报拒绝访问。"""
    global _dpi_enabled
    if _dpi_enabled:
        return
    try:
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        ok = user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        if ok:
            _dpi_enabled = True
            return
        print("[warn] SetProcessDpiAwarenessContext 返回失败")
    except Exception as exc:
        print(f"[warn] SetProcessDpiAwarenessContext 异常: {exc}")

    try:
        user32.SetProcessDPIAware.restype = wintypes.BOOL
        ok = user32.SetProcessDPIAware()
        if ok:
            _dpi_enabled = True
            return
        print("[warn] SetProcessDPIAware 返回失败")
    except Exception as exc:
        print(f"[warn] SetProcessDPIAware 异常: {exc}")



# import 时自动开启 DPI 感知
enable_dpi_awareness()


def _get_class_name(hwnd: wintypes.HWND) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _get_process_name(hwnd: wintypes.HWND) -> str:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        ok = kernel32.QueryFullProcessImageNameW(
            hproc, 0, buf, ctypes.byref(size)
        )
        if ok:
            return Path(buf.value).name
        return ""
    finally:
        kernel32.CloseHandle(hproc)


def _get_client_screen_bounds(hwnd: wintypes.HWND) -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    l = origin.x
    t = origin.y
    r = origin.x + rect.right
    b = origin.y + rect.bottom
    return l, t, r, b


def list_windows(min_width: int = 200, min_height: int = 200) -> list[Window]:
    result: list[Window] = []

    def callback(hwnd: wintypes.HWND, _lparam: wintypes.LPARAM) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True

        title_len = user32.GetWindowTextLengthW(hwnd)
        if title_len <= 0:
            return True
        title_buf = ctypes.create_unicode_buffer(title_len + 1)
        user32.GetWindowTextW(hwnd, title_buf, title_len + 1)
        title = title_buf.value

        l, t, r, b = _get_client_screen_bounds(hwnd)
        w = r - l
        h = b - t
        if w < min_width or h < min_height:
            return True

        cls_name = _get_class_name(hwnd)
        proc_name = _get_process_name(hwnd)

        win = Window(
            hwnd=int(hwnd),
            title=title,
            class_name=cls_name,
            process=proc_name,
            left=l,
            top=t,
            right=r,
            bottom=b,
        )
        result.append(win)
        return True

    # 保存回调引用，防止被 GC 回收
    cb = WNDENUMPROC(callback)
    user32.EnumWindows(cb, 0)
    return result


def find_majsoul() -> Window | None:
    windows = list_windows()
    # 优先匹配 Steam 版进程名
    for w in windows:
        if w.process.lower() == "Jantama_MahjongSoul.exe".lower():
            return w
    # 兜底：标题就是雀魂（注意别匹配到浏览器里标题带"雀魂"的网页，
    # 实测 DSH 自己的标签页标题就叫「雀魂事件流视觉识别 …」，一匹配就把浏览器抓成雀魂了）
    for w in windows:
        t = w.title.strip()
        if t.startswith("雀魂") and len(t) <= 14 and "Chromium" not in t and "Chrome" not in w.class_name:
            return w
    return None


if __name__ == "__main__":
    # 简单自测
    for w in list_windows():
        print(f"hwnd={w.hwnd:10d} | proc={w.process:<40} | title={w.title}")
    ms = find_majsoul()
    print("\nfind_majsoul result:", ms)
