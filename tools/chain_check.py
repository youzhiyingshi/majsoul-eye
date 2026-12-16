"""串联检查：winfind → screenshot → detect，整条链路在真机上能不能跑通。"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ctypes
from ctypes import wintypes

import detect  # noqa: E402
import layout  # noqa: E402
import screenshot  # noqa: E402
import winfind  # noqa: E402

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

# ① L03：找窗口
win = winfind.find_majsoul()
if win is None:
    print("没找到雀魂窗口，先启动游戏")
    raise SystemExit(1)
print(f"① winfind  : {win.title!r}  {win.width}x{win.height} @({win.left},{win.top})")

# 把游戏切到前台，BitBlt 才抓得到
u = ctypes.WinDLL("user32")
u.ShowWindow(wintypes.HWND(win.hwnd), 9)
u.SetForegroundWindow(wintypes.HWND(win.hwnd))
time.sleep(0.8)

# ② L01：截图（原分辨率，不归一化）
t = time.perf_counter()
img = screenshot.grab_rect(win.bbox)
shot_ms = (time.perf_counter() - t) * 1000
print(f"② screenshot: {img.size}  抓帧 {shot_ms:.1f} ms")

# ③ 检测
t = time.perf_counter()
total = 0
for name in ("SELF_RIVER_ROI", "TOP_RIVER_ROI", "LEFT_RIVER_ROI", "RIGHT_RIVER_ROI"):
    boxes = detect.find_blocks(img, getattr(layout, name))
    total += len(boxes)
    print(f"   {name:15s} {len(boxes):2d} 张")
det_ms = (time.perf_counter() - t) * 1000
print(f"③ detect    : {total} 张，{det_ms:.1f} ms")

print(f"\n端到端: 抓帧 {shot_ms:.0f} + 检测 {det_ms:.0f} = {shot_ms + det_ms:.0f} ms")

img.save(ROOT / "out" / "chain.png")
print("已存 out/chain.png")
