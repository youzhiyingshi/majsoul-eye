import ctypes
import sys

if "--aware" in sys.argv:
    ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)

user32 = ctypes.WinDLL("user32")
gdi32 = ctypes.WinDLL("gdi32")

# 逻辑：进程视角的屏幕宽高
logic_w = user32.GetSystemMetrics(0)      # SM_CXSCREEN
logic_h = user32.GetSystemMetrics(1)      # SM_CYSCREEN

# 物理：真实发光点数
dc = user32.GetDC(0)
phys_w = gdi32.GetDeviceCaps(dc, 118)    # DESKTOPHORZRES
phys_h = gdi32.GetDeviceCaps(dc, 117)    # DESKTOPVERTRES
user32.ReleaseDC(0, dc)         # 用完要还

print(f"逻辑宽 × 逻辑高：{logic_w} × {logic_h}")
print(f"物理宽 × 物理高：{phys_w} × {phys_h}")
print(f"缩放：{phys_h / logic_h}")