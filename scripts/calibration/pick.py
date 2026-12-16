"""pick.py —— 点几下鼠标，直接得到归一化 Rect / Quad。

这是"量坐标"最省事的办法：把归一化后的牌桌显示出来，你点两下（矩形）
或四下（四边形），它把结果按 layout.py 的格式打印出来，你复制粘贴就行。

用法：

    # 量一个 Rect：点 2 下（左上角、右下角）
    python scripts/calibration/pick.py --img out/shot14.png

    # 量一个 Quad：点 4 下（左上、左下、右下、右上 —— 顺序乱点也行，会自动纠正）
    python scripts/calibration/pick.py --img out/shot14.png --quad

    # 不指定 --img 就现抓屏幕
    python scripts/calibration/pick.py

    # 只验算法、不开窗口
    python scripts/calibration/pick.py --img out/shot14.png --selftest

操作：
    左键      加一个点
    右键      清空重点
    Esc / Q   退出
    每次点够数量，结果会打印在终端，同时在图上画出来；之后自动重置，可以连续量多个区域。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

CANONICAL = (1280, 720)


# --------------------------------------------------------------------------- #
# 环境修补：有些 Python 装了但 Tcl/Tk 的路径没配对，tkinter 会报
#   "Can't find a usable init.tcl"
# 原因是 tkinter 去找 <base>/lib/tcl8.6，而实际文件在 <base>/tcl/tcl8.6。
# 这里自动把 TCL_LIBRARY / TK_LIBRARY 指对，用户什么都不用配。
# --------------------------------------------------------------------------- #
def _fix_tcl_path() -> None:
    import os

    if os.environ.get("TCL_LIBRARY"):
        return
    base = Path(sys.base_prefix)
    candidates = [
        base / "tcl" / "tcl8.6",
        base / "tcl" / "tcl8" / "8.6",
        base / "lib" / "tcl8.6",
        base / "tcl" / "tcl9.0",
    ]
    for c in candidates:
        if (c / "init.tcl").exists():
            os.environ["TCL_LIBRARY"] = str(c)
            tkdir = c.parent / c.name.replace("tcl", "tk")
            if tkdir.exists():
                os.environ["TK_LIBRARY"] = str(tkdir)
            return


def _enable_dpi() -> None:
    """声明 DPI 感知，让图像 1:1 显示，点击更准。"""
    import ctypes

    try:
        ctypes.WinDLL("user32").SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 坐标数学（和 GUI 无关，方便自测）
# --------------------------------------------------------------------------- #
def order_quad(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """把 4 个点排成 (左上, 左下, 右下, 右上)。

    做法：按"相对于重心的角度"排序，再把左上角那个点转到最前面，
    最后检查方向，保证是 左上→左下→右下→右上 这一圈。
    """
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    pts = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    # 左上角 = x+y 最小的那个点
    start = min(range(len(pts)), key=lambda i: pts[i][0] + pts[i][1])
    pts = pts[start:] + pts[:start]

    # 此时序列要么是 ul→ll→lr→ur，要么是 ul→ur→lr→ll。用第二个点判断方向：
    # 如果第二个点更靠上（y 更小），说明顺序反了，倒过来（保持 ul 在首位）。
    if len(pts) == 4 and pts[1][1] < pts[3][1]:
        pts = [pts[0], pts[3], pts[2], pts[1]]
    return pts


def rect_from_points(p1, p2, size=CANONICAL) -> str:
    x0, y0 = min(p1[0], p2[0]), min(p1[1], p2[1])
    x1, y1 = max(p1[0], p2[0]), max(p1[1], p2[1])
    W, H = size
    return (
        f"Rect({x0 / W:.4f}, {y0 / H:.4f}, {(x1 - x0) / W:.4f}, {(y1 - y0) / H:.4f})"
        f"    # 像素 ({round(x0)}, {round(y0)}, {round(x1)}, {round(y1)})  "
        f"{round(x1 - x0)}x{round(y1 - y0)}"
    )


def quad_from_points(points, size=CANONICAL) -> str:
    W, H = size
    ul, ll, lr, ur = order_quad(points)
    def n(p):
        return f"({p[0] / W:.4f}, {p[1] / H:.4f})"
    return f"Quad({n(ul)}, {n(ll)}, {n(lr)}, {n(ur)})"


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
class Picker:
    def __init__(self, image, want_quad: bool, scale: float | None):
        _fix_tcl_path()
        _enable_dpi()
        import tkinter as tk

        self.tk = tk
        self.img = image
        self.want = 4 if want_quad else 2
        self.points: list[tuple[float, float]] = []

        sw = self.root_scale(scale)
        self.scale = sw
        vw = int(image.width * sw)
        vh = int(image.height * sw)
        self.vw, self.vh = vw, vh

        from PIL import ImageTk

        self.root = tk.Tk()
        self.root.title(f"pick.py — 点 {self.want} 个点；右键清空；Esc 退出")
        self.canvas = tk.Canvas(self.root, width=vw, height=vh, bg="#111", highlightthickness=0)
        self.canvas.pack()
        self.status = tk.Label(self.root, anchor="w", bg="#111", fg="#5ee7a0",
                               font=("Consolas", 10), text="移动鼠标看坐标，左键取点")
        self.status.pack(fill="x")

        self.photo = ImageTk.PhotoImage(image.resize((vw, vh)))
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Button-3>", self.on_clear)
        self.canvas.bind("<Motion>", self.on_move)
        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.root.bind("<KeyPress-q>", lambda _e: self.root.destroy())

    def root_scale(self, scale: float | None) -> float:
        import tkinter as tk

        probe = tk.Tk()
        sw, sh = probe.winfo_screenwidth(), probe.winfo_screenheight()
        probe.destroy()
        if scale:
            return scale
        return min((sw - 80) / CANONICAL[0], (sh - 160) / CANONICAL[1], 1.0)

    def to_img(self, cx: float, cy: float) -> tuple[float, float]:
        return cx / self.scale, cy / self.scale

    def on_move(self, e):
        x, y = self.to_img(e.x, e.y)
        if 0 <= x < CANONICAL[0] and 0 <= y < CANONICAL[1]:
            self.status.configure(
                text=f"像素 ({x:.0f}, {y:.0f})   归一化 ({x/CANONICAL[0]:.4f}, {y/CANONICAL[1]:.4f})"
                f"    已取 {len(self.points)}/{self.want}"
            )

    def on_clear(self, _e=None):
        self.points.clear()
        self.redraw()
        self.status.configure(text="已清空，重新点")

    def on_click(self, e):
        x, y = self.to_img(e.x, e.y)
        if not (0 <= x < CANONICAL[0] and 0 <= y < CANONICAL[1]):
            return
        self.points.append((x, y))
        self.redraw()
        if len(self.points) >= self.want:
            self.emit()

    def redraw(self):
        self.canvas.delete("mark")
        for i, (x, y) in enumerate(self.points):
            cx, cy = x * self.scale, y * self.scale
            self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5,
                                    outline="#ff3355", width=2, tags="mark")
            self.canvas.create_text(cx + 12, cy - 10, text=str(i), fill="#ffdd00",
                                    font=("Consolas", 12, "bold"), tags="mark")
        if len(self.points) == 2 and not self.want == 4:
            (x0, y0), (x1, y1) = self.points
            self.canvas.create_rectangle(x0 * self.scale, y0 * self.scale,
                                         x1 * self.scale, y1 * self.scale,
                                         outline="#2ec4b6", width=2, tags="mark")
        if len(self.points) == 4:
            pts = order_quad(self.points)
            flat = [c for p in pts for c in (p[0] * self.scale, p[1] * self.scale)]
            self.canvas.create_polygon(flat, outline="#2ec4b6", fill="", width=2, tags="mark")

    def emit(self):
        if self.want == 2:
            print("\n" + rect_from_points(self.points[0], self.points[1]))
        else:
            print("\n" + quad_from_points(self.points))
        print("   （已复制上面的结果粘进 layout.py；继续点可量下一个区域）")
        self.points.clear()
        self.redraw()

    def run(self):
        self.root.mainloop()


def load_image(path: str | None):
    from PIL import Image, ImageGrab

    if path:
        img = Image.open(path).convert("RGB")
    else:
        img = ImageGrab.grab(all_screens=False).convert("RGB")
    if img.size != CANONICAL:
        img = img.resize(CANONICAL, Image.LANCZOS)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="点选测量 ROI")
    ap.add_argument("--img", help="图片路径；省略则抓屏")
    ap.add_argument("--quad", action="store_true", help="量四边形（点 4 下）")
    ap.add_argument("--scale", type=float, default=None, help="显示缩放，默认自动适配屏幕")
    ap.add_argument("--selftest", action="store_true", help="只验坐标数学，不开窗口")
    args = ap.parse_args()

    if args.selftest:
        img = load_image(args.img)
        print(f"图像 {img.size}")
        print("--- Rect 自测 ---")
        print(rect_from_points((162, 617), (959, 705)))
        print("--- Quad 自测（乱序输入，期望 ul,ll,lr,ur）---")
        print(quad_from_points([(900, 300), (600, 130), (880, 130), (700, 300)]))
        print("--- Quad 自测（真正的梯形）---")
        print(quad_from_points([(600, 130), (700, 300), (900, 300), (880, 130)]))
        return 0

    img = load_image(args.img)
    print(f"图像 {img.size}；点 {4 if args.quad else 2} 个点，结果会打印在终端。")
    try:
        Picker(img, args.quad, args.scale).run()
    except Exception as exc:
        print()
        print("!" * 60)
        print(f"窗口打不开：{exc}")
        print("!" * 60)
        print("这台机子的 Tcl/Tk 可能没配好。三个办法，任选一个：")
        print()
        print("  1) 手动指定 Tcl 路径后重跑（PowerShell）：")
        print(r'     $env:TCL_LIBRARY = "D:\python\tcl\tcl8.6"')
        print(r'     $env:TK_LIBRARY  = "D:\python\tcl\tk8.6"')
        print(r'     python scripts\calibration\pick.py --img out\shot.png')
        print()
        print("  2) 改用包围盒测量（不需要 GUI）：")
        print(r'     python scripts\calibration\probe.py --img out\shot.png --no-map --box X0 Y0 X1 Y1')
        print()
        print("  3) 给我说一声，我给你换一个网页版点选工具（浏览器里点）")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
