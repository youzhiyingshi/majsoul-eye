"""Step 0 —— 验证环境：能不能抓到屏幕 / 能不能找到雀魂窗口。

跑法（在 majsoul-eye 目录下）：

    python step0_capture.py

它会做五件事：
    1. 打印本机 Python 情况
    2. 列出所有可见窗口（确认程序能看见雀魂）
    3. 全屏截一张，存到 out/step0_full.png
    4. 找到雀魂就单独截客户区，存到 out/step0_window.png
    5. 连续抓 30 帧，报告平均耗时

看到 out/ 里有图、并且"找到雀魂窗口"打出坐标，就算过了。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Windows 控制台默认是 GBK，遇到特殊符号会直接抛 UnicodeEncodeError 崩掉。
# 这一行把它切到 UTF-8；配合 Windows Terminal 显示中文才正常。
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from majsoul.capture import Capture  # noqa: E402
from majsoul.win32 import enable_dpi_awareness, list_windows  # noqa: E402

OUT = Path(__file__).parent / "out"


def main() -> int:
    enable_dpi_awareness()
    OUT.mkdir(exist_ok=True)

    print("=" * 70)
    print(f"Python {sys.version.split()[0]}  @ {sys.executable}")
    print("=" * 70)

    # ---- 1. 看看有哪些窗口 ------------------------------------------------ #
    windows = list_windows(min_width=400, min_height=300)
    print(f"\n[1] 可见顶层窗口 {len(windows)} 个：")
    for win in windows:
        print(f"    {win}")

    # ---- 2. 找雀魂 -------------------------------------------------------- #
    print("\n[2] 查找雀魂窗口 ...")
    majsoul = Capture.find_majsoul()
    if majsoul is None:
        print("    [--] 没找到。请先启动雀魂（Steam 版），并保持窗口可见（不要最小化）。")
    else:
        print(f"    [OK] {majsoul}")
        if majsoul.width * 9 != majsoul.height * 16:
            ratio = majsoul.width / majsoul.height
            print(f"    [!!] 客户区不是正好 16:9（当前 {ratio:.3f}），归一化坐标要按实际校准")

    # ---- 3. 全屏截图 ------------------------------------------------------ #
    print("\n[3] 全屏截图 ...")
    cap_full = Capture.fullscreen()
    frame = cap_full.grab()
    path = frame.save(OUT / "step0_full.png")
    print(f"    [OK] {frame.width}x{frame.height} -> {path}")

    # ---- 4. 窗口截图 ------------------------------------------------------ #
    if majsoul is not None:
        print("\n[4] 雀魂客户区截图 ...")
        frame_w = Capture.from_window(majsoul).grab()
        path = frame_w.save(OUT / "step0_window.png")
        print(f"    [OK] {frame_w.width}x{frame_w.height} -> {path}")
        print("    （如果这张图是纯黑，说明窗口被别的窗口挡住了 —— BitBlt 的固有限制）")
    else:
        print("\n[4] 跳过窗口截图（没找到雀魂）")

    # ---- 5. 测速 ---------------------------------------------------------- #
    print("\n[5] 连续抓 30 帧测速 ...")
    cap = Capture.from_window(majsoul) if majsoul else cap_full
    t_start = time.perf_counter()
    for _ in range(30):
        cap.grab()
    total = (time.perf_counter() - t_start) * 1000
    print(f"    总计 {total:.0f} ms，单帧平均 {total / 30:.1f} ms，约 {1000 / (total / 30):.0f} fps")
    print("    参考值：PIL/BitBlt 后端 20~35ms 属正常；换 dxcam 可到 3~5ms。")

    print("\n完成。下一步：python step1_live.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
