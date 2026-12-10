"""验收脚本 t01 —— 截图。

你的 `screenshot.py` 必须让这个脚本全绿，才允许进入第二课。

跑法（在 majsoul-eye 目录下）：

    python tests/t01_screenshot.py

它会 import 你写的 screenshot.py，检查 8 件事。全 PASS 退出码 0，有 FAIL 退出码 1。
"""

from __future__ import annotations

import ctypes
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "out" / "t01"

_failures: list[str] = []


def check(label: str, fn) -> None:
    """跑一项检查。fn 抛异常即 FAIL，返回 False 也算 FAIL。"""
    try:
        ok = fn()
    except Exception:
        print(f"  FAIL  {label}")
        for line in traceback.format_exc().strip().splitlines()[-3:]:
            print(f"        {line}")
        _failures.append(label)
        return
    if ok is False:
        print(f"  FAIL  {label}")
        _failures.append(label)
    else:
        detail = f"  ({ok})" if isinstance(ok, str) else ""
        print(f"  PASS  {label}{detail}")


def main() -> int:
    print("=" * 72)
    print("t01 · 截图验收")
    print("=" * 72)

    # ---- 0. 模块存在吗 ---------------------------------------------------- #
    print("\n[0] 找到 screenshot.py 了吗")
    if not (ROOT / "screenshot.py").exists():
        print("  FAIL  majsoul-eye/screenshot.py 不存在")
        print("\n  → 先读 lessons/L01_screenshot.md，再回来跑这个脚本。")
        return 1
    print("  PASS  screenshot.py 存在")

    import screenshot  # noqa: E402

    # ---- 1. 接口 ---------------------------------------------------------- #
    print("\n[1] 接口")
    check("有 grab 函数", lambda: callable(getattr(screenshot, "grab", None)) or False)
    check("有 grab_rect 函数", lambda: callable(getattr(screenshot, "grab_rect", None)) or False)
    if _failures:
        _report()
        return 1

    from PIL import Image

    # ---- 2. grab 的返回类型和模式 ----------------------------------------- #
    print("\n[2] grab() 的返回")
    img = screenshot.grab()
    check("返回 PIL.Image.Image", lambda: (isinstance(img, Image.Image), f"{type(img).__name__}")[0])
    check("模式是 RGB", lambda: (img.mode == "RGB", img.mode)[0])

    # 屏幕尺寸有三个来源，很容易搞混：
    #   GetSystemMetrics      -> 逻辑像素（DPI 未声明时是 1536x864）
    #   GetDeviceCaps(8/10)   -> 同上（HORZRES/VERTRES）
    #   GetDeviceCaps(118/117)-> 物理像素（DESKTOPHORZRES，1920x1080）
    # PIL 的 ImageGrab 走的是最后一个，也就是 **物理像素**。
    # L02 会专门讲这个坑；这里只检查"和物理屏幕一致"。
    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    dc = user32.GetDC(0)
    phys = (gdi32.GetDeviceCaps(dc, 118), gdi32.GetDeviceCaps(dc, 117))
    logical = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
    check(
        "尺寸等于物理屏幕",
        lambda: (img.size == phys, f"{img.size}, 物理屏 {phys}")[0],
    )
    if logical != phys:
        print(f"        注意：逻辑像素是 {logical}，物理是 {phys}")
        print(f"        说明系统开了 {phys[0] / logical[0]:.0%} 缩放。这个差异就是 L02 的主题。")

    # ---- 3. grab_rect 的坐标约定 ------------------------------------------ #
    print("\n[3] grab_rect(box) 的坐标约定")
    box = (100, 200, 400, 450)  # (left, top, right, bottom)
    rect = screenshot.grab_rect(box)
    want = (box[2] - box[0], box[3] - box[1])
    check(
        f"box={box} 应得到 {want[0]}x{want[1]}",
        lambda: (rect.size == want, f"实际 {rect.size}")[0],
    )
    check("grab_rect 也返回 RGB", lambda: (rect.mode == "RGB", rect.mode)[0])

    # ---- 4. 存盘 ---------------------------------------------------------- #
    print("\n[4] 存盘")
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "t01_full.png"
    img.save(target)
    check("PNG 文件已生成", lambda: target.exists())
    check("文件不是空的", lambda: (target.stat().st_size > 10_000, f"{target.stat().st_size:,} 字节")[0])

    # ---- 5. 测速（只报告，不判定） ---------------------------------------- #
    print("\n[5] 性能参考（不判定，但你要知道自己的数字）")
    n = 30
    t0 = time.perf_counter()
    for _ in range(n):
        screenshot.grab()
    total = (time.perf_counter() - t0) * 1000
    print(f"        {total / n:.1f} ms/帧  ≈ {1000 / (total / n):.0f} fps")

    # ---- 结论 ------------------------------------------------------------ #
    _report()
    if _failures:
        return 1
    print("\n全部通过。可以进 L02 了。")
    return 0


def _report() -> None:
    print("\n" + "-" * 72)
    if _failures:
        print(f"未通过 {len(_failures)} 项：")
        for f in _failures:
            print(f"  · {f}")
    else:
        print("全部通过")


if __name__ == "__main__":
    raise SystemExit(main())
