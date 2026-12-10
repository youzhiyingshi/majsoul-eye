"""验收脚本 t03 —— 窗口查找。

你的 `winfind.py` 必须让这个脚本全绿，才允许进入 L04。

跑法（在 majsoul-eye 目录下，**游戏必须开着**）：

    python tests/t03_winfind.py

检查 9 项。全 PASS 退出码 0。
"""

from __future__ import annotations

import ctypes
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "out" / "t03"
_failures: list[str] = []


def check(label: str, fn) -> None:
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


def screen_sizes() -> tuple[tuple[int, int], tuple[int, int]]:
    """返回 (物理, 逻辑) 两套屏幕尺寸。"""
    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    dc = user32.GetDC(0)
    try:
        physical = (gdi32.GetDeviceCaps(dc, 118), gdi32.GetDeviceCaps(dc, 117))
    finally:
        user32.ReleaseDC(0, dc)
    logical = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
    return physical, logical


def main() -> int:
    print("=" * 72)
    print("t03 · 窗口查找验收")
    print("=" * 72)

    print("\n[0] 找到 winfind.py 了吗")
    if not (ROOT / "winfind.py").exists():
        print("  FAIL  majsoul-eye/winfind.py 不存在")
        print("\n  → 先读 lessons/L03_winfind.md，从「侦察脚本」开始写。")
        return 1
    print("  PASS  winfind.py 存在")

    # 注意：必须在任何截图之前 import，才能确认 DPI 感知是在"第一时间"声明的
    import winfind  # noqa: E402

    print("\n[1] 接口")
    check("有 list_windows 函数", lambda: callable(getattr(winfind, "list_windows", None)) or False)
    check("有 find_majsoul 函数", lambda: callable(getattr(winfind, "find_majsoul", None)) or False)
    if _failures:
        _report()
        return 1

    # ---- DPI 感知 --------------------------------------------------------- #
    print("\n[2] DPI 感知")
    physical, logical = screen_sizes()
    check(
        "import winfind 后进程已声明 DPI 感知",
        lambda: (
            logical == physical,
            f"逻辑 {logical} vs 物理 {physical}"
            + ("" if logical == physical else " ← 逻辑≠物理，说明没声明"),
        )[0],
    )

    # ---- list_windows ----------------------------------------------------- #
    print("\n[3] list_windows() 的返回")
    wins = winfind.list_windows()
    check("返回 list", lambda: (isinstance(wins, list), f"{type(wins).__name__}")[0])
    check("非空", lambda: (len(wins) > 0, f"{len(wins)} 个窗口")[0])
    if not isinstance(wins, list) or not wins:
        _report()
        return 1

    required = ("hwnd", "title", "process", "left", "top", "right", "bottom")
    first = wins[0]
    check(
        "元素有全部必需字段",
        lambda: (
            all(hasattr(first, f) for f in required),
            ", ".join(f for f in required if not hasattr(first, f)) or "齐了",
        )[0],
    )
    check(
        "有 width / height",
        lambda: (hasattr(first, "width") and hasattr(first, "height")) or False,
    )

    print("\n[4] 窗口数据健全性")
    check(
        "所有窗口宽高都 > 0",
        lambda: (
            all(w.width > 0 and w.height > 0 for w in wins),
            f"最小的 {min(w.width for w in wins)}x{min(w.height for w in wins)}",
        )[0],
    )
    with_proc = sum(1 for w in wins if getattr(w, "process", ""))
    check(
        "绝大多数窗口能拿到进程名",
        lambda: (with_proc >= len(wins) * 0.8, f"{with_proc}/{len(wins)}")[0],
    )

    # ---- find_majsoul ----------------------------------------------------- #
    print("\n[5] find_majsoul()")
    game = winfind.find_majsoul()
    if game is None:
        print("  FAIL  没找到雀魂窗口")
        print("        请确认：① Steam 版正在运行  ② 窗口没有最小化")
        print(f"        当前可见窗口 {len(wins)} 个，标题如下：")
        for w in wins[:15]:
            print(f"          [{w.process}] {w.title!r}")
        _failures.append("没找到雀魂窗口")
        _report()
        return 1
    print(f"  PASS  找到窗口：{game.title!r}  [{game.process}]  {game.width}x{game.height}")

    check(
        "进程名是 Jantama_MahjongSoul.exe",
        lambda: ("jantama" in game.process.lower(), game.process)[0],
    )

    # ---- 尺寸合理性 ------------------------------------------------------- #
    print("\n[6] 客户区几何")
    check(
        "客户区尺寸合理",
        lambda: (game.width >= 640 and game.height >= 360, f"{game.width}x{game.height}")[0],
    )

    # 屏幕基准：声明了感知就用物理，没声明就用逻辑 —— 要和 window 的坐标系保持一致，
    # 否则会把"坐标系统一"的问题误报成"窗口越界"。
    aware = logical == physical
    basis = physical if aware else logical
    check(
        f"客户区在屏幕范围内（基准：{'物理' if aware else '逻辑'} {basis}）",
        lambda: (
            game.left >= 0
            and game.top >= 0
            and game.right <= basis[0]
            and game.bottom <= basis[1],
            f"({game.left},{game.top})-({game.right},{game.bottom})",
        )[0],
    )
    if game.right > basis[0] or game.bottom > basis[1]:
        print(f"        超出屏幕 {game.right - basis[0]:+d}x{game.bottom - basis[1]:+d} 像素")
        print("        这会让截图抓不全（屏幕外的部分是黑的）。先把窗口调成适配屏幕再测。")

    if game.height:
        ratio = game.width / game.height
        print(f"        宽高比 {ratio:.4f}（16:9 = {16 / 9:.4f}）")
        if abs(ratio - 16 / 9) > 0.02:
            print("        注意：不是 16:9。画面会被拉伸 —— L06 的 resize + 黑边检测要处理。")

    # ---- 截图验证 --------------------------------------------------------- #
    print("\n[7] 按算出来的 bbox 截图")
    from PIL import ImageGrab, ImageStat

    OUT.mkdir(parents=True, exist_ok=True)
    img = ImageGrab.grab(bbox=game.bbox, all_screens=False).convert("RGB")
    check(
        "截图尺寸等于客户区尺寸",
        lambda: (img.size == (game.width, game.height), f"{img.size}")[0],
    )

    stat = ImageStat.Stat(img)
    mean = sum(stat.mean) / 3
    extremas = img.getextrema()
    spread = max(mx - mn for mn, mx in extremas)
    print(f"        平均亮度 {mean:.1f} / 255，通道最大跨度 {spread}")

    check(
        "不是纯色图（ClientToScreen 算对了 / 不是独占全屏）",
        lambda: (
            spread > 20,
            "纯色" if spread <= 20 else "有内容",
        )[0],
    )

    shot = OUT / "t03_window.png"
    img.save(shot)
    print(f"        已存 {shot.name} —— 打开看一眼，是不是完整的雀魂画面")

    _report()
    if _failures:
        if "不是纯色图" in _failures:
            print("\n  纯色图的两种可能：")
            print("    a) 客户区坐标算错了（忘了 ClientToScreen）→ 截到了屏幕外的空白区")
            print("    b) 游戏在独占全屏模式 → BitBlt 抓不到，改成'无边框窗口'再试")
        return 1
    print("\n全部通过。可以进 L04 了。")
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
