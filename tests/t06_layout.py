"""验收脚本 t06 —— 归一化与 ROI 定义。

纯单元测试，**不需要游戏开着**。

    python tests/t06_layout.py
"""

from __future__ import annotations

import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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


def close(a, b, tol=1e-6) -> bool:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


def main() -> int:
    print("=" * 72)
    print("t06 · 归一化与 ROI 验收")
    print("=" * 72)

    print("\n[0] 找到 layout.py 了吗")
    if not (ROOT / "layout.py").exists():
        print("  FAIL  majsoul-eye/layout.py 不存在")
        print("\n  → 先读 lessons/L06_normalize_roi.md。")
        return 1
    print("  PASS  layout.py 存在")

    import layout  # noqa: E402
    from PIL import Image  # noqa: E402

    print("\n[1] 接口")
    check("有 Rect", lambda: callable(getattr(layout, "Rect", None)) or False)
    check("有 normalize", lambda: callable(getattr(layout, "normalize", None)) or False)
    check(
        "CANONICAL == (1280, 720)",
        lambda: (tuple(getattr(layout, "CANONICAL", ())) == (1280, 720), str(getattr(layout, "CANONICAL", None)))[0],
    )
    if _failures:
        _report()
        return 1

    Rect = layout.Rect

    # ---- Rect.to_pixels --------------------------------------------------- #
    print("\n[2] Rect.to_pixels")
    r = Rect(0.1, 0.2, 0.3, 0.4)
    check(
        "Rect(0.1,0.2,0.3,0.4).to_pixels(1280,720) == (128,144,512,432)",
        lambda: (r.to_pixels(1280, 720) == (128, 144, 512, 432), str(r.to_pixels(1280, 720)))[0],
    )
    r2 = Rect(0.25, 0.5, 0.5, 0.25)
    check(
        "Rect(0.25,0.5,0.5,0.25).to_pixels(1280,720) == (320,360,960,540)",
        lambda: (r2.to_pixels(1280, 720) == (320, 360, 960, 540), str(r2.to_pixels(1280, 720)))[0],
    )
    px = r.to_pixels(1280, 720)
    check("宽 = right - left", lambda: (px[2] - px[0] == round(0.3 * 1280), str(px[2] - px[0]))[0])

    # ---- Rect.sub --------------------------------------------------------- #
    print("\n[3] Rect.sub")
    half = r.sub(0.0, 0.0, 0.5, 0.5)
    check(
        "r.sub(0,0,0.5,0.5) 的 x/y/w/h == (0.1, 0.2, 0.15, 0.2)",
        lambda: (
            close((half.x, half.y, half.w, half.h), (0.1, 0.2, 0.15, 0.2)),
            f"({half.x:.4f}, {half.y:.4f}, {half.w:.4f}, {half.h:.4f})",
        )[0],
    )
    check(
        "sub 的结果是 Rect 类型",
        lambda: (isinstance(half, Rect), type(half).__name__)[0],
    )

    # ---- Rect.cell -------------------------------------------------------- #
    print("\n[4] Rect.cell")
    c11 = r.cell(1, 1, 2, 2)
    check(
        "r.cell(1,1,2,2) 的 x/y/w/h == (0.25, 0.4, 0.15, 0.2)",
        lambda: (
            close((c11.x, c11.y, c11.w, c11.h), (0.25, 0.4, 0.15, 0.2)),
            f"({c11.x:.4f}, {c11.y:.4f}, {c11.w:.4f}, {c11.h:.4f})",
        )[0],
    )
    c00 = r.cell(0, 0, 2, 2)
    check(
        "cell(0,0) 与 cell(1,1) 不重叠",
        lambda: (
            c00.x + c00.w <= c11.x + 1e-9 and c00.y + c00.h <= c11.y + 1e-9,
            f"c00 右下 = ({c00.x + c00.w:.3f}, {c00.y + c00.h:.3f})",
        )[0],
    )
    c_last = r.cell(13, 0, 14, 1)
    check(
        "14 等分的最后一格不越界",
        lambda: (
            c_last.x + c_last.w <= r.x + r.w + 1e-9,
            f"右边界 {c_last.x + c_last.w:.6f} vs {r.x + r.w:.6f}",
        )[0],
    )

    # ---- normalize -------------------------------------------------------- #
    print("\n[5] normalize")
    for src in [(1920, 1080), (1600, 900), (1280, 720), (2560, 1440), (3840, 2160)]:
        img = Image.new("RGB", src, (30, 40, 50))
        out = layout.normalize(img)
        check(
            f"{src[0]}x{src[1]} → 1280x720",
            lambda o=out: (o.size == (1280, 720), str(o.size))[0],
        )
    check(
        "输出模式是 RGB",
        lambda: (
            layout.normalize(Image.new("RGBA", (1920, 1080))).mode == "RGB",
            layout.normalize(Image.new("RGBA", (1920, 1080))).mode,
        )[0],
    )

    # ---- 区域常量 --------------------------------------------------------- #
    print("\n[6] 区域常量")
    regions = {
        name: obj
        for name, obj in vars(layout).items()
        if isinstance(obj, Rect) and not name.startswith("_")
    }
    check("至少定义了 8 个区域", lambda: (len(regions) >= 8, f"{len(regions)} 个")[0])

    bad = []
    for name, rr in regions.items():
        if not (0 <= rr.x <= 1 and 0 <= rr.y <= 1):
            bad.append(f"{name} 原点越界 ({rr.x:.3f}, {rr.y:.3f})")
        if not (0 < rr.w <= 1 and 0 < rr.h <= 1):
            bad.append(f"{name} 尺寸非法 w={rr.w:.3f} h={rr.h:.3f}")
        if rr.x + rr.w > 1.0001 or rr.y + rr.h > 1.0001:
            bad.append(f"{name} 右下越界 ({rr.x + rr.w:.3f}, {rr.y + rr.h:.3f})")
    check("所有区域都在 [0,1] 内且不越界", lambda: (not bad, "; ".join(bad[:5]) or "全部正常")[0])

    if "SELF_HAND" in regions:
        hand = regions["SELF_HAND"]
        px = hand.to_pixels(1280, 720)
        print(f"        SELF_HAND 像素: {px}  单张牌宽约 {(px[2]-px[0])/14:.1f}px")
        check(
            "手牌区单张牌宽 ≥ 24 像素（识别需要的最低分辨率）",
            lambda: (((px[2] - px[0]) / 14) >= 24, f"{(px[2]-px[0])/14:.1f}px")[0],
        )
    else:
        print("  FAIL  没有定义 SELF_HAND")
        _failures.append("没有 SELF_HAND")

    _report()
    if _failures:
        return 1
    print("\n逻辑全对。接下来打开 out/calib.png，用眼睛验「框准不准」。")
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
