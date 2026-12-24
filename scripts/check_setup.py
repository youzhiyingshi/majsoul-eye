r"""scripts/check_setup.py —— 真实对局前的环境自检。

    python scripts\check_setup.py

会检查牌面模型、场况 OCR、本地 Mortal 握手、HUD 显示环境和雀魂窗口。
``run_checks()`` 也被 ``run_advisor.py --self-check`` 和桌面启动入口复用：
检查条目以回调逐条输出，最后返回 ``[(level, message)]``。
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from importlib.metadata import version

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def run_checks(*, echo: Callable[[str], None] = print) -> list[tuple[str, str]]:
    """运行全部检查，逐条交给 ``echo`` 输出，返回 ``[(level, message)]``。"""
    results: list[tuple[str, str]] = []

    def item(level: str, msg: str) -> None:
        results.append((level, msg))
        echo(f"[{level}] {msg}")

    echo("=" * 72)
    echo("雀魂眼环境自检")
    echo("=" * 72)
    # 必须在任何 Tk 窗口或截图调用之前设置，避免高 DPI 下坐标错位。
    winfind = None
    try:
        from majsoul_eye.capture import winfind as _winfind
        winfind = _winfind
        winfind.enable_dpi_awareness()
    except Exception:
        pass

    # 1. 关键文件
    from majsoul_eye.paths import REPO_ROOT
    required = [
        REPO_ROOT / "scripts" / "mortal_local.cmd",
        REPO_ROOT / ".vendor" / "python312" / "python.exe",
        REPO_ROOT / ".vendor" / "mortal-s42.pth",
        REPO_ROOT / ".vendor" / "mortal-akagi" / "bot.py",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        item("FAIL", "缺少本地 Mortal 文件：" + ", ".join(str(p) for p in missing))
    else:
        item("PASS", "本地 Mortal 文件和 S42 权重存在")

    # 2. 依赖
    try:
        import numpy, torch, imageio_ffmpeg, rapidocr_onnxruntime  # noqa: F401
        item("PASS", f"依赖模块可用（torch {torch.__version__}）")
    except Exception as exc:
        item("FAIL", f"依赖模块导入失败：{exc}")

    # 3. 牌面分类器
    try:
        from majsoul_eye.vision import classifier
        if classifier.load_classifier().kind == "cnn":
            item("PASS", "牌面 CNN 模型可加载")
        else:
            item("WARN", "未找到 models/tile_cls.pt，当前使用模板匹配。建议先运行 scripts/train_tile_cnn.py")
    except Exception as exc:
        item("FAIL", f"牌面模型加载失败：{exc}")

    # 4. 新安装也必须实际执行两种 OCR 推理。
    installed = "未知"
    try:
        installed = version("rapidocr-onnxruntime")
        from majsoul_eye.vision.field_reader import FieldReader
        FieldReader().check_ocr()
        item("PASS", f"RapidOCR {installed} 场况整图和单行数字实测通过")
    except Exception as exc:
        item("FAIL", f"RapidOCR {installed} 场况识别失败：{exc}。请在项目根目录运行 "
             r".\.venv\Scripts\python.exe -m pip install -r requirements.txt")

    # 5. 本地 Mortal 握手（真实启动一次）
    try:
        from majsoul_eye.protocol import RoundHeader
        from majsoul_eye.state.live_session import LiveSession
        base = ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
                "E", "E", "F", "F")
        header = RoundHeader(dora_marker="1s", oya=0,
                             tehais=(base,) + (("?",) * 13,) * 3)
        with LiveSession.start_local(header, timeout=120):
            pass
        item("PASS", "本地 S42 Mortal 启动与 start_kyoku 握手成功")
    except Exception as exc:
        item("FAIL", f"本地 Mortal 启动失败：{exc}")

    # 6. Tkinter / Tcl
    try:
        from majsoul_eye.ui.overlay import _prepare_tcl_env
        _prepare_tcl_env()
        import tkinter as tk
        existing = getattr(tk, "_default_root", None)
        if existing is not None:
            # 启动入口已经开了自检进度窗；直接验证这个 Tk 还活着即可，
            # 不另建第二个根窗口。
            existing.update()
        else:
            root = tk.Tk()
            root.withdraw()
            root.update()
            root.destroy()
        item("PASS", "HUD 的 Tkinter/Tcl 环境可用")
    except Exception as exc:
        item("FAIL", f"HUD 环境不可用：{exc}")

    # 7. 窗口
    try:
        if winfind is None:
            from majsoul_eye.capture import winfind
        win = winfind.find_majsoul()
        if win is None:
            item("WARN", "当前没有找到雀魂窗口；启动游戏后再运行即可检测")
        else:
            w = int(win.bbox[2] - win.bbox[0])
            h = int(win.bbox[3] - win.bbox[1])
            if (w, h) == (1920, 1080):
                item("PASS", f"找到雀魂窗口，分辨率 {w}×{h}")
            else:
                item("WARN", f"雀魂窗口为 {w}×{h}，需要 1920×1080")
    except Exception as exc:
        item("WARN", f"窗口检测失败：{exc}")

    return results


def summarize(results: Iterable[tuple[str, str]]) -> tuple[int, str]:
    """返回 (失败项数, 汇总文案)。"""
    rows = list(results)
    failed = sum(1 for level, _ in rows if level == "FAIL")
    return failed, f"结果：{len(rows) - failed} 项通过/警告，{failed} 项失败"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    results = run_checks()
    failed, summary = summarize(results)
    print("-" * 72)
    print(summary)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
