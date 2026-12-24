r"""桌面启动入口：双击运行，不打开终端窗口。

流程：换用本项目的 .venv 解释器 → 导入 run_advisor → 先跑环境自检
（结果写进局内日志窗口和 out/startup_check.log）→ 打开建议 HUD 与日志窗口。

如果系统的 .pyw 关联使用的不是本项目虚拟环境里的 Python，这里会自动用
.venv\Scripts\pythonw.exe 重新启动本文件，保证 torch/OCR 等依赖可用。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _venv_pythonw() -> Path | None:
    path = REPO / ".venv" / "Scripts" / "pythonw.exe"
    return path if path.exists() else None


def _message(title: str, text: str) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x00000010)
    except Exception:
        pass


def main() -> int:
    exe = _venv_pythonw()
    if exe is None:
        _message(
            "雀魂眼 · 无法启动",
            "找不到虚拟环境解释器：\n"
            f"{REPO / '.venv' / 'Scripts' / 'pythonw.exe'}\n\n"
            "请先在项目目录创建 .venv 并安装 requirements.txt。")
        return 1
    if Path(sys.executable).resolve() != exe.resolve():
        subprocess.Popen(
            [str(exe), str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=str(REPO))
        return 0
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from scripts import run_advisor
    return run_advisor.main(["--self-check", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
