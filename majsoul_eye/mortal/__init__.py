"""本地 Mortal 进程适配。"""

from .client import (
    MortalError,
    MortalExited,
    MortalHost,
    MortalProcess,
    MortalTimeout,
    run_batch,
)

__all__ = [
    "MortalError", "MortalExited", "MortalHost", "MortalProcess",
    "MortalTimeout", "run_batch",
]
