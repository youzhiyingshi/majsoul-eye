"""运行时故障恢复的简单计数策略。"""

from __future__ import annotations


class FailureGuard:
    def __init__(self, max_errors: int = 3):
        if max_errors < 1:
            raise ValueError("max_errors 必须 >= 1")
        self.max_errors = int(max_errors)
        self.count = 0

    def success(self) -> None:
        self.count = 0

    def failure(self) -> bool:
        """记录一次失败；达到阈值时返回 True 并清零计数。"""
        self.count += 1
        if self.count >= self.max_errors:
            self.count = 0
            return True
        return False
