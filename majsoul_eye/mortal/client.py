"""本地 Mortal 的 JSON Lines 子进程客户端。

Mortal 的 mjai 接口从 stdin 逐行读取事件，在可行动时向 stdout 输出一条
动作 JSON（dahai/pon/none 等）。本模块把“常驻进程 + 发一批事件 + 等一个
响应”和“整段日志跑完”两种用法分开。
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


class MortalError(RuntimeError):
    pass


class MortalTimeout(MortalError):
    pass


class MortalExited(MortalError):
    def __init__(self, code: int | None, stderr_tail: str):
        self.code = code
        self.stderr_tail = stderr_tail
        super().__init__(f"Mortal 已退出（code={code}）：{stderr_tail[-500:]}")


class MortalProcess:
    """常驻 Mortal 进程。

    argv 必须包含 player id，例如 ``["mortal", "0"]`` 或
    ``[r"C:\\tools\\mortal.exe", "0"]``。Windows 上想跑 Docker 时，可以给一个
    固定调用容器的小包装脚本/批处理路径。
    """

    def __init__(self, argv: Sequence[str], *, cwd: str | Path | None = None,
                 env: Mapping[str, str] | None = None,
                 startup_timeout: float = 0.25):
        if isinstance(argv, str):
            raise TypeError("argv 必须是参数列表，例如 ['mortal', '0']")
        self.argv = [str(x) for x in argv]
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._out: queue.Queue[dict[str, Any] | None] = queue.Queue()
        # 从 pythonw / 桌面启动器运行时父进程没有控制台；不给子进程
        # CREATE_NO_WINDOW 的话，mortal_local.cmd 会弹出一个黑框。
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            self.proc = subprocess.Popen(
                self.argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise MortalError(f"启动 Mortal 失败：{exc}") from exc

        self._stdout_thread = threading.Thread(
            target=self._pump_stdout, name="mortal-stdout", daemon=True)
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name="mortal-stderr", daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        # 只做一次很短的启动探活：Mortal 常见行为是安静等待 stdin，不能在这里
        # 长等 stdout。命令写错会立刻退出；权重缺失通常也会很快在 stderr 报出。
        deadline = time.monotonic() + max(0.05, startup_timeout)
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._stderr_thread.join(timeout=0.5)
                raise MortalExited(self.proc.returncode, self.stderr_tail())
            if self._stderr_lines or self._out.qsize():
                break
            time.sleep(0.02)

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    self._stderr_lines.append(f"[stdout非JSON] {line}")
                    continue
                if isinstance(obj, dict):
                    self._out.put(obj)
        finally:
            self._out.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.rstrip())

    def stderr_tail(self, n: int = 20) -> str:
        return "\n".join(list(self._stderr_lines)[-n:])

    def send(self, event: Mapping[str, Any]) -> None:
        self.send_many([event])

    def send_many(self, events: Iterable[Mapping[str, Any]]) -> None:
        if self.proc.poll() is not None:
            raise MortalExited(self.proc.returncode, self.stderr_tail())
        if self.proc.stdin is None:
            raise MortalError("Mortal stdin 不可用")
        for event in events:
            self.proc.stdin.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def read_action(self, timeout: float = 10.0) -> dict[str, Any]:
        """读取下一条 Mortal 动作；超时抛 MortalTimeout。"""
        try:
            item = self._out.get(timeout=max(0.01, timeout))
        except queue.Empty as exc:
            raise MortalTimeout(f"{timeout:.1f}s 内没有收到 Mortal 动作") from exc
        if item is None:
            code = self.proc.poll()
            if code is None:
                try:
                    code = self.proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    code = None
            raise MortalExited(code, self.stderr_tail())
        return item

    def ask(self, events: Iterable[Mapping[str, Any]],
            timeout: float = 10.0) -> dict[str, Any]:
        """发一批“截至某个可行动点”的事件，并返回对应动作。

        调用方必须把事件切在 Mortal 真正可以行动的位置（例如自家摸牌后、
        对家打牌后）；一次 ask 只对应一个响应。
        """
        self.send_many(events)
        return self.read_action(timeout)

    def close(self, timeout: float = 3.0) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=timeout)

    def __enter__(self) -> "MortalProcess":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class MortalHost:
    """后台预热、可跨局复用的常驻 Mortal 进程。

    Mortal 子进程启动时要导入 torch 并加载权重，第一句回复往往要等数秒。
    Host 在后台线程里先启动进程并完成一次 ``start_game`` 握手；下一局
    开始时直接把就绪的进程交给 ``LiveSession``。每个新局由 LiveSession
    重新发送 ``start_game`` / ``start_kyoku``，进程内状态会被复位。
    """

    def __init__(self, argv: Sequence[str], *, warm_timeout: float = 120.0):
        self.argv = [str(x) for x in argv]
        self._warm_timeout = max(0.05, float(warm_timeout))
        self._lock = threading.Lock()
        self._proc: MortalProcess | None = None
        self._error: BaseException | None = None
        self._closed = False
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._warm, name="mortal-warm", daemon=True)
        self._thread.start()

    def _warm(self) -> None:
        proc: MortalProcess | None = None
        error: BaseException | None = None
        try:
            proc = MortalProcess(self.argv)
            # --ack-all 下每条输入都有一行回复；读掉预热握手的 none，
            # 保证队列里不会留下上一局的脏回复。
            proc.send({"type": "start_game"})
            proc.read_action(self._warm_timeout)
        except BaseException as exc:  # noqa: BLE001 - 留给 acquire() 抛出
            error = exc
        with self._lock:
            if error is None and not self._closed:
                self._proc = proc
                proc = None
            else:
                self._error = error
        if proc is not None:
            try:
                proc.close()
            except Exception:
                pass
        self._ready.set()

    def acquire(self, timeout: float | None = None) -> MortalProcess:
        wait = self._warm_timeout if timeout is None else max(0.0, float(timeout))
        if not self._ready.wait(wait):
            raise MortalTimeout(f"Mortal 预热超过 {wait:.1f}s 仍未就绪")
        with self._lock:
            if self._closed:
                raise MortalError("MortalHost 已关闭")
            error = self._error
            proc = self._proc
        if error is not None:
            raise MortalError(f"Mortal 预热失败：{error}") from error
        if proc is None:
            raise MortalError("Mortal 预热失败：没有得到进程")
        code = proc.proc.poll()
        if code is not None:
            raise MortalExited(code, proc.stderr_tail())
        return proc

    def restart(self) -> None:
        """会话通信失败后丢弃旧进程和未读应答，提前为下一局预热。"""
        with self._lock:
            if self._closed or not self._ready.is_set():
                return
            old, self._proc = self._proc, None
            self._error = None
            self._ready.clear()
            self._thread = threading.Thread(
                target=self._warm, name="mortal-warm", daemon=True)
            self._thread.start()
        if old is not None:
            old.close()

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
        if self._thread.is_alive():
            self._thread.join(timeout)
        with self._lock:
            late = self._proc
            self._proc = None
        for item in (proc, late):
            if item is not None:
                try:
                    item.close()
                except Exception:
                    pass

    def __enter__(self) -> "MortalHost":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def run_batch(argv: Sequence[str], events: Sequence[Mapping[str, Any]], *,
              cwd: str | Path | None = None,
              env: Mapping[str, str] | None = None,
              timeout: float = 60.0) -> tuple[list[dict[str, Any]], str, int]:
    """把整份日志写给 Mortal，返回 (动作列表, stderr, 退出码)。"""
    if isinstance(argv, str):
        raise TypeError("argv 必须是参数列表")
    payload = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    try:
        proc = subprocess.run(
            [str(x) for x in argv], input=payload, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
            cwd=cwd, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise MortalError(f"启动 Mortal 失败：{exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MortalTimeout(f"整段回放超过 {timeout:.1f}s") from exc

    actions: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            actions.append(obj)
    return actions, proc.stderr, proc.returncode
