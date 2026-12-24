r"""scripts/run_advisor.py —— 实时窗口 → 本地 Mortal → 置顶 HUD。

在下一局发牌前启动，然后保持雀魂窗口可见：

    python scripts\run_advisor.py
    python scripts\run_advisor.py --demo       # 只看 HUD 样式
    python scripts\run_advisor.py --console    # 控制台输出，不建窗口

默认使用置顶 HUD，并通过 Windows 显示亲和性把它排除在屏幕截图之外；
如果当前系统不支持，程序会提示使用 --console。默认同时打开一个局内日志
窗口（--no-log 关闭），实时列出开局、摸打、鸣牌、立直、宝牌、和牌/流局、
Mortal 建议与暂停原因；--console 下这些日志改打印到控制台。

桌面入口（无终端窗口）：双击项目根目录的 ``启动雀魂眼.pyw``。它会换用
``.venv\Scripts\pythonw.exe`` 启动本脚本并附带 ``--self-check``：先跑
``scripts/check_setup.py`` 的全部环境检查，结果写进日志窗口并保存到
``out/startup_check.log``；有 FAIL 时弹出原生消息框并停止启动。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.capture import winfind  # noqa: E402
from majsoul_eye.reporting import RoundReport  # noqa: E402
from majsoul_eye.recovery import FailureGuard  # noqa: E402

EXPECTED_SIZE = (1920, 1080)
from majsoul_eye.ui.advice import AdvicePresenter, HudState  # noqa: E402
from majsoul_eye.ui.event_log import EventLogPresenter, LogLine  # noqa: E402

_CHECK_TONES = {"PASS": "good", "WARN": "warning", "FAIL": "danger"}


def _native_error_box(title: str, text: str) -> bool:
    """无控制台启动器里的失败提示；不依赖 Tk（Tk 自检失败时也能显示）。"""
    try:
        import ctypes
        return bool(ctypes.windll.user32.MessageBoxW(
            None, text, title, 0x00000010))
    except Exception:
        return False


def _run_self_check(on_line=None
                    ) -> tuple[list[tuple[str, str]], list[str], int, str]:
    """执行环境自检并写 out/startup_check.log。

    返回 (检查条目, 逐行输出, 失败数, 汇总文案)。
    ``on_line`` 用于启动时的进度窗口；自检仍会同步跑完。
    """
    captured: list[str] = []

    def echo(text: str) -> None:
        captured.append(text)
        if on_line is not None:
            try:
                on_line(text)
            except Exception:
                pass

    try:
        from scripts.check_setup import run_checks, summarize
        results = run_checks(echo=echo)
        failed, summary = summarize(results)
    except Exception as exc:
        message = f"环境自检无法执行：{exc}"
        results = [("FAIL", message)]
        echo(f"[FAIL] {message}")
        failed, summary = summarize(results)
    try:
        log_path = REPO / "out" / "startup_check.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "\n".join(captured + ["-" * 72, summary]) + "\n",
            encoding="utf-8")
    except Exception:
        pass
    return results, captured, failed, summary


def _self_check_lines(results: list[tuple[str, str]], summary: str) -> list[LogLine]:
    """把自检条目转成写进日志窗口的行（PASS 绿、WARN 黄、FAIL 红）。"""
    lines = [LogLine(0.0, "环境自检", "info")]
    lines.extend(
        LogLine(0.0, f"[{level}] {msg}", _CHECK_TONES.get(level, "neutral"))
        for level, msg in results)
    lines.append(LogLine(0.0, summary, "muted"))
    return lines


class _CheckSplash:
    """自检期间的置顶小窗，逐条显示检查进度（不是 HUD，不参与截图环路）。"""

    def __init__(self, title: str):
        from majsoul_eye.ui.overlay import _prepare_tcl_env
        _prepare_tcl_env()
        import tkinter as tk
        import tkinter.font as tkfont

        self._tk = tk
        self._root = tk.Tk()
        self._root.overrideredirect(True)
        self._root.attributes("-topmost", True)
        self._root.attributes("-alpha", 0.94)
        self._root.configure(bg="#0e131a")
        width, height = 560, 140
        x = (self._root.winfo_screenwidth() - width) // 2
        y = (self._root.winfo_screenheight() - height) // 3
        self._root.geometry(f"{width}x{height}+{x}+{y}")
        family = "Microsoft YaHei UI"
        self._title_font = tkfont.Font(root=self._root, family=family,
                                       size=11, weight="bold")
        self._body_font = tkfont.Font(root=self._root, family=family, size=9)
        frame = tk.Frame(self._root, bg="#0e131a", padx=14, pady=10,
                         highlightbackground="#303b4d", highlightthickness=1)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text=title, font=self._title_font, fg="#9fb3c8",
                 bg="#0e131a", anchor="w").pack(fill="x")
        self._status = tk.Label(
            frame, text="加载牌面模型、OCR 与本地 Mortal…",
            font=self._body_font, fg="#c9d1d9", bg="#0e131a",
            anchor="w", justify="left")
        self._status.pack(fill="x", pady=(10, 0))
        self._root.update()

    def add(self, text: str) -> None:
        line = text.strip()
        if not line or set(line) <= {"="}:
            return
        try:
            self._status.configure(text=line[:130])
            self._root.update_idletasks()
            self._root.update()
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._root.destroy()
        except Exception:
            pass


def _open_check_splash(title: str):
    try:
        return _CheckSplash(title)
    except Exception:
        return None


class FramePacer:
    """按识别耗时调整采样，积压或覆盖时立即降档。"""
    def __init__(self, fps: float | None = None):
        self.fixed = None if fps is None else 1.0 / max(0.5, float(fps))
        self.recent = deque(maxlen=4)

    def period(self, spent: float, active: bool, draw_pending: bool = False,
               *, queue_sec: float = 0., skipped: int = 0, motion: bool = False) -> float:
        if self.fixed is not None:
            return self.fixed
        if not active or skipped or queue_sec >= .04 or spent >= .18:
            self.recent.clear()
            return .25
        self.recent.append(spent)
        if draw_pending and spent <= .12:
            return .14
        if motion and spent <= .10:
            return .16
        if len(self.recent) < 4:
            return .25
        avg = sum(self.recent) / len(self.recent)
        if avg <= .10:
            return 1 / 6
        return .20 if avg <= .135 else .25


class AdvisorWorker(threading.Thread):
    def __init__(self, *, overlay=None, fps: float | None = None, player: int = 0,
                 stop_event: threading.Event, report_path: str | None = None,
                 max_errors: int = 3, log_sink=None, manual_capture=None, performance=None):
        super().__init__(name="advisor-worker", daemon=True)
        self.overlay = overlay
        self.pacer = FramePacer(fps)
        self.player = int(player)
        self.stop_event = stop_event
        self.report = RoundReport()
        self.report_path = report_path
        self.max_errors = int(max_errors)
        self.log_sink = log_sink
        self.manual_capture = manual_capture
        self.performance = performance
        self._log_presenter = EventLogPresenter()
        self._status_key = ""

    def _log(self, lines) -> None:
        sink = self.log_sink
        if sink is None:
            return
        for line in lines:
            try:
                sink(line)
            except Exception:
                pass

    def _log_status(self, text: str, tone: str, t: float = 0.0) -> None:
        """等待窗口/尺寸不符这类状态只记录一次，避免每帧刷屏。"""
        key = (text, tone)
        if key == self._status_key:
            return
        self._status_key = key
        self._log([LogLine(float(t), text, tone)])

    def _emit(self, state: HudState, t: float = 0.0) -> None:
        if self.overlay is not None:
            self.overlay.push(state, t)
        else:
            print(f"[{state.title}] {state.headline}  {state.detail}".rstrip(),
                  flush=True)

    def run(self) -> None:
        import cv2
        import torch
        from majsoul_eye.capture.latest import LatestCapture
        from majsoul_eye.state.auto_round import AutoRoundRuntime
        from majsoul_eye.vision.field_reader import FieldReader

        # 小图连续推理时，全核并行的调度成本会挤占游戏和采集线程。
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        winfind.enable_dpi_awareness()
        t0 = time.perf_counter()
        self._log([LogLine(0.0, "启动：正在预热识别模型与本地 Mortal…", "muted")])
        self._emit(HudState(
            "雀魂眼 · 启动中", "正在预热识别模型与本地 Mortal…",
            "首次加载需要几秒，请稍候", tone="neutral"))
        field_reader = FieldReader()
        guard = FailureGuard(self.max_errors)

        def new_manager():
            return AutoRoundRuntime.start_local(
                player_id=self.player, field_reader=field_reader,
                timeout=120.0)

        try:
            manager = new_manager()
        except Exception as exc:
            self._log([LogLine(time.perf_counter() - t0, f"启动失败：{exc}", "danger")])
            self._emit(HudState("雀魂眼 · 启动失败", "识别环境初始化失败",
                                f"{exc}，请运行 scripts/check_setup.py", tone="danger"))
            return
        self._log([LogLine(time.perf_counter() - t0,
                           "就绪：等待下一局发牌", "muted")])
        presenter = AdvicePresenter()
        self._emit(presenter.state())
        idx = 0
        last_console = ""
        source = LatestCapture(self.stop_event, winfind.find_majsoul, EXPECTED_SIZE,
                               self.pacer.fixed or .25)
        source.start()
        try:
            while not self.stop_event.is_set():
                packet, skipped = source.take()
                if packet is None:
                    break
                tick, capture_start, captured, size, img, backend, error = packet
                if error:
                    self._emit(HudState("雀魂眼 · 截图失败", "正在重试", error, tone="warning"))
                    continue
                if size is None:
                    self._emit(HudState(
                        "雀魂眼 · 等待窗口", "没有找到雀魂窗口",
                        "请把雀魂窗口切到前台并保持可见", tone="warning"))
                    self._log_status("未找到雀魂窗口，等待打开并切到前台",
                                     "warning", tick - t0)
                    continue
                if size != EXPECTED_SIZE:
                    self._emit(HudState(
                        "雀魂眼 · 窗口尺寸", f"检测到 {size[0]}×{size[1]}",
                        "视觉坐标按 1920×1080 标定，请把游戏画面调整为 1920×1080",
                        tone="warning"))
                    self._log_status(
                        f"窗口尺寸 {size[0]}×{size[1]}，需要 1920×1080，暂不采集",
                        "warning", tick - t0)
                    continue
                now = captured - t0
                taken = time.perf_counter()
                if self.performance:
                    self.performance.begin(idx, now, t0, tick, capture_start)
                    self.performance.current.update(
                        backend=backend, skipped=skipped,
                        queue_ms=round(1000 * (taken-captured), 2))
                try:
                    proc_t0 = time.perf_counter()
                    upd = manager.process(img, t=now, frame=idx)
                    self.report.add_timing(
                        (time.perf_counter() - proc_t0) * 1000.0)
                except Exception as exc:
                    if self.performance:
                        self.performance.failed(str(exc))
                    reset = guard.failure()
                    self._emit(HudState(
                        "雀魂眼 · 运行错误",
                        "连续错误，正在重置" if reset else "处理当前帧时出错",
                        f"{exc}"[:200], tone="danger"), now)
                    self._log([LogLine(
                        now, f"处理当前帧出错：{exc}"[:240], "danger")])
                    if reset:
                        try:
                            manager.end_round()
                        except Exception:
                            pass
                        try:
                            manager.close()
                        except Exception:
                            pass
                        manager = new_manager()
                        self._log_presenter.reset()
                        self._log([LogLine(
                            now, "连续错误，已重置运行时；等待下一局发牌",
                            "warning")])
                        self._emit(HudState(
                            "雀魂眼 · 已重置", "已重新等待下一局",
                            "连续处理失败后重建运行时；请从下一局发牌开始",
                            tone="warning"), now)
                    self.stop_event.wait(0.5)
                    continue
                guard.success()
                self._status_key = ""
                self.report.record(now, upd)
                self._log(self._log_presenter.update(upd, now))
                state = presenter.update(upd, now)
                if self.manual_capture is not None:
                    try:
                        self.manual_capture.record(img, upd, state, t=now, frame=idx)
                    except Exception as exc:
                        self._log([LogLine(now, f"暂存报错画面失败 · {exc}", "warning")])
                if self.performance:
                    self.performance.finish(upd, self.overlay is not None)
                if self.overlay is not None:
                    self.overlay.push(state, now)
                else:
                    text = f"{state.title} | {state.headline} | {state.detail}"
                    if text != last_console:
                        last_console = text
                        self._emit(state, now)
                idx += 1
                spent = time.perf_counter() - taken
                signals = getattr(upd.runtime_update, "signals", None)
                period = self.pacer.period(spent, upd.active and not upd.started,
                                           getattr(signals, "draw_pending", False),
                                           skipped=skipped, queue_sec=taken-captured,
                                           motion=getattr(signals, "motion_pending", False))
                source.pace(period)
        finally:
            self.stop_event.set()
            source.pace(.25)
            source.join(timeout=2)
            manager.close()
            if self.report_path:
                try:
                    out = Path(self.report_path)
                    if not out.is_absolute():
                        out = REPO / out
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(
                        json.dumps(self.report.to_dict(), ensure_ascii=False,
                                   indent=2), encoding="utf-8")
                except Exception as exc:
                    print(f"写入运行报告失败：{exc}", file=sys.stderr)


def _print_log_line(line: LogLine) -> None:
    print(line.display(), flush=True)


def _demo_states() -> list[HudState]:
    from majsoul_eye.ui.advice import advice_choices

    def choices(*rows):
        return HudState("雀魂眼 · 东1局 · Mortal 建议", "", tone="good",
                        choices=advice_choices(dict(recommendations=rows)))

    return [
        HudState("雀魂眼 · 东1局", "等待 Mortal 建议…",
                 "亲家 actor 0 · 分数 [25000, 25000, 25000, 25000]"),
        choices(dict(type="reach", pai="4p", weight=.72),
                dict(type="dahai", pai="4p", weight=.20),
                dict(type="dahai", pai="9m", weight=.08)),
        choices(dict(type="none", pai="3s", weight=.564),
                dict(type="pon", consumed=["3s", "3s"], pai="3s", weight=.436)),
        HudState("雀魂眼 · 已暂停", "本局暂停建议",
                 "融合出现阻塞问题 · 等待下一局干净发牌",
                 ("t=3.2s 打 9p（摸切）", "t=6.8s 碰 白"), "danger"),
    ]


def _demo_log_lines() -> list[LogLine]:
    return [
        LogLine(0.0, "开局 东1局 · 亲家 自家 · 本场 0 · 供托 0 · "
                     "分数 25000/25000/25000/25000", "info"),
        LogLine(0.0, "起手 1m 2m 3m 4p 5p 6p 7s 8s 9s E E F F　摸 6s",
                "muted"),
        LogLine(1.2, "自家 摸 6m", "neutral"),
        LogLine(1.6, "自家 打 9p（摸切）", "neutral"),
        LogLine(3.2, "上家 打 白", "neutral"),
        LogLine(3.4, "自家 碰 白 ← 上家", "info"),
        LogLine(6.8, "自家 打 6m（手切）", "neutral"),
        LogLine(7.0, "建议：打 6m（手切）", "advice"),
    ]


def main(argv: list[str] | None = None, *, diagnostic_dir=None,
         diagnostic_snapshot=None, performance=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    # 必须在创建 Tk 窗口之前设置，否则高 DPI 下窗口坐标与截图坐标可能错位。
    winfind.enable_dpi_awareness()
    ap = argparse.ArgumentParser(description="本地 Mortal 实时建议 HUD")
    ap.add_argument("--fps", type=float, help="固定目标帧率，默认按耗时自动调整到 4–6 FPS")
    ap.add_argument("--player", type=int, default=0, choices=range(4))
    ap.add_argument("--x", type=int, default=40)
    ap.add_argument("--y", type=int, default=40)
    ap.add_argument("--console", action="store_true", help="不创建 HUD，只打印")
    ap.add_argument("--demo", action="store_true", help="展示 HUD 示例状态")
    ap.add_argument("--report", default="out/advisor_report.json",
                    help="退出时写入的运行报告 JSON")
    ap.add_argument("--max-errors", type=int, default=3,
                    help="连续处理失败多少帧后重置运行时")
    ap.add_argument("--no-log", action="store_true",
                    help="不显示局内日志窗口（控制台模式也不打印日志）")
    ap.add_argument("--log-x", type=int, default=None,
                    help="日志窗口横坐标；默认在 HUD 右侧")
    ap.add_argument("--log-y", type=int, default=None,
                    help="日志窗口纵坐标；默认与 HUD 相同")
    ap.add_argument("--log-width", type=int, default=560,
                    help="日志窗口宽度（默认 560）")
    ap.add_argument("--log-height", type=int, default=360,
                    help="日志窗口高度（默认 360）")
    ap.add_argument("--self-check", action="store_true",
                    help="启动前运行环境自检（scripts/check_setup.py），"
                         "结果显示在局内日志窗口")
    args = ap.parse_args(argv)

    check_prelude: list[LogLine] = []
    if args.self_check:
        splash = None if args.console else _open_check_splash(
            "雀魂眼 · 正在自检环境…")
        try:
            results, captured, failed, summary = _run_self_check(
                on_line=splash.add if splash is not None else None)
        finally:
            if splash is not None:
                splash.close()
        if args.console:
            for text in captured:
                print(text)
            print(summary)
        else:
            check_prelude = _self_check_lines(results, summary)
        if failed:
            if not args.console:
                details = "\n".join(
                    f"[{level}] {msg}" for level, msg in results
                    if level == "FAIL")
                text = (f"环境自检发现 {failed} 项失败：\n\n{details}\n\n"
                        f"{summary}\n"
                        f"详细结果：{REPO / 'out' / 'startup_check.log'}")
                if not _native_error_box("雀魂眼 · 环境自检失败", text):
                    print(text, file=sys.stderr)
            return 4

    overlay = None
    if not args.console:
        from majsoul_eye.ui.overlay import AdviceOverlay
        try:
            overlay = AdviceOverlay(x=args.x, y=args.y)
        except Exception as exc:
            print(f"启动 HUD 失败：{exc}", file=sys.stderr)
            print("可改用：python scripts\\run_advisor.py --console", file=sys.stderr)
            return 2
        if not overlay.excluded:
            overlay.close()
            print("当前系统没有成功把 HUD 排除在屏幕截图之外。", file=sys.stderr)
            print("为避免窗口被识图程序截入，请改用 --console 或换到支持 "
                  "SetWindowDisplayAffinity 的 Windows 环境。", file=sys.stderr)
            return 3

    log_window = None
    log_sink = None
    if not args.no_log:
        if args.console:
            log_sink = _print_log_line
        else:
            from majsoul_eye.ui.log_window import LogOverlay
            lx = args.log_x if args.log_x is not None else args.x + 580
            ly = args.log_y if args.log_y is not None else args.y
            try:
                log_window = LogOverlay(
                    master=overlay.root, x=lx, y=ly,
                    width=args.log_width, height=args.log_height)
            except Exception as exc:
                print(f"启动日志窗口失败：{exc}", file=sys.stderr)
                log_window = None
            if log_window is not None:
                if log_window.excluded:
                    log_sink = log_window.push
                else:
                    log_window.close()
                    log_window = None
                    print("日志窗口没有成功排除在屏幕截图之外，已关闭该窗口；"
                          "建议 HUD 继续运行。", file=sys.stderr)

    if check_prelude and log_sink is not None:
        for line in check_prelude:
            log_sink(line)

    if args.demo:
        demo_logs = _demo_log_lines()
        if overlay is None:
            for st in _demo_states():
                print(st)
            if log_sink is not None:
                for line in demo_logs:
                    log_sink(line)
            return 0
        states = _demo_states()
        k = {"i": 0}

        def step():
            i = k["i"]
            if i >= len(states):
                return
            overlay.push(states[i], t=float(i))
            if log_sink is not None:
                per = max(1, len(demo_logs) // len(states))
                for line in demo_logs[i * per:(i + 1) * per]:
                    log_sink(line)
            k["i"] += 1
            overlay.root.after(1600, step)
        overlay.root.after(400, step)
        overlay.run()
        if log_window is not None:
            log_window.close()
        return 0

    stop = threading.Event()
    capture = None
    if overlay is not None:
        from majsoul_eye.diagnostics import ManualCapture
        capture = ManualCapture(diagnostic_dir, diagnostic_snapshot)
        started = time.perf_counter()

        def notify_save(text, success):
            if log_sink is not None:
                log_sink(LogLine(time.perf_counter() - started, text,
                                 "good" if success else "danger"))

        overlay.enable_capture(capture, notify_save)
        if performance:
            overlay.enable_performance(performance)
    worker = AdvisorWorker(overlay=overlay, fps=args.fps,
                           player=args.player, stop_event=stop,
                           report_path=args.report,
                           max_errors=args.max_errors,
                           log_sink=log_sink, manual_capture=capture,
                           performance=performance)
    worker.start()
    try:
        if overlay is not None:
            overlay.run()
        else:
            while worker.is_alive():
                worker.join(timeout=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        worker.join(timeout=5.0)
        if capture is not None:
            capture.close()
        if log_window is not None:
            log_window.close()
        if overlay is not None:
            overlay.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
