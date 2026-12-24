"""majsoul-diag only. All timestamps use the capture loop's monotonic clock."""
from __future__ import annotations

from collections import deque
import ctypes
from functools import wraps
import json
import math
import os
import queue
from threading import Lock, Thread, get_ident
import time

from .protocol import SEAT_TO_ACTOR


def _ms(seconds):
    return round(max(0, seconds * 1000), 2)


def _rss_mb():
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("working", ctypes.c_size_t),
                    ("other", ctypes.c_size_t * 6)]
    info = Counters()
    info.cb = ctypes.sizeof(info)
    if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(info), info.cb):
        return round(info.working / 1048576, 1)


def _stats(values):
    v = sorted(values)
    return dict(count=len(v), mean=round(sum(v)/len(v), 2),
                p50=v[(len(v)-1)//2], p95=v[math.ceil(len(v)*.95)-1], max=v[-1])


class PerformanceMonitor:
    def __init__(self, directory, clock=time.perf_counter, capacity=80):
        self.directory = directory
        self.clock = clock
        self.current = None
        self.lock = Lock()
        self.history = deque(maxlen=capacity)
        self.captures = deque(maxlen=12)
        self.ready = deque(maxlen=12)
        self.confirmed = {}
        self.pending = {}
        self.last_advice = None
        self.cpu = self.rss = None
        self.sample = None
        self.error = None
        self.rows = queue.Queue(maxsize=512)
        self.dropped = 0
        self.writer = Thread(target=self._write, daemon=True, name="diag-performance")
        self.writer.start()

    def _emit(self, row):
        try:
            self.rows.put_nowait(row.copy())
        except queue.Full:
            self.dropped += 1

    def _write(self):
        # Only the writer thread touches the disk. Bound percentile sample storage.
        samples = {}
        counts = {}
        try:
            with (self.directory / "performance.jsonl").open(
                    "w", encoding="utf8", buffering=1) as log:
                while True:
                    row = self.rows.get()
                    if row is None:
                        break
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kind = row["kind"]
                    counts[kind] = counts.get(kind, 0) + 1
                    for key, value in row.items():
                        if isinstance(value, (float, int)) and key.endswith(
                                ("_ms", "_fps", "_pct", "_mb")):
                            if key not in samples:
                                samples[key] = deque(maxlen=20000)
                            samples[key].append(value)
            report = dict(records=counts, dropped=self.dropped, sample_limit=20000,
                          metrics={k: _stats(v) for k, v in samples.items()})
            (self.directory / "performance_summary.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        except (OSError, ValueError, TypeError) as exc:
            self.error = str(exc)

    def close(self):
        if self.writer.is_alive():
            try:
                self.rows.put(None, timeout=1)
            except queue.Full:
                self.error = "性能日志队列已满"
            self.writer.join(timeout=3)

    @staticmethod
    def _fps(times, now):
        times.append(now)
        if now > times[0]:
            return round((len(times)-1)/(now-times[0]), 2)

    def begin(self, frame, t, origin, tick, grab):
        self.owner = get_ident()
        self.origin = origin
        self.tick = tick
        now = origin + t
        self.reply = None
        self.current = dict(kind="frame", frame=frame, t=round(t, 3),
                            window_ms=_ms(grab-tick), capture_ms=_ms(now-grab),
                            interval_ms=_ms(now-self.captures[-1]) if self.captures else None,
                            capture_fps=self._fps(self.captures, now),
                            hand_ms=0, river_ms=0, opponent_ms=0, field_ms=0, meld_ms=0,
                            fusion_ms=0, mortal_ms=0, host_wait_ms=0, diag_ms=0, exchanges=[])
        if self.sample is None or now - self.sample[0] >= 1:
            cpu = time.process_time()
            if self.sample:
                self.cpu = round(100 * (cpu-self.sample[1]) /
                                 ((now-self.sample[0]) * (os.cpu_count() or 1)), 2)
            self.sample = now, cpu
            self.rss = _rss_mb()
        self.current.update(cpu_pct=self.cpu, rss_mb=self.rss)

    def timed(self, name, func):
        @wraps(func)
        def call(*args, **kwargs):
            row = self.current
            if row is None or self.owner != get_ident():
                return func(*args, **kwargs)
            start = self.clock()
            try:
                result = func(*args, **kwargs)
            finally:
                end = self.clock()
                row[name] = round(row.get(name, 0) + _ms(end-start), 2)
            if name == "mortal_ms":
                row["exchanges"].append(dict(event=args[1].get("type"), ms=_ms(end-start)))
                if result and (result.get("type") not in (None, "none") or result.get("can_call")):
                    self.reply = result, start, end
            elif name == "fusion_ms":
                row["gates"] = dict(eager=kwargs.get("allow_eager"),
                                    cap=kwargs.get("eager_cap"),
                                    pending=list((kwargs.get("pending_discards") or {}).values()),
                                    issues=sorted({x.kind for x in result.result.issues}))
            elif name == "field_ms":
                row["field_missing"] = result.missing()
            elif name == "submit_ms" and len(args) > 1 and isinstance(args[1], (list, tuple)):
                for ev in args[1]:
                    if ev.kind == "tsumo" and ev.actor == 0:
                        self.confirmed.setdefault(("tsumo", 0, ev.t), end)
                    elif ev.kind == "discard":
                        # 融合后的别家弃牌使用结构事件时间，牌河时间可能不同。
                        actor = SEAT_TO_ACTOR.get(ev.seat)
                        self.confirmed.setdefault(("dahai", actor, ev.t), end)
            return result
        return call

    def failed(self, error):
        self.current.update(error=error, work_ms=_ms(self.clock()-self.tick))
        self._emit(self.current)
        self.current = None

    def finish(self, update, hud=True):
        now = self.clock()
        row = self.current
        self.current = None
        row.update(active=update.active, started=update.started, blocked=update.blocked,
                   note=update.note, work_ms=_ms(now-self.tick),
                   ready_fps=self._fps(self.ready, now))
        opening = getattr(update, "opening_ocr", None)
        if opening:
            row["opening_ocr"] = opening
            if "missing" in opening:
                row["field_missing"] = opening["missing"]
        signals = getattr(update.runtime_update, "signals", None)
        if signals is not None:
            row["hand_cache_hit"] = getattr(signals, "hand_cache_hit", False)
            row["draw_status"] = getattr(signals, "draw_status", None)
            row["pending_river_t"] = getattr(signals, "pending_river_t", None)
        session = getattr(update.runtime_update, "session", None)
        ev = getattr(session, "advice_event", None)
        if ev is not None and self.reply and self.reply[0] is session.advice:
            _, sent, received = self.reply
            onset = self.origin + ev.t
            row.update(trigger=ev.kind, actor=ev.actor, event_t=round(ev.t, 3),
                       before_send_ms=_ms(sent-onset), reply_ms=_ms(received-sent),
                       advice_ready_ms=_ms(now-onset))
            confirmed = self.confirmed.get((ev.kind, ev.actor, ev.t))
            if confirmed is not None:
                row.update(confirm_ms=_ms(confirmed-onset), wait_ms=_ms(sent-confirmed))
            if ev.kind == "tsumo" and ev.actor == 0:
                # 已取用的各帧按阶段汇总；同一帧可以既命中手牌缓存又等待牌河。
                causes = {}
                for prev in [*self.history, row]:
                    if prev["t"] < round(ev.t, 3):
                        continue
                    gates = prev.get("gates") or {}
                    flags = [prev.get("draw_status")]
                    if prev.get("hand_cache_hit"):
                        flags.append("hand_cache_hit")
                    if prev.get("pending_river_t") is not None:
                        flags.append("river_pending")
                    if gates.get("pending"):
                        flags.append("opponent_pending")
                    if gates.get("eager") is False or gates.get("cap") is not None:
                        flags.append("commit_guard")
                    for flag in flags:
                        if flag:
                            causes[flag] = causes.get(flag, 0) + 1
                row["draw_wait_frames"] = causes
        if not update.active or update.started:
            self.confirmed.clear()
        for event in getattr(session, "committed_events", ()):
            self.confirmed.pop((event.kind, event.actor, event.t), None)
        if self.confirmed:
            self.confirmed = {key: value for key, value in self.confirmed.items()
                              if now - value < 30}
            row["pending_events"] = [
                dict(event=k, actor=a, t=round(t, 3), waiting_ms=_ms(now-stamp))
                for (k, a, t), stamp in self.confirmed.items()]
        with self.lock:
            self.history.append(row)
            self._emit(row)
            if hud:
                self.pending[row["t"]] = (row, now)
                if len(self.pending) > self.history.maxlen:
                    self.pending.pop(next(iter(self.pending)))

    def display(self, t, skipped=False):
        now = self.clock()
        with self.lock:
            entry = self.pending.pop(round(t, 3), None)
            if not entry:
                return "诊断监控 · 等待采集"
            row, queued = entry
            ui = dict(kind="skipped" if skipped else "hud", t=row["t"], frame=row["frame"])
            if not skipped:
                ui["hud_ms"] = _ms(now-queued)
                if not row["active"] or row["started"]:
                    self.last_advice = None
                if "advice_ready_ms" in row:
                    ui["advice_ms"] = round(row["advice_ready_ms"] + ui["hud_ms"], 2)
                    self.last_advice = (ui["advice_ms"], row.get("wait_ms"), row["reply_ms"])
            row["display"] = ui
            self._emit(ui)
        if self.error:
            return "性能记录失败 · " + self.error[:45]
        def fmt(key):
            return "—" if row.get(key) is None else str(round(row[key], 1))
        total, wait, reply = self.last_advice or (None, None, None)
        def ms(value):
            return "—" if value is None else round(value)
        return (f"采集 {fmt('capture_fps')} / 处理 {fmt('ready_fps')} FPS    "
                f"主进程 CPU {fmt('cpu_pct')}%  内存 {fmt('rss_mb')} MB\n"
                f"截图 {fmt('capture_ms')}  手牌 {fmt('hand_ms')}  牌河 {fmt('river_ms')}  "
                f"对手 {fmt('opponent_ms')}  OCR {fmt('field_ms')} ms\n"
                f"本帧 {ms(row['work_ms'])}  UI {ms(ui.get('hud_ms'))}    "
                f"最近建议 {ms(total)} ms（等待 {ms(wait)} · Mortal {ms(reply)}）")

    def snapshot(self):
        with self.lock:
            return {(r["frame"], r["t"]): r.copy() for r in self.history}
