r"""独立诊断包装器：不修改 majsoul-eye 源码，记录下一局自家手牌逐帧观测。

用法：
    .venv\Scripts\python.exe majsoul-diag\run_diag.py --self-check

输出（默认在脚本目录下的 out_<时间戳>）：
    frames.jsonl            每帧一条：手牌牌名/分数、low_confidence、layout_incomplete、
                            OwnHandTracker 的 committed/pending/transient 状态、own/river 事件
    failure_*/failure.json  发生阻塞时：blocking issues + 牌谱控制栏标记 + 逐帧记录
    failure_*/summary.txt   同样窗口的人类可读摘要
    failure_*/NNN_*.jpg     发生阻塞时：窗口内的原始截图
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from majsoul_eye.diagnostics import _replay_controls_visible  # noqa: E402

BASE_DIR = Path(os.environ.get("MAJSOUL_DIAG_OUT", str(Path(__file__).resolve().parent)))
OUT_DIR = BASE_DIR / f"out_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_LOG = OUT_DIR / "frames.jsonl"
RUN_LOG = OUT_DIR / "run.log"
RING_FRAMES = max(8, int(os.environ.get("MAJSOUL_DIAG_RING_FRAMES", "40")))

_LOCK = threading.Lock()
_RING: deque = deque(maxlen=RING_FRAMES)
_SEQ = 0
_JSONL_FILE = None
_INSTALLED = False
_ORIG_FS_PROCESS = None
_ORIG_ADVANCE = None
_ORIG_FLUSH = None
_ORIG_INTERRUPT = None
_DUMP_INDEX = 0
_PERFORMANCE = None


def _say(message):
    try:
        with open(RUN_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().strftime('%H:%M:%S')} {message}\n")
    except Exception:
        pass
    try:
        if sys.stdout is not None:
            sys.stdout.write(message + "\n")
            sys.stdout.flush()
    except Exception:
        pass


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return str(value)


def _tile_dict(tile):
    if tile is None:
        return None
    ranked = []
    for item in list(getattr(tile, "ranked", []) or [])[:3]:
        try:
            ranked.append([str(item[0]), round(float(item[1]), 4)])
        except Exception:
            ranked.append(_jsonable(item))
    try:
        box = [int(v) for v in (getattr(tile, "box", ()) or ())]
    except Exception:
        box = _jsonable(getattr(tile, "box", None))
    return {
        "label": str(getattr(tile, "label", "") or ""),
        "score": round(float(getattr(tile, "score", 0.0) or 0.0), 4),
        "back": bool(getattr(tile, "back", False)),
        "box": box,
        "ranked": ranked,
        "signature": str(getattr(tile, "signature", "") or ""),
    }


def _obs_key(obs):
    if obs is None:
        return None
    return [
        [str(getattr(t, "label", "")) for t in (getattr(obs, "concealed", []) or [])],
        getattr(getattr(obs, "drawn", None), "label", None),
        [str(getattr(t, "label", "")) for t in (getattr(obs, "melds", []) or [])],
    ]


def _obs_summary(obs):
    if obs is None:
        return None
    return {
        "low_confidence": bool(getattr(obs, "low_confidence", False)),
        "layout_incomplete": bool(getattr(obs, "layout_incomplete", False)),
        "key": _obs_key(obs),
    }


def _obs_detail(obs):
    if obs is None:
        return None
    return {
        "low_confidence": bool(getattr(obs, "low_confidence", False)),
        "layout_incomplete": bool(getattr(obs, "layout_incomplete", False)),
        "key": _obs_key(obs),
        "concealed": [_tile_dict(t) for t in (getattr(obs, "concealed", []) or [])],
        "drawn": _tile_dict(getattr(obs, "drawn", None)),
        "melds": [_tile_dict(t) for t in (getattr(obs, "melds", []) or [])],
    }


def _event_dict(ev):
    try:
        data = ev.to_dict()
        if isinstance(data, dict):
            return _jsonable(data)
    except Exception:
        pass
    out = {}
    for name in ("kind", "actor", "t", "frame", "pai", "tsumogiri", "conf",
                 "source", "evidence", "target", "consumed", "sideways",
                 "dora_marker", "deltas"):
        if hasattr(ev, name):
            out[name] = _jsonable(getattr(ev, name))
    return out


def _snap_summary(snap):
    if snap is None:
        return None
    return {
        "t": round(float(getattr(snap, "t", 0.0) or 0.0), 3),
        "frame": int(getattr(snap, "frame", -1)),
        "key": _jsonable(getattr(snap, "key", None)),
        "obs": _obs_summary(getattr(snap, "obs", None)),
    }


def _tracker_state(tr):
    if tr is None:
        return None
    try:
        transient = {
            str(k): _jsonable(v)
            for k, v in (getattr(tr, "_transient_draws", {}) or {}).items()
        }
    except Exception:
        transient = None
    try:
        irregular = _jsonable(list(getattr(tr, "irregular", []) or [])[-5:])
        desyncs = _jsonable(list(getattr(tr, "desyncs", []) or [])[-5:])
    except Exception:
        irregular = desyncs = None
    return {
        "committed": _snap_summary(getattr(tr, "_committed", None)),
        "pending": _snap_summary(getattr(tr, "_pending", None)),
        "pending_count": int(getattr(tr, "_pending_count", 0) or 0),
        "pending_since": _jsonable(getattr(tr, "_pending_since", None)),
        "inferred_draw": _jsonable(getattr(tr, "_inferred_draw", None)),
        "post_call_pending": bool(getattr(tr, "_post_call_pending", False)),
        "transient_draws": transient,
        "irregular_tail": irregular,
        "desync_tail": desyncs,
        "call_candidates_len": len(getattr(tr, "call_candidates", []) or []),
        "meld_candidates_len": len(getattr(tr, "meld_candidates", []) or []),
    }


def _own_cache_info(fs, img, previous):
    from majsoul_eye.state.frame_stream import _OWN_SIG_MAX_MAD, _own_signature

    info = {"enabled": True, "threshold": float(_OWN_SIG_MAX_MAD)}
    try:
        cur = _own_signature(img.convert("RGB"))
    except Exception:
        return {"enabled": False, "error": traceback.format_exc(limit=1)}
    info["has_previous"] = previous is not None
    if previous is not None:
        prev_sig, prev_obs = previous
        try:
            if tuple(cur.shape) == tuple(prev_sig.shape):
                mad = float(abs(cur - prev_sig).mean())
                info["mad"] = round(mad, 4)
                info["would_hit"] = bool(mad <= _OWN_SIG_MAX_MAD)
            else:
                info["shape_mismatch"] = True
        except Exception:
            info["mad_error"] = traceback.format_exc(limit=1)
        info["cached_obs"] = _obs_summary(prev_obs)
    return info


def _write_line(rec):
    global _JSONL_FILE
    if _JSONL_FILE is None:
        _JSONL_FILE = open(FRAMES_LOG, "a", encoding="utf-8")
    _JSONL_FILE.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    _JSONL_FILE.flush()


def _log_frame(fs, img, sig, t, frame, cache_info):
    global _SEQ
    obs = getattr(sig, "own", None)
    with _LOCK:
        _SEQ += 1
        rec = {
            "seq": _SEQ,
            "t": round(float(t), 3),
            "frame": int(frame),
            "fs_id": id(fs),
            "cache": cache_info,
            "own": _obs_detail(obs),
            "tracker": _tracker_state(getattr(fs, "own_tracker", None)),
            "own_events": [_event_dict(e) for e in (getattr(sig, "own_events", []) or [])],
            "river_events": [_event_dict(e) for e in (getattr(sig, "river_events", []) or [])],
            "pending_discard_t": getattr(getattr(fs, "river_tracker", None),
                                         "pending_discard_time", lambda _: None)(t),
            "river_slots": {
                seat: [[int(s.order), s.label, round(float(s.score), 3)]
                       for s in slots if s.occupied]
                for seat, slots in sig.grids.items()
            },
            "sideways_slots": {
                seat: [int(s.order) for s in slots
                       if s.occupied and getattr(s, "sideways", False)]
                for seat, slots in sig.grids.items()
            },
        }
        try:
            image = img.convert("RGB")
        except Exception:
            image = None
        _RING.append((rec, image))
        try:
            _write_line(rec)
        except Exception:
            pass


def _issue_dict(issue):
    try:
        if hasattr(issue, "to_dict"):
            data = issue.to_dict()
            if isinstance(data, dict):
                return _jsonable(data)
    except Exception:
        pass
    return {
        "kind": getattr(issue, "kind", type(issue).__name__),
        "message": getattr(issue, "message", str(issue)),
        "t": getattr(issue, "t", None),
        "actor": getattr(issue, "actor", None),
        "blocking": getattr(issue, "blocking", None),
    }


def _summary_lines(records, issues, now, context):
    lines = [f"blocked_at={now:.3f} context={context}", "issues:"]
    for issue in issues:
        d = _issue_dict(issue)
        lines.append(f"  - [{d.get('kind')}] t={d.get('t')} {d.get('message')}")
    lines.append("frames:")
    for rec in records:
        own = rec.get("own") or {}
        tracker = rec.get("tracker") or {}
        events = []
        for ev in rec.get("own_events", []):
            events.append(f"own:{ev.get('kind')}:{ev.get('pai')}:{ev.get('tsumogiri')}")
        for ev in rec.get("river_events", []):
            events.append(f"river:{ev.get('actor')}:{ev.get('kind')}:{ev.get('pai')}")
        bad = []
        tiles = list(own.get("concealed") or [])
        if own.get("drawn"):
            tiles.append(own["drawn"])
        for tile in tiles:
            if tile and float(tile.get("score", 1.0)) < 0.55:
                bad.append(f"{tile.get('label')}={tile.get('score'):.3f}")
        own_key = own.get("key") or [[], None, []]
        pending = tracker.get("pending") or {}
        committed = tracker.get("committed") or {}
        pending_key = (pending.get("key") or [[], None, []])[0]
        committed_key = (committed.get("key") or [[], None, []])[0]
        lines.append(
            "  seq=%s t=%.3f f=%s low=%s layout=%s bad=%s hand=%s drawn=%s events=%s "
            "pending_count=%s pending=%s committed=%s" % (
                rec.get("seq"), rec.get("t", 0.0), rec.get("frame"),
                own.get("low_confidence"), own.get("layout_incomplete"),
                ",".join(bad) or "-",
                " ".join(own_key[0]), own_key[1],
                ";".join(events) or "-",
                tracker.get("pending_count"),
                " ".join(pending_key), " ".join(committed_key),
            )
        )
    return lines


def _snapshot():
    with _LOCK:
        items = list(_RING)
    if _PERFORMANCE is None:
        return items
    timings = _PERFORMANCE.snapshot()
    return [(dict(rec, performance=timings.get((rec["frame"], rec["t"]))), img)
            for rec, img in items]


def _dump_failure(now, issues, context):
    global _DUMP_INDEX
    items = _snapshot()
    # 牌谱可以跳转或切换视角。只标记故障发生时的界面，不丢弃现场，
    # 也不因为滚动窗口中较早的画面而忽略真正的对局问题。
    replay = sum(_replay_controls_visible(img) for _, img in items[-3:] if img is not None) >= 2
    context = dict(context, replay_controls_visible=replay)
    _DUMP_INDEX += 1
    kinds = []
    for issue in issues:
        kind = str(getattr(issue, "kind", type(issue).__name__))
        if kind not in kinds:
            kinds.append(kind)
    stamp = datetime.now().strftime("%H%M%S")
    name = f"failure_{_DUMP_INDEX:02d}_{stamp}_" + "_".join(kinds)[:60]
    folder = OUT_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    records = []
    for idx, (rec, image) in enumerate(items, 1):
        records.append(rec)
        if image is None:
            continue
        fname = f"{idx:02d}_seq{rec['seq']:05d}_t{rec['t']:.3f}_f{rec['frame']}.jpg"
        try:
            image.save(folder / fname, format="JPEG", quality=88)
            files.append({"seq": rec["seq"], "t": rec["t"], "frame": rec["frame"], "file": fname})
        except Exception:
            pass
    payload = {
        "dumped_at": time.time(),
        "blocked_at": float(now),
        "context": _jsonable(context),
        "issues": [_issue_dict(x) for x in issues],
        "ring_size": len(items),
        "files": files,
        "records": _jsonable(records),
    }
    (folder / "failure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        (folder / "summary.txt").write_text(
            "\n".join(_summary_lines(records, issues, float(now), context)) + "\n",
            encoding="utf-8")
    except Exception:
        pass
    tag = " [牌谱回放]" if replay else ""
    _say(f"[diag]{tag} blocked window saved: {folder}")
    return folder


def _patched_fs_process(self, img, *args, **kwargs):
    t = kwargs.get("t", args[0] if len(args) > 0 else 0.0)
    frame = kwargs.get("frame", args[1] if len(args) > 1 else -1)
    previous = getattr(self, "_own_cache", None)
    try:
        cache_info = _own_cache_info(self, img, previous)
    except Exception:
        cache_info = {"error": traceback.format_exc(limit=1)}
    sig = _ORIG_FS_PROCESS(self, img, *args, **kwargs)
    try:
        obs = getattr(sig, "own", None)
        cache_info["returned_is_cached"] = bool(
            previous is not None and obs is previous[1])
    except Exception:
        pass
    try:
        _log_frame(self, img, sig, t, frame, cache_info)
    except Exception:
        pass
    return sig


def _dump_if_blocked(session, update, now, where):
    try:
        if getattr(session, "_diag_block_dumped", False):
            return
        issues = list(getattr(update, "blocking_issues", []) or [])
        note = getattr(update, "note", "") or ""
        if not issues:
            if not getattr(update, "blocked", False):
                return
            from majsoul_eye.state.event_fusion import FusionIssue
            kind = "event_time_reversal" if "时间倒退" in note else "runtime_blocked"
            issues = [FusionIssue(kind, note or "会话暂停", t=float(now))]
        if _dump_failure(now, issues, {"where": where, "note": note}) is not None:
            session._diag_block_dumped = True
    except Exception:
        _say("[diag] 保存暂停现场失败 " + traceback.format_exc(limit=2))


def _patched_advance(self, now, *args, **kwargs):
    update = _ORIG_ADVANCE(self, now, *args, **kwargs)
    _dump_if_blocked(self, update, float(now), "LiveSession.advance")
    return update


def _patched_flush(self):
    update = _ORIG_FLUSH(self)
    with _LOCK:
        last_t = _RING[-1][0]["t"] if _RING else 0.0
    _dump_if_blocked(self, update, float(last_t), "LiveSession.flush")
    return update


def _patched_interrupt(self, note, issues=None):
    update = _ORIG_INTERRUPT(self, note, issues)
    with _LOCK:
        last_t = _RING[-1][0]["t"] if _RING else 0.0
    _dump_if_blocked(self, update, update.blocking_issues[0].t
                     if update.blocking_issues else last_t, "LiveSession.interrupt")
    return update


def install():
    global _INSTALLED, _ORIG_FS_PROCESS, _ORIG_ADVANCE, _ORIG_FLUSH, _ORIG_INTERRUPT
    if _INSTALLED:
        return
    from majsoul_eye.state.frame_stream import FrameStream
    from majsoul_eye.state.live_session import LiveSession

    _ORIG_FS_PROCESS = FrameStream.process
    FrameStream.process = _patched_fs_process
    _ORIG_ADVANCE = LiveSession.advance
    LiveSession.advance = _patched_advance
    _ORIG_FLUSH = LiveSession.flush
    LiveSession.flush = _patched_flush
    _ORIG_INTERRUPT = LiveSession.interrupt
    LiveSession.interrupt = _patched_interrupt
    _INSTALLED = True


def _close_log():
    global _JSONL_FILE
    try:
        if _JSONL_FILE is not None:
            _JSONL_FILE.flush()
            _JSONL_FILE.close()
    except Exception:
        pass
    _JSONL_FILE = None


atexit.register(_close_log)


def _instrument(monitor):
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.mortal.client import MortalHost
    from majsoul_eye.state import frame_stream as fs
    from majsoul_eye.state.live_session import LiveSession
    from majsoul_eye.state.opponent_stream import OpponentCurveReader, OpponentStreamTracker
    from majsoul_eye.state.streaming_fusion import StreamingFuser
    from majsoul_eye.vision.field_reader import FieldReader

    for owner, method, metric in (
        (fs.own_hand, "read_own_hand", "hand_ms"),
        (fs.OwnHandTracker, "update", "hand_ms"),
        (fs.river_grid, "read_river_grid", "river_ms"),
        (fs.RiverTracker, "update", "river_ms"),
        (OpponentCurveReader, "read", "opponent_ms"),
        (OpponentStreamTracker, "update", "opponent_ms"),
        (FrameRuntime, "_read_meld_snapshot", "meld_ms"),
        (FieldReader, "read", "field_ms"),
        (StreamingFuser, "advance", "fusion_ms"),
        (LiveSession, "add_own", "submit_ms"),
        (LiveSession, "add_opp", "submit_ms"),
        (MortalHost, "acquire", "host_wait_ms"),
        (LiveSession, "_exchange", "mortal_ms"),
        (sys.modules[__name__], "_log_frame", "diag_ms"),
        (sys.modules[__name__], "_own_cache_info", "diag_ms"),
    ):
        setattr(owner, method, monitor.timed(metric, getattr(owner, method)))


def main(argv=None):
    global _PERFORMANCE
    install()
    _say(f"[diag] output: {OUT_DIR}")
    _say(f"[diag] frames: {FRAMES_LOG}")
    _say("[diag] run_advisor starting with diagnostics")
    from scripts import run_advisor
    from majsoul_eye.performance import PerformanceMonitor
    _PERFORMANCE = PerformanceMonitor(OUT_DIR, capacity=RING_FRAMES * 2)
    _instrument(_PERFORMANCE)
    _say(f"[diag] performance: {OUT_DIR / 'performance.jsonl'}")
    args = list(sys.argv[1:] if argv is None else argv)
    report = REPO / "out" / "advisor_report.json"
    before = report.stat().st_mtime_ns if report.exists() else None
    try:
        return run_advisor.main(args, diagnostic_dir=OUT_DIR, diagnostic_snapshot=_snapshot,
                                performance=_PERFORMANCE)
    finally:
        _PERFORMANCE.close()
        if _PERFORMANCE.error:
            _say(f"[diag] 性能记录失败：{_PERFORMANCE.error}")
        _close_log()
        # 主程序默认覆盖上一轮报告。保留启动入口兼容性，并将本次新写的
        # 报告和截图放在同一目录。显式指定 --report 时遵循调用方路径。
        if not any(arg == "--report" or arg.startswith("--report=") for arg in args):
            try:
                if report.exists() and report.stat().st_mtime_ns != before:
                    shutil.copyfile(report, OUT_DIR / report.name)
            except OSError as exc:
                _say(f"[diag] 保存本次运行报告失败：{exc}")


if __name__ == "__main__":
    raise SystemExit(main())
