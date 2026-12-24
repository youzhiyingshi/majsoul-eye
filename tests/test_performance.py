"""诊断性能监控的时间基准、事件配对、丢帧及汇总。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.performance import PerformanceMonitor


def test_delayed_draw():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        now = 101.25
        p = PerformanceMonitor(directory, clock=lambda: now)
        draw = NS(kind="tsumo", actor=0, t=1.)
        session = NS(advice_event=None, committed_events=[], advice=None)
        update = NS(active=True, started=False, blocked=False, note="",
                    runtime_update=NS(session=session, signals=NS(
                        draw_status="fast_confirm", hand_cache_hit=True, pending_river_t=1.)))
        try:
            p.begin(2, 1.25, 100., 101.23, 101.24)
            p.timed("submit_ms", lambda self, events: None)(session, [draw])
            now = 101.30
            p.finish(update)
            p.display(1.25)
            p.begin(3, 5.9, 100., 105.88, 105.89)
            now = 105.91

            def exchange(self, event):
                nonlocal now
                now += .04
                return {"type": "dahai"}

            session.advice = p.timed("mortal_ms", exchange)(session, {"type": "tsumo"})
            session.advice_event = draw
            session.committed_events = [draw]
            now = 105.96
            p.finish(update)
            now = 106.
            p.display(5.9)
            r = p.snapshot()[(3, 5.9)]
            assert (r["confirm_ms"], r["wait_ms"], r["reply_ms"]) == (250, 4660, 40)
            assert r["display"]["hud_ms"] == 40
            assert r["display"]["advice_ms"] == 5000
            assert r["capture_ms"] == 10
            assert r["draw_wait_frames"] == {"fast_confirm": 2, "hand_cache_hit": 2,
                                             "river_pending": 2}
            assert "pending_events" not in r
            p.begin(4, 6.1, 100., 106.08, 106.09)
            now = 106.11
            discard = NS(kind="discard", seat="right", t=6.05)
            p.timed("submit_ms", lambda self, events: None)(session, [discard])
            session.advice_event = NS(kind="dahai", actor=1, t=6.05)
            session.committed_events = [session.advice_event]
            session.advice = p.timed("mortal_ms", exchange)(session, {"type": "dahai"})
            now = 106.15
            p.finish(update)
            p.display(6.1, skipped=True)
            skipped = p.snapshot()[(4, 6.1)]
            assert skipped["confirm_ms"] == 60
            assert "advice_ms" not in skipped["display"]
            p.begin(5, 6.3, 100., 106.28, 106.29)
            p.failed("test")
        finally:
            p.close()
        summary = json.loads((directory / "performance_summary.json").read_text("utf8"))
        assert summary["metrics"]["advice_ms"]["count"] == 1
        assert summary["metrics"]["advice_ms"]["p95"] == 5000
        assert summary["records"] == {"frame": 4, "hud": 2, "skipped": 1}
        assert not p.error and not summary["dropped"]


if __name__ == "__main__":
    test_delayed_draw()
