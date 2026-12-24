"""同帧上家弃牌与自家摸牌的提交顺序，以及无 issue 暂停快照。"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from majsoul_eye.protocol import Event
from majsoul_eye.state.live_session import LiveSession
from majsoul_eye.state.opponent_stream import OpponentHint
from majsoul_eye.state.river_tracker import RiverTracker
from majsoul_eye.state.streaming_fusion import StreamingFuser


def test_order():
    for score, sideways, fast in [(.93, False, True), (.57, False, False),
                                  (.98, True, False)]:
        tracker = RiverTracker(fast_draw=True)
        tracker.prime({"left": []}, t=0)
        grid = {"left": [SimpleNamespace(occupied=True, order=0, label="1p",
                                         score=score, sideways=sideways)]}
        fuser = StreamingFuser(eager=True)
        assert not tracker.update(grid, t=1, frame=1)
        fuser.add_own([Event("tsumo", actor=0, pai="F", t=1)])
        events = tracker.update(grid, t=1.14, frame=2)
        assert bool(events) == fast
        fuser.add_river(events)
        assert not fuser.advance(1.14, eager_cap=tracker.eager_limit(1.14)).events
        fuser.add_river(tracker.update(grid, t=1.4, frame=3))
        fuser.add_opp([OpponentHint("draw", "left", .99),
                       OpponentHint("discard", "left", 1., tsumogiri=False)])
        assert tracker.eager_limit(1.4) is None
        released = fuser.advance(1.4)
        assert [(e.kind, e.actor) for e in released.events] == [
            ("tsumo", 3), ("dahai", 3), ("tsumo", 0)]
        assert not fuser.flush().events
    tracker.prime({"left": []}, t=2)
    tracker.update(grid, t=3, frame=4)
    tracker.update({"left": []}, t=3.1, frame=5)
    assert tracker.eager_limit(3.1) is None


def test_dump():
    with TemporaryDirectory() as tmp, patch.dict(os.environ, MAJSOUL_DIAG_OUT=tmp):
        spec = importlib.util.spec_from_file_location("diag_test", ROOT / "majsoul-diag/run_diag.py")
        diag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(diag)
        diag._RING.append((dict(t=1., seq=1, frame=1), Image.new("RGB", (1920, 1080))))
        session = LiveSession.__new__(LiveSession)
        session._blocking_issues = []
        session._last_event_t = 1.
        update = session._commit([Event("tsumo", actor=3, pai="?", t=.99)])
        assert update.blocked and not update.blocking_issues
        diag._ORIG_ADVANCE = LiveSession.advance
        diag._ORIG_FLUSH = LiveSession.flush
        diag._patched_advance(session, 1.4)
        diag._patched_flush(session)
        folder, = diag.OUT_DIR.glob("failure_*")
        data = json.loads((folder / "failure.json").read_text("utf8"))
        assert data["issues"][0]["kind"] == "event_time_reversal"
        assert data["issues"][0]["message"] == update.note
        assert (folder / data["files"][0]["file"]).exists()
        assert (folder / "summary.txt").exists()
        diag._ORIG_INTERRUPT = LiveSession.interrupt
        diag._patched_interrupt(LiveSession.__new__(LiveSession), "主动暂停")
        assert len(list(diag.OUT_DIR.glob("failure_*runtime_blocked"))) == 1


if __name__ == "__main__":
    test_order()
    test_dump()
