"""手动保存不依赖真实游戏窗口或识别报错。"""

import json
import os
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.diagnostics import ManualCapture
from majsoul_eye.protocol import Event
from majsoul_eye.state.own_events import make_observation
from majsoul_eye.ui.advice import HudState
from majsoul_eye.ui.overlay import AdviceOverlay


class TestManualCapture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.image = Image.new("RGB", (480, 270), "#223355")
        self.hud = HudState("对家立直", "打 3s")
        discard = Event("dahai", t=1, actor=2, pai="7p", sideways=True, tsumogiri=False)
        tile = NS(order=7, label="7p", occupied=True, score=0.91, sideways=True)
        self.update = NS(runtime_update=NS(
            session=NS(committed_events=[discard, Event("reach_accepted", actor=2)]),
            signals=NS(own=make_observation(["1s"] * 3), own_events=[],
                       river_events=[discard], grids={"top": [tile]}),
            opp_hints=[NS(seat="top", tsumogiri=False, evidence="手切")]))

    def capture(self, snapshot=None):
        with patch.dict(os.environ, {"MAJSOUL_DIAG_RING_FRAMES": "8"}):
            capture = ManualCapture(self.folder, snapshot)
        self.addCleanup(capture.close)
        return capture

    def test_manual_window_is_fixed_at_click_without_blocking(self):
        capture = self.capture()
        with self.assertRaises(ValueError):
            capture.request()
        for i in range(10):
            capture.record(self.image, self.update, self.hud, t=i/4, frame=i)
        self.assertEqual(list(self.folder.iterdir()), [])
        gate = threading.Event()
        capture._writer.submit(gate.wait, 3)
        job = capture.request()
        self.assertIs(capture.request(), job)
        capture.record(self.image, self.update, self.hud, t=2.5, frame=10)
        gate.set()
        folder = job.result(timeout=5)
        self.assertTrue(folder.name.startswith("manual_"))
        data = json.loads((folder / "failure.json").read_text("utf8"))
        self.assertEqual([f["frame"] for f in data["files"]], list(range(2, 10)))
        self.assertTrue(all((folder / f["file"]).is_file() for f in data["files"]))
        rec = data["records"][-1]
        self.assertEqual(rec["sideways_slots"], {"top": [7]})
        self.assertFalse(rec["committed_events"][0]["tsumogiri"])
        self.assertEqual(rec["structure_hints"][0]["evidence"], "手切")
        self.assertEqual(rec["hud"]["title"], "对家立直")
        self.assertIn("立直成立", (folder / "summary.txt").read_text("utf8"))
        self.assertNotEqual(folder, capture.request().result(timeout=5))

    def test_diagnostic_snapshot_keeps_original_tracker_and_images(self):
        raw = {"frame": 2, "seq": 10, "t": 1.0, "tracker": {"pending_count": 1},
               "sideways_slots": {"top": [7]}}
        capture = self.capture(lambda: [(raw, self.image)])
        capture.record(self.image, self.update, self.hud, t=1.0, frame=2)
        folder = capture.request().result(timeout=5)
        data = json.loads((folder / "failure.json").read_text("utf8"))
        rec, = data["records"]
        self.assertEqual(rec["tracker"], raw["tracker"])
        self.assertNotIn("hud", raw)
        self.assertEqual(rec["committed_events"][-1]["kind"], "reach_accepted")
        self.assertEqual(data["issues"], [])

    def test_hud_reports_real_write_error_and_allows_retry(self):
        capture = self.capture()
        capture.record(self.image, self.update, self.hud, t=1, frame=1)
        overlay = AdviceOverlay.__new__(AdviceOverlay)
        overlay.root = Mock()
        overlay._title = Mock()
        overlay._save_button = Mock()
        overlay._saving = None
        overlay._closed = False
        overlay._queue = queue.Queue()
        notify = Mock()
        overlay.enable_capture(capture, notify)
        with patch.object(capture, "_write", side_effect=OSError("磁盘已满")):
            overlay._save()
            self.assertIsInstance(overlay._saving.exception(timeout=3), OSError)
            overlay._poll()
        self.assertFalse(notify.call_args.args[1])
        self.assertIn("磁盘已满", notify.call_args.args[0])
        overlay._save()
        overlay._saving.result(timeout=5)
        overlay._poll()
        self.assertTrue(notify.call_args.args[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
