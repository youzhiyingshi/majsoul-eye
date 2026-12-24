"""实战诊断回归。用牌河、曲线和手牌读数重现故障，不依赖玩家截图。"""

import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from majsoul_eye.mortal import MortalExited, MortalHost
from majsoul_eye.protocol import Event, RoundHeader
from majsoul_eye.state.auto_round import AutoRoundRuntime
from majsoul_eye.state.call_stream import resolve_opponent_ankan_pair
from majsoul_eye.state.event_fusion import fuse_events
from majsoul_eye.state.frame_runtime import FrameRuntime
from majsoul_eye.state.frame_stream import FrameSignals, FrameStream
from majsoul_eye.state.live_session import LiveSession, expand_riichi_events
from majsoul_eye.state.opponent_stream import OpponentCurveReader, OpponentStreamTracker
from majsoul_eye.state.own_events import OwnHandTracker, make_observation
from majsoul_eye.state.river_tracker import RiverRemoval, RiverTracker
from majsoul_eye.ui.advice import AdvicePresenter
from majsoul_eye.vision import own_hand, river_grid
from majsoul_eye.vision.meld_reader import MeldSnapshot, read_meld_snapshot


def slot(order, label, score=0.95):
    return SimpleNamespace(order=order, label=label, score=score, occupied=True)


def curve(*runs):
    out = np.zeros(720, dtype=np.float32)
    for lo, hi in runs:
        out[lo:hi] = 40
    return {"right": out}


class DiagRegressionTests(unittest.TestCase):
    def test_discard_missed_between_frames_requires_exact_meld(self):
        for seat, labels, expected in [
            ("right", ["3p", "2p", "1p"], True),
            ("right", ["3p", "2p", "?"], False),
            ("right", ["4p", "3p", "2p"], False),
            ("left", ["3p", "2p", "1p"], False),
        ]:
            rt = FrameRuntime(Mock(), frame_stream=Mock())
            rt._unseen_own_discard = Event("dahai", actor=0, t=495.792,
                                           pai="1p", conf=.94, source="own_hand")
            discard = Event("dahai", actor=1 if seat == "right" else 3, t=497.856,
                            pai="9s", conf=.95)
            with patch.object(rt, "_read_meld_snapshot",
                              return_value=MeldSnapshot.from_labels(seat, labels)):
                result = rt._call_before_discard(None, seat, discard, {}, [])
            self.assertEqual(result is not None, expected)
            if expected:
                self.assertEqual((result.kind, result.pai, result.target), ("chi", "1p", 0))
                self.assertTrue(rt.opp_tracker.state[seat].awaiting_post_call)
                self.assertFalse(rt._used_removal_idx)

    def test_old_tile_glitch_does_not_delay_upstream_discard(self):
        tr = RiverTracker()
        old = [slot(0, "7m", 0.48), slot(1, "8p")]
        tr.prime({"left": old}, t=0)
        new = slot(2, "7p")
        tr.update({"left": [slot(0, "9m", 0.2), old[1], new]}, t=1)
        out = tr.update({"left": [slot(0, "7m"), old[1], new]}, t=1.3)
        self.assertEqual([(e.pai, e.t) for e in out], [("7p", 1)])

    def test_replay_multi_turn_jump_ends_only_replay(self):
        for replay in [False, True]:
            runtime = Mock()
            sig = FrameSignals(make_observation(["1m"] * 3), {}, [], [],
                               multiple_river_jumps=True)
            runtime.process.return_value = SimpleNamespace(
                signals=sig, session=SimpleNamespace(blocked=False))
            auto = AutoRoundRuntime(runtime_factory=Mock(), watch_stream_factory=Mock)
            auto._runtime = runtime
            auto._in_replay = replay
            result = auto.process(Image.new("RGB", (64, 64)), t=10)
            self.assertEqual(result.active, not replay)
            self.assertFalse(result.blocked)
            self.assertEqual("跳巡" in result.note, replay)

    def test_high_confidence_white_dragon_still_checks_orientation(self):
        for sideways in (True, False):
            canvas = Image.new("RGB", (576, 384), (50, 81, 132))
            cx, cy = map(round, river_grid.slot_center("top", 3, 2))
            w, h = (96, 60) if sideways else (64, 82)
            canvas.paste("white", (cx-w//2, cy-h//2, cx+w//2, cy+h//2))
            with patch.object(river_grid, "rectify_river", return_value=canvas):
                _, slots = river_grid.read_river_slots(
                    canvas, "top", classifier=lambda _: [("P", 0.98)])
            self.assertEqual(slots[8].sideways, sideways)

    def test_cut_in_cannot_replace_baseline_with_isolated_cells(self):
        tr = RiverTracker()
        old = [slot(i, label) for i, label in enumerate("P W 9s 9s P 6p 4p 6s".split())]
        tr.prime({"top": old}, t=0)
        for t in (0.3, 0.6):
            tr.update({"top": [old[0], slot(3, "P"), slot(15, "S")]}, t=t)
        new = slot(8, "6s")
        new.sideways = True
        tr.update({"top": old+[new]}, t=1)
        events = tr.update({"top": old+[new]}, t=1.3)
        self.assertEqual([(e.pai, e.sideways) for e in events], [("6s", True)])
        self.assertFalse(tr.removals or tr.resyncs)

    def test_riichi_choice_popup_leaves_real_slot_empty(self):
        tr = RiverTracker()
        old = [slot(0, "8p"), slot(1, "4s")]
        tr.prime({"self": old}, t=0)
        for t in (0.4, 0.8, 1.6, 2.0):
            tr.update({"self": old+[slot(14, "2p"), slot(20, "C")]}, t=t)
        new = slot(2, "8s")
        new.sideways = True
        tr.update({"self": old+[new]}, t=3)
        events = tr.update({"self": old+[new]}, t=3.3)
        self.assertEqual([(e.pai, e.sideways) for e in events], [("8s", True)])
        self.assertFalse(tr.removals or tr.resyncs)

    def test_sparse_first_turn_uses_three_consistent_frames(self):
        tracker = OpponentStreamTracker()
        tracker.schedule_discard("right", 0)
        for t in (0, 0.4, 0.8):
            tracker.update(curve((88, 674)) if t != 0.8 else curve(), t=t)
        self.assertIn(("right", 0), tracker.pending_discards())
        out = tracker.update(curve((88, 674)), t=1.1)
        self.assertEqual([e.kind for e in out], ["draw", "discard"])
        self.assertFalse(tracker.pending_discards())

    def test_pending_discard_can_catch_up_but_not_bypass_failure(self):
        from majsoul_eye.state.streaming_fusion import StreamingFuser
        from majsoul_eye.state.opponent_stream import OpponentHint
        for late in (False, True):
            fuser = StreamingFuser(eager=True)
            fuser.add_river([Event("dahai", actor=1, pai="9s", t=1)])
            fuser.add_own([Event("tsumo", actor=0, pai="1p", t=1.5)])
            waiting = {(1, 1.): "等待恢复"}
            held = fuser.advance(3.1, pending_discards=waiting)
            self.assertFalse(held.events or held.blocking_issues)
            if late:
                self.assertTrue(fuser.advance(3.9, pending_discards=waiting).blocking_issues)
            else:
                fuser.add_opp([OpponentHint("draw", "right", 0.99),
                               OpponentHint("discard", "right", 1, tsumogiri=True)])
                result = fuser.advance(3.3)
                self.assertFalse(result.blocking_issues)
                self.assertEqual([e.kind for e in result.events], ["tsumo", "dahai", "tsumo"])

    def test_right_four_vs_five(self):
        for center, label, expected in [(False, "5p", "4p"), (True, "5p", "5p"),
                                        (False, "5pr", "5pr")]:
            canvas = Image.new("RGB", (576, 384), (50, 81, 132))
            cx, cy = map(round, river_grid.slot_center("right", 4, 0))
            pen = ImageDraw.Draw(canvas)
            pen.rectangle((cx-32, cy-41, cx+32, cy+41), fill="white")
            for dx in (-13, 13):
                for dy in (-18, 18):
                    x, y = cx+dx, cy+dy
                    pen.ellipse((x-9, y-9, x+9, y+9), outline="black", width=4)
            if center:
                pen.ellipse((cx-8, cy-8, cx+8, cy+8), outline="red", width=4)
            _, slots = river_grid.read_river_slots(
                canvas, "right", classifier=lambda im: [(label, .20)], canvas=canvas)
            self.assertEqual(slots[4].label, expected)

    def test_top_nine_keeps_orientation(self):
        pic = Image.new("RGB", (78, 88), "white")
        pen = ImageDraw.Draw(pic)
        for x in (14, 39, 64):
            for y in (28, 44, 60):
                pen.ellipse((x-8, y-7, x+8, y+7), fill="red" if x == 39 else "black")
        self.assertTrue(river_grid._upright_nine(pic))
        self.assertFalse(river_grid._upright_nine(pic.rotate(90)))
        self.assertFalse(river_grid._upright_nine(Image.new("RGB", pic.size, "white")))

    def test_right_discard_after_sideways(self):
        canvas = Image.new("RGB", (576, 384), (50, 81, 132))
        pen = ImageDraw.Draw(canvas)
        for col in range(3):
            pen.rectangle(river_grid.slot_box("right", col, 2), fill="white")
        with patch.object(river_grid, "sideways_crop", return_value=None):
            _, prev = river_grid.read_river_slots(canvas, "right", canvas=canvas,
                                                  classifier=lambda im: [("C", .96)])
            prev[12].sideways = True
            for agreed in (True, False):
                guesses = iter([[("C", .29), ("1m", .24)], [("1m", .82)],
                                [("1m" if agreed else "2m", .92)]])
                _, out = river_grid.read_river_slots(
                    canvas, "right", canvas=canvas, previous=prev, recheck=14,
                    classifier=lambda im: next(guesses))
                self.assertEqual(out[14].label, "1m" if agreed else "C")

    def test_top_sideways_four_dots_with_weak_rotated_classifier(self):
        for horizontal in (True, False):
            canvas = Image.new("RGB", (576, 384), (50, 81, 132))
            cx, cy = map(round, river_grid.slot_center("top", 3, 2))
            w, h = (96, 62) if horizontal else (64, 82)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((cx-w//2, cy-h//2, cx+w//2, cy+h//2), fill="white")
            for dx in (-20, 20) if horizontal else (-13, 13):
                for dy in (-13, 13) if horizontal else (-18, 18):
                    x, y = cx + dx, cy + dy
                    draw.ellipse((x-9, y-9, x+9, y+9), outline="black", width=4)

            def classify(im):
                if im.height > 1.35 * im.width:
                    return [("2p", 0.29), ("1p", 0.20)]
                return [("4p", 0.69), ("8p", 0.08)]

            with patch.object(river_grid, "rectify_river", return_value=canvas):
                _, slots = river_grid.read_river_slots(canvas, "top", classifier=classify)
            self.assertEqual((slots[8].label, slots[8].sideways), ("4p", horizontal))

    def test_riichi_animation_defers_same_frame_draw_until_confirmation(self):
        base = [slot(i, p) for i, p in enumerate(["W", "1s", "8m"])]
        tracker = RiverTracker()
        tracker.prime({"left": base}, t=0)
        stream = Mock()
        stream.river_tracker = tracker
        stream.own_tracker = SimpleNamespace(meld_candidates=[], call_candidates=[])
        proc = Mock()
        proc.read_action.return_value = {"type": "none"}
        hand = tuple("3m 5m 7m 1p 3p 4p 5p 6p 6p 2s 2s 3s 7s".split())
        header = RoundHeader(oya=3, dora_marker="3s", tehais=(hand,) + (("?",) * 13,) * 3)
        session = LiveSession(header, mortal=proc, eager=True)
        reader = SimpleNamespace(frame_w=8, frame_h=8, read=lambda im: {})
        opp = Mock()
        opp.update.return_value = []
        runtime = FrameRuntime(session, frame_stream=stream, curve_reader=reader,
                               opp_tracker=opp)
        tile = slot(3, "5s", 0.895)
        tile.sideways = True
        clean = base + [tile]
        extra = [slot(4, "2m"), slot(5, "P"), slot(8, "S"), slot(11, "P")]
        frames = [(1, clean + [slot(5, "P", 0.351)]),
                  (1.385, [slot(i, "P") for i in range(10)]),
                  (1.773, clean + extra), (2.165, clean + extra),
                  (2.436, clean + extra), (2.686, clean)]
        for j, (t, row) in enumerate(frames):
            grids = {"left": row}
            river = tracker.update(grids, t=t, frame=j)
            own = [Event("tsumo", actor=0, pai="3p", t=1)] if j == 1 else []
            stream.process.return_value = FrameSignals(None, grids, own, river, t=t)
            if river:
                opp.update.return_value = [
                    Event("tsumo", actor=3, t=0.99, pai="?"),
                    Event("dahai", actor=3, t=1, tsumogiri=False)]
            result = runtime.process(Image.new("RGB", (8, 8)), t=t, frame=j)
            self.assertFalse(result.session.blocked, result.session.note)
            if j < 5:
                self.assertEqual(session.committed_events, [])
        events = session.committed_events
        self.assertEqual([(e.kind, e.actor) for e in events],
                         [("tsumo", 3), ("reach", 3), ("dahai", 3),
                          ("reach_accepted", 3), ("tsumo", 0)])
        self.assertEqual((events[2].pai, events[2].t), ("5s", 1))
        self.assertEqual([e.t for e in events], sorted(e.t for e in events))
        self.assertFalse(tracker.removals)
        self.assertFalse(tracker.resyncs)

    def test_riichi_with_high_scoring_specks_needs_clean_confirmation(self):
        tracker = RiverTracker()
        base = [slot(i, "1p") for i in range(11)]
        tracker.prime({"top": base}, t=0)
        tile = slot(11, "7p", 0.91)
        tile.sideways = True
        noisy = base + [tile, slot(12, "P", 0.71), slot(18, "P", 0.86), slot(19, "S", 0.30)]
        for t in (1, 1.3):
            self.assertFalse(tracker.update({"top": noisy}, t=t))
        events = tracker.update({"top": base + [tile]}, t=1.675)
        self.assertEqual([(e.pai, e.sideways, e.t) for e in events], [("7p", True, 1)])
        self.assertIsNone(tracker.pending_riichi_time(1.675))

    def test_riichi_survives_weak_animation_and_keeps_initial_timestamp(self):
        tracker = RiverTracker()
        base = [slot(0, "P")]
        tracker.prime({"left": base}, t=0)
        sideways = slot(1, "2s", 0.74)
        sideways.sideways = True
        noisy = base + [sideways, slot(6, "1p", 0.20), slot(13, "1p", 0.22)]
        for t in (1, 1.25):
            self.assertFalse(tracker.update({"left": noisy}, t=t))
        obscured = base + [slot(1, "8s", 0.36), slot(2, "8s", 0.20)]
        for t in (1.50, 1.75, 2, 2.25):
            self.assertFalse(tracker.update({"left": obscured}, t=t))
        events = tracker.update({"left": base + [sideways]}, t=2.54)
        self.assertEqual([(e.pai, e.t, e.sideways) for e in events], [("2s", 1, True)])
        self.assertEqual([e.kind for e in expand_riichi_events(events)],
                         ["reach", "dahai", "reach_accepted"])

    def test_duplicate_horizontal_overlay_waits_for_real_discard(self):
        for seat, previous, actual in (("right", "1s", "9s"), ("left", "F", "4s")):
            tracker = RiverTracker()
            base = [slot(0, "S"), slot(1, previous)]
            tracker.prime({seat: base}, t=0)
            conflict = [base[0], slot(1, "8s"), slot(2, "8s")]
            conflict[1].sideways = conflict[2].sideways = True
            for t in (1, 1.25, 2, 3):
                self.assertFalse(tracker.update({seat: conflict}, t=t))
            clean = base + [slot(2, actual)]
            self.assertFalse(tracker.update({seat: clean}, t=3.2))
            events = tracker.update({seat: clean}, t=3.45)
            self.assertEqual([(e.pai, e.t, e.sideways) for e in events],
                             [(actual, 1, False)])

    def test_riichi_animation_with_both_hand_edges_visible_keeps_session(self):
        obscured = make_observation(["3m", "3m"])
        obscured.layout_incomplete = True
        obscured.concealed[0].box = (243, 917, 332, 1058)
        obscured.concealed[1].box = (1490, 917, 1579, 1058)
        runtime = Mock()
        manager = AutoRoundRuntime(runtime_factory=Mock(), watch_stream_factory=Mock())
        manager._runtime = runtime
        image = Image.new("RGB", (8, 8))
        for t, obs in [(0, obscured), (0.82, obscured), (1.12, make_observation(["3m"] * 13))]:
            runtime.process.return_value = SimpleNamespace(
                session=SimpleNamespace(blocked=False), signals=SimpleNamespace(own=obs))
            self.assertTrue(manager.process(image, t=t).active)
        runtime.close.assert_not_called()
        obscured.concealed[1].box = (333, 917, 422, 1058)
        self.assertFalse(obscured.center_obscured)

    def test_four_dot_geometry_requires_four_corners_and_clear_center(self):
        face = Image.new("L", (72, 96), 237)
        draw = ImageDraw.Draw(face)
        for x in (21, 51):
            for y in (29, 67):
                draw.ellipse((x-9, y-9, x+9, y+9), outline=52, width=4)
            self.assertEqual(river_grid.has_four_dots(face), x == 51)
        draw.ellipse((29, 41, 43, 55), fill=45)
        self.assertFalse(river_grid.has_four_dots(face))

    def test_revealed_requires_an_entire_row_of_small_tiles(self):
        obs = make_observation(["1p"] * 10)
        for tile in obs.concealed:
            tile.box = (0, 0, 76, 86)
        self.assertFalse(obs.revealed)
        obs.layout_incomplete = True
        self.assertTrue(obs.revealed)
        obs.concealed[-1].box = (0, 0, 90, 137)
        self.assertFalse(obs.revealed)
        obs.concealed.pop()
        self.assertFalse(obs.revealed)

    def test_ankan_preserves_red_five_from_hand_difference(self):
        hand = "1p 2p 3p 1s 2s 3s 4s 5s 6s E".split()
        before = make_observation(hand + ["5p"] * 3, "5pr")
        after = make_observation(hand)
        after.melds = make_observation(["?", "5p", "5p", "?"]).concealed
        kan = OwnHandTracker()._detect_kan(before, after, 1, 4)
        self.assertEqual((kan.kind, kan.pai), ("ankan", "5p"))
        self.assertCountEqual(kan.consumed, ["5p"] * 3 + ["5pr"])

    def test_confirmed_ankan_jitter_does_not_block_fast_discard(self):
        def observed(red):
            obs = make_observation("1p 2p 3p 1s 2s 3s 4s 5s 6s E".split())
            obs.melds = make_observation(["?", "5p", red, "?"]).concealed
            obs.melds[0].back = obs.melds[-1].back = True
            return obs

        tracker = OwnHandTracker()
        tracker.prime(observed("5pr"))
        jitter = observed("C")
        self.assertFalse(tracker.update(jitter, t=1))
        self.assertTrue(tracker.settled_without_draw(jitter))
        jitter.melds[0].back = False
        self.assertFalse(tracker.settled_without_draw(jitter))
        jitter = observed("C")
        jitter.concealed[0].label = "7s"
        self.assertFalse(tracker.settled_without_draw(jitter))

    def test_single_draw_during_discard_needs_exact_remaining_hand(self):
        remaining = "3m 5m 2p 6p 6p 8p 1s 2s 6s 6s 9s 9s".split()
        tr = OwnHandTracker()
        tr.prime(make_observation(remaining + ["P"]))
        flying = make_observation(remaining, "5s")
        flying.layout_incomplete = True
        self.assertFalse(tr.update(flying, t=1, frame=1))
        after = make_observation(remaining + ["5s"])
        self.assertFalse(tr.update(after, t=1.34, frame=2))
        events = tr.update(after, t=2.39, frame=3)
        self.assertEqual([(e.kind, e.pai, e.frame, e.tsumogiri) for e in events],
                         [("tsumo", "5s", 1, None), ("dahai", "P", 2, False)])
        self.assertFalse(tr.desyncs)
        self.assertFalse(tr.update(after, t=2.7))

    def test_unconfirmed_draw_does_not_hide_desync(self):
        remaining = "3m 5m 2p 6p 6p 8p 1s 2s 6s 6s 9s 9s".split()
        after = make_observation(remaining + ["5s"])
        for reason in ("different", "weak", "extra_missing", "stale", "ambiguous", "meld"):
            with self.subTest(reason=reason):
                tr = OwnHandTracker()
                tr.prime(make_observation(remaining + ["P"]))
                obs = make_observation(remaining, "5s")
                obs.layout_incomplete = True
                if reason == "different":
                    obs.concealed[-1].label = "P"
                if reason == "weak":
                    obs.drawn.score = 0.4
                if reason == "extra_missing":
                    obs.concealed.pop()
                if reason == "ambiguous":
                    other = make_observation(remaining, "9s")
                    other.layout_incomplete = True
                    tr.update(other, t=0.9)
                if reason == "meld":
                    obs.melds = make_observation(["C"] * 3).concealed
                tr.update(obs, t=1)
                t = 3 if reason == "stale" else 1.34
                self.assertFalse(tr.update(after, t=t))
                self.assertFalse(tr.update(after, t=t+0.3))
                self.assertEqual(len(tr.desyncs), 1)

    def test_replay_diagnostic_requires_separate_gold_buttons(self):
        script = Path(__file__).resolve().parents[1] / "majsoul-diag" / "run_diag.py"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"MAJSOUL_DIAG_OUT": tmp}):
            visible = runpy.run_path(str(script))["_replay_controls_visible"]
            table = Image.new("RGB", (1920, 1080), (30, 44, 80))
            for left, right in ((620, 717), (842, 942), (1140, 1271)):
                self.assertFalse(visible(table))
                table.paste((230, 163, 67), (left, 785, right, 837))
            self.assertTrue(visible(table.resize((1280, 720))))
            table.paste((230, 163, 67), (620, 785, 1271, 837))
            self.assertFalse(visible(table))

    def test_one_frame_called_tile_requires_independent_hand_evidence(self):
        for name, score, order, expected in [
                ("1p", 0.95, 1, True), ("2p", 0.95, 1, False),
                ("1p", 0.35, 1, False), ("1p", 0.95, 2, False)]:
            tr = RiverTracker()
            old = [slot(0, "9m")]
            tr.prime({"self": old}, t=0)
            tr.note_own_discard(Event("dahai", actor=0, pai="1p", t=1))
            self.assertFalse(tr.update({"self": old + [slot(order, name, score)]}, t=1.7))
            self.assertFalse(tr.update({"self": old}, t=2.1))
            self.assertFalse(tr.update({"self": old}, t=2.4))
            self.assertEqual(tr.removals, [RiverRemoval("self", 1, "1p", 2.1)]
                             if expected else [])

    def test_hovered_side_meld_recovers_face_and_rechecks_slanted_neighbor(self):
        table = Image.new("RGB", (1920, 1080), (55, 85, 143))
        table.paste((134, 182, 209), (1522, 110, 1575, 149))
        pieces = [SimpleNamespace(x=x, y=y, w=w, h=h, note="")
                  for x, y, w, h in [(1488, 55, 67, 30), (1496, 81, 68, 39),
                                     (1522, 110, 53, 39)]]

        def extract(im, *args, **kwargs):
            self.assertGreater(im.getpixel((1540, 120))[0], 200)
            self.assertEqual(im.getpixel((1520, 90)), (55, 85, 143))
            return pieces

        def classify(im, **kwargs):
            return [{(30, 67): ("7p", 0.81), (39, 68): ("6p", 0.2),
                     (27, 60): ("6p", 0.61), (53, 39): ("8p", 0.79)}
                    .get(im.size, ("1p", 0.15))]

        with patch("majsoul_eye.vision.meld_reader.extract.extract_melds", extract):
            snap = read_meld_snapshot(table, "right", classifier=classify)
        self.assertEqual([t.label for t in snap.tiles], ["7p", "6p", "8p"])
        self.assertEqual(table.getpixel((1540, 120)), (134, 182, 209))

    def test_opening_gap_orders_three_first_discards_and_hand_swap(self):
        before = "3m 3p 7p 8p 9p 1s 3s 4s 6s 6s E W C".split()
        after = before[:-1] + ["4m"]
        partial = make_observation(before[:-1])
        partial.layout_incomplete = True
        initial = {"right": [slot(0, "C")], "top": [], "left": [], "self": []}
        now = dict(initial, top=[slot(0, "E")], left=[slot(0, "1s")],
                   self=[slot(0, "C")])
        fs = FrameStream(classifier=Mock())
        fs.river_tracker.prime(initial, t=0)
        fs.own_tracker.prime(make_observation(before), t=0)
        session = SimpleNamespace(header=RoundHeader(oya=1), committed_events=[
            Event("tsumo", actor=1, pai="?"), Event("dahai", actor=1, pai="C")])
        rt = FrameRuntime(session, frame_stream=fs)
        with patch.object(own_hand, "read_own_hand", side_effect=[
                make_observation(before), partial, make_observation(after)]), patch.object(
                river_grid, "read_river_grid", side_effect=[initial, now, now, now]):
            signals = [fs.process(Image.new("RGB", (192, 108), color), t=t)
                       for t, color in [(0, "white"), (3, "black"),
                                        (3.4, "black"), (3.7, "black")]]
        sig = signals[2]
        hints = rt._opening_gap_hints(sig)
        fused = fuse_events(signals[3].own_events, sig.river_events, hints)
        self.assertFalse(fs.own_tracker.desyncs)
        self.assertFalse(fused.issues)
        self.assertEqual([(e.actor, e.kind, e.pai) for e in fused.events], [
            (2, "tsumo", "?"), (2, "dahai", "E"), (3, "tsumo", "?"),
            (3, "dahai", "1s"), (0, "tsumo", "4m"), (0, "dahai", "C")])
        self.assertFalse(fused.events[-1].tsumogiri)
        session.committed_events = []
        self.assertFalse(rt._opening_gap_hints(sig))

    def test_gap_cannot_explain_different_or_multiple_missing_tiles(self):
        before = "3m 3p 7p 8p 9p 1s 3s 4s 6s 6s E W C".split()
        for after in (before[:-2] + ["4m", "5m"], before[:-2] + ["4m", "C"]):
            tr = OwnHandTracker()
            tr.prime(make_observation(before))
            for t in (3.1, 3.4):
                self.assertFalse(tr.update(make_observation(after), t=t,
                    gap_discard=Event("dahai", actor=0, pai="C", t=3)))
            self.assertEqual(len(tr.desyncs), 1)

    def test_hover_tint_does_not_remove_or_duplicate_discard(self):
        tr = RiverTracker()
        for j, color in enumerate([(220, 220, 220)] * 2
                                  + [(134, 182, 209)] * 4 + [(220, 220, 220)] * 2):
            table = Image.new("RGB", (576, 384), (55, 85, 143))
            table.paste(color, river_grid.slot_box("right", 0, 0))
            with patch.object(river_grid, "rectify_river", return_value=table):
                _, slots = river_grid.read_river_slots(
                    table, "right", classifier=lambda im: [("S", 0.98)])
            self.assertEqual([s.order for s in slots if s.occupied], [0])
            self.assertFalse(tr.update({"right": slots}, t=j * 1.0))
        self.assertFalse(tr.removals)

    def test_glow_beside_four_dots_does_not_swallow_next_discard(self):
        table = Image.new("RGB", (576, 384), (55, 85, 143))
        box = river_grid.slot_box("left", 4, 0)
        table.paste("white", box)
        draw = ImageDraw.Draw(table)
        for x in (18, 46):
            for y in (27, 63):
                cx, cy = box[0] + x, box[1] + y
                draw.ellipse((cx-12, cy-10, cx+12, cy+10), fill=(135, 135, 135))
        next_box = river_grid.slot_box("left", 5, 0)
        x, y, _, bottom = next_box
        table.paste((190, 200, 200), (x, y, x+19, bottom))
        table.paste((209, 155, 73), (x+19, y, x+32, bottom))
        table.paste((155, 186, 145), (x+50, y, x+65, bottom))

        def classify(im):
            if im.getpixel((18, 27))[0] < 100:
                return [("4p", 0.48)]
            return [("F", 0.42)] if im.getpixel((18, 27))[0] < 200 else [("F", 0.94)]

        with patch.object(river_grid, "rectify_river", return_value=table):
            _, first = river_grid.read_river_slots(table, "left", classifier=classify)
            self.assertEqual([s.label for s in first if s.occupied], ["4p"])
            table.paste("white", next_box)
            _, second = river_grid.read_river_slots(table, "left", classifier=classify,
                                                     previous=first)
            self.assertEqual([s.label for s in second if s.occupied], ["4p", "F"])

    def test_four_dots_need_both_wide_rows_and_classifier_confirmation(self):
        for xs in ((36,), (19, 50)):
            table = Image.new("RGB", (576, 384), (55, 85, 143))
            box = river_grid.slot_box("left", 4, 0)
            table.paste("white", box)
            draw = ImageDraw.Draw(table)
            for x in xs:
                for y in (25, 63):
                    cx, cy = box[0] + x, box[1] + y
                    draw.ellipse((cx-12, cy-10, cx+12, cy+10), fill=(100, 100, 100))
            with patch.object(river_grid, "rectify_river", return_value=table):
                _, slots = river_grid.read_river_slots(table, "left", classifier=lambda im:
                    [("4p", 0.42)] if im.getpixel((xs[0], 25))[0] == 0 else [("2p", 0.30)])
            self.assertEqual(slots[4].label, "4p" if len(xs) == 2 else "2p")

    def test_blank_tile_called_from_non_upstream_seat_is_not_closed_kan(self):
        prev = MeldSnapshot.from_labels("right", [])
        curr = MeldSnapshot.from_labels("right", ["P", "P"])
        for seat in ("self", "top", "left"):
            rem = RiverRemoval(seat, 1, "P", 1654.68)
            self.assertIsNone(resolve_opponent_ankan_pair(
                "right", prev, curr, [rem], t=1654.68))
        self.assertEqual(resolve_opponent_ankan_pair(
            "right", prev, curr, [], t=1654.68).kind, "ankan")

    def test_added_kan_can_keep_previous_concealed_width(self):
        tr = OpponentStreamTracker(init_frames=3)
        tr.state["right"].init_tiles = 10
        for t in (0, 0.25, 0.5):
            tr.update(curve((174, 584)), t=t)
        tr.on_call_resolved("right", "kakan", since_t=1)
        tr.schedule_discard("right", 1.2)
        hints = tr.update(curve((174, 584)), t=1.5)
        self.assertEqual([h.kind for h in hints], ["discard"])
        self.assertFalse(tr.state["right"].awaiting_daiminkan)

    def test_low_score_after_clean_tsumogiri_requires_identical_complete_hand(self):
        hand = "3m 6m 6m 8m 2p 3p 4p 8p 8p 2s 4s 6s 8s".split()
        tr = OwnHandTracker()
        tr.prime(make_observation(hand, "9s"), t=0)
        weak = make_observation(hand)
        weak.concealed[0].score = 0.48
        self.assertFalse(tr.update(weak, t=0.5))
        self.assertFalse(tr.update(make_observation(hand), t=1))
        weak.layout_incomplete = True
        self.assertFalse(tr.update(weak, t=1.4))
        weak.layout_incomplete = False
        ev, = tr.update(weak, t=1.7)
        self.assertEqual((ev.kind, ev.pai, ev.tsumogiri), ("dahai", "9s", True))

    def test_one_stray_meld_box_cannot_replace_concealed_tile(self):
        boxes = [SimpleNamespace(x0=i * 80) for i in range(13)]
        self.assertTrue(own_hand._layout_incomplete(boxes, 12, [object()]))
        self.assertFalse(own_hand._layout_incomplete(boxes[:10], None, [object()] * 3))

    def test_far_slot_during_animation_is_not_a_discard(self):
        tr = RiverTracker()
        base = [slot(0, "2p")]
        tr.prime({"top": base}, t=1248)
        for t in (1252.831, 1253.08):
            self.assertFalse(tr.update({"top": base + [slot(10, "P")]}, t=t))
        for t in (1253.62, 1253.88):
            self.assertFalse(tr.update({"top": base}, t=t))
        ev = [e for t in (1254.428, 1254.72)
              for e in tr.update({"top": base + [slot(1, "8p")]}, t=t)]
        self.assertEqual([e.pai for e in ev], ["8p"])

    def test_first_discard_recovers_after_early_occlusion(self):
        tr = OpponentStreamTracker()
        tr.schedule_discard("right", 0.0)
        tr.update(curve(), t=0.0)
        for t in (0.3, 0.6):
            self.assertFalse(tr.update(curve((88, 674)), t=t))
        hints = tr.update(curve((88, 674)), t=1.0)
        self.assertEqual([h.kind for h in hints], ["draw", "discard"])

    def test_dealer_gap_before_hand_cut_is_not_a_call(self):
        tr = OpponentStreamTracker(init_frames=3)
        for t in (0, 0.25, 0.5):
            tr.update(curve((35, 675)), t=t)
        for t in (1, 1.25, 1.5, 1.75):
            self.assertFalse(tr.update(curve((14, 58), (125, 675)), t=t))
        self.assertFalse(tr.state["right"].meld_emitted)

    def test_hud_keeps_riichi_seats_until_round_ends(self):
        presenter = AdvicePresenter()

        def show(*events, **kw):
            session = SimpleNamespace(committed_events=list(events))
            return presenter.update(SimpleNamespace(
                runtime_update=SimpleNamespace(session=session), **kw))

        state = show(Event("reach", actor=2, t=1), active=True, started=True)
        self.assertNotIn("立直", state.title)
        state = show(Event("reach_accepted", actor=2, t=1.1), active=True)
        self.assertIn("对家立直", state.title)
        state = show(active=True, advice={"type": "dahai", "pai": "6s"})
        self.assertIn("对家立直", state.title)
        self.assertEqual(state.headline, "打 6s")
        state = show(Event("reach_accepted", actor=3, t=3), active=True)
        self.assertIn("对家、上家立直", state.title)
        self.assertNotIn("立直", show(active=False).title)
        self.assertNotIn("立直", show(active=True, started=True).title)

    def test_top_riichi_with_gray_tile_edge(self):
        # 第六格五万，连带灰边外框 98×89，亮牌面 96×62。
        canvas = Image.new("RGB", (576, 384), (50, 81, 132))
        canvas.paste((182, 182, 182), (28, 288, 126, 377))
        canvas.paste("white", (29, 289, 125, 351))

        def classify(im):
            if im.height > 1.42 * im.width:
                return [("5m", 0.95), ("5p", 0.01)]
            return [("S", 0.24), ("8m", 0.09)]

        with patch.object(river_grid, "rectify_river", return_value=canvas):
            _, slots = river_grid.read_river_slots(canvas, "top", classifier=classify)
        self.assertEqual((slots[5].label, slots[5].sideways), ("5m", True))
        tr = RiverTracker()
        base = [slot(i, p) for i, p in enumerate("9m 8p 1s 8s 3p".split())]
        tr.prime({"top": base}, t=840)
        events = [e for t in (844.925, 845.2, 845.5)
                  for e in tr.update({"top": base + [slots[5]]}, t=t)]
        self.assertEqual([(e.kind, e.actor) for e in expand_riichi_events(events)],
                         [("reach", 2), ("dahai", 2), ("reach_accepted", 2)])

    def test_vertical_tile_with_gray_edge_is_not_riichi(self):
        canvas = Image.new("RGB", (576, 384), (50, 81, 132))
        canvas.paste((180, 180, 180), (61, 18, 160, 102))
        canvas.paste("white", (86, 19, 159, 101))
        self.assertIsNone(river_grid.sideways_crop(canvas, "right", 0, 0))

    def test_emote_blocks_only_covered_hand_then_real_shrink_resumes(self):
        reader = OpponentCurveReader()
        # 分别模拟无副露的 13 张牌和已吃过一次的 10 张牌。
        for seat, start, n in (("left", 70, 13), ("right", 174, 10)):
            tr = OpponentStreamTracker(init_frames=3)
            tr.state[seat].init_tiles = n
            for t in (0, 0.25, 0.5):
                tr.update({seat: curve((start, 584))["right"]}, t=t)
            frame = Image.new("RGB", (1920, 1080), (40, 70, 110))
            x = 222 if seat == "left" else 1544
            frame.paste((12, 23, 55), (x, 352, x+154, 505))
            frame.paste("white", (x+24, 367, x+130, 492))
            short = curve((292, 584))["right"]
            with patch.object(reader, "_longest_run_curve", side_effect=lambda _: short.copy()):
                curves = reader.read(frame)
            observed = curves[seat]
            other = "right" if seat == "left" else "left"
            np.testing.assert_array_equal(curves[other], short)
            self.assertFalse(observed.any())
            for t in (1, 1.4, 1.8, 2.2):
                self.assertFalse(tr.update({seat: observed}, t=t))
            self.assertIsNone(tr.state[seat].last_shrink_t)
            self.assertFalse(tr.update({seat: short}, t=3))
            self.assertEqual([h.kind for h in tr.update({seat: short}, t=3.8)],
                             ["meld"])

    def test_white_avatar_emote_needs_both_halves_and_dark_outline(self):
        frame = np.full((1080, 1920, 3), (40, 70, 110), dtype=np.uint8)
        frame[352:505, 222:376] = (22, 15, 5)
        frame[362:495, 225:297] = (240, 239, 238)
        self.assertFalse(OpponentCurveReader._emote_over_hand(frame, "left"))
        frame[362:495, 297:362] = (240, 239, 238)
        self.assertTrue(OpponentCurveReader._emote_over_hand(frame, "left"))
        self.assertFalse(OpponentCurveReader._emote_over_hand(frame, "right"))

    def test_orange_tile_backs_in_shadow_are_not_an_emote(self):
        frame = np.full((540, 960, 3), (15, 27, 55), dtype=np.uint8)
        frame[180:245, 130:149] = (211, 139, 55)
        frame[180:245, 149:157] = (220, 220, 220)
        self.assertFalse(OpponentCurveReader._emote_over_hand(frame, "left"))

    def test_purple_emote_requires_border_and_bright_content(self):
        for seat, x, color in (("left", 222, (133, 109, 195)),
                               ("right", 1544, (114, 49, 169))):
            frame = np.full((1080, 1920, 3), (32, 54, 93), dtype=np.uint8)
            frame[352:505, x:x+154] = color
            self.assertFalse(OpponentCurveReader._emote_over_hand(frame, seat))
            frame[366:494, x+22:x+124] = (184, 226, 251)
            self.assertTrue(OpponentCurveReader._emote_over_hand(frame, seat))
            frame[352:360, x:x+154] = (32, 54, 93)
            self.assertFalse(OpponentCurveReader._emote_over_hand(frame, seat))

    def test_call_highlight_connecting_tiles_is_not_riichi(self):
        # 录像 37.3s，可吃的三索发光，与前一张连成 124×83 的亮区。
        canvas = Image.new("RGB", (river_grid.CANON_W, river_grid.CANON_H))
        cx, cy = map(round, river_grid.slot_center("left", 1, 0))
        canvas.paste("white", (cx - 68, cy - 41, cx + 56, cy + 42))
        self.assertIsNone(river_grid.sideways_crop(canvas, "left", 1, 0))

    def test_first_discard_and_late_start_removal(self):
        tr = RiverTracker()
        tr.prime({"left": [], "top": [slot(0, "N")]}, t=0)
        grids = {"left": [slot(0, "F")], "top": []}
        self.assertFalse(tr.update(grids, t=0.6))
        self.assertEqual([e.pai for e in tr.update(grids, t=0.9)], ["F"])
        self.assertEqual(tr.removals, [RiverRemoval("top", 0, "N", 0.6)])

    def test_called_discard_visible_for_two_frames_with_animation(self):
        tr = RiverTracker()
        old = [slot(0, "6s")]
        tr.prime({"self": old}, t=120)
        new = old + [slot(1, "4m")]
        self.assertFalse(tr.update({"self": new + [slot(8, "P")]}, t=123.309))
        events = tr.update({"self": new}, t=123.883)
        self.assertEqual([(e.t, e.pai) for e in events], [(123.309, "4m")])
        for t in (124.266, 124.524):
            self.assertFalse(tr.update({"self": old}, t=t))
        self.assertEqual(tr.removals, [RiverRemoval("self", 1, "4m", 124.266)])

    def test_split_hand_is_not_a_meld(self):
        tr = OpponentStreamTracker(init_frames=3)
        for t in (0, 0.25, 0.5):
            tr.update(curve((48, 674)), t=t)
        hints = []
        for t in (1, 1.25, 1.5, 1.78):
            if t == 1.78:
                tr.schedule_discard("right", 1.5)
            hints.extend(tr.update(curve((24, 336), (346, 674)), t=t))
        hints.extend(tr.update(curve((88, 674)), t=2.1))
        self.assertEqual([h.kind for h in hints], ["draw", "discard"])
        self.assertFalse(tr.state["right"].meld_emitted)
        # 真正的连续收缩仍要报告。
        tr.update(curve((216, 674)), t=3)
        self.assertEqual([h.kind for h in tr.update(curve((216, 674)), t=3.8)],
                         ["meld"])

    def test_incomplete_hand_never_sticks_to_signature(self):
        base = "7m 8m 8m 3p 4p 9p 9p 1s 3s 4s W W W".split()
        after = "7m 8m 8m 3p 4p 5p 9p 9p 3s 4s W W W".split()
        partial = make_observation(after[:7] + after[9:])
        partial.layout_incomplete = True
        fs = FrameStream(classifier=Mock())
        fs.own_tracker.prime(make_observation(base, "5p"), t=471.289)
        img = Image.new("RGB", (192, 108))
        with patch("majsoul_eye.state.frame_stream.own_hand.read_own_hand",
                   side_effect=[partial, make_observation(after)]) as read, \
                patch("majsoul_eye.state.frame_stream.river_grid.read_river_grid",
                      return_value={}):
            events = [e for t in (473.696, 473.976, 474.232)
                      for e in fs.process(img, t=t).own_events]
        self.assertEqual(read.call_count, 2)
        self.assertEqual([(e.kind, e.pai, e.tsumogiri) for e in events],
                         [("dahai", "1s", False)])

    def test_weak_neighbor_cannot_hide_actual_discard(self):
        tr = RiverTracker()
        old = [slot(0, "4s"), slot(1, "1m")]
        tr.prime({"left": old}, t=632)
        events = []
        for i, label in enumerate(("1s", "8s", "8s", "8s")):
            slots = old + [slot(2, "6m"), slot(3, label, 0.24)]
            events.extend(tr.update({"left": slots}, t=633.8 + i * 0.25))
        for t in (635, 635.3):
            events.extend(tr.update({"left": old + [slot(2, "6m")]}, t=t))
        self.assertEqual([e.pai for e in events], ["6m"])
        self.assertEqual(tr.removals, [])

    def test_multi_tile_occlusion_preserves_the_actual_append(self):
        tr = RiverTracker()
        old = [slot(i, label) for i, label in enumerate("9m C 9s F 1p 3m 3m".split())]
        tr.prime({"top": old}, t=120)
        for t in (121.592, 121.848):
            self.assertFalse(tr.update({"top": old[:1]}, t=t))
        clear = old + [slot(7, "7p")]
        clear[-1].sideways = True
        self.assertFalse(tr.update({"top": clear}, t=122.095))
        events = tr.update({"top": clear}, t=122.516)
        self.assertEqual([(e.actor, e.pai, e.t) for e in events], [(2, "7p", 122.095)])
        self.assertEqual([(e.kind, e.actor) for e in expand_riichi_events(events)],
                         [("reach", 2), ("dahai", 2), ("reach_accepted", 2)])
        self.assertFalse(tr.removals)
        self.assertFalse(tr.resyncs)
        for t in (123, 123.25):
            self.assertFalse(tr.update({"top": old}, t=t))
        self.assertEqual(tr.removals, [RiverRemoval("top", 7, "7p", 123)])

    def test_weak_glow_can_blink_then_give_way_to_next_turn(self):
        tr = RiverTracker()
        tr.prime({"left": [], "top": []}, t=0)
        old = [slot(0, "6s")]
        glow = old + [slot(1, "1s", 0.31)]
        out = []
        for t, hand in [(1, glow), (1.3, glow), (2, old), (2.4, glow), (2.8, glow)]:
            out.extend(tr.update({"left": hand}, t=t))
        for t in (7, 7.3):
            out.extend(tr.update({"left": glow, "top": [slot(0, "7p")]}, t=t))
        for t in (8, 8.3):
            out.extend(tr.update({"left": old + [slot(1, "2p", 0.36)]}, t=t))
        self.assertEqual([(e.actor, e.pai) for e in out], [(3, "6s"), (2, "7p"), (3, "2p")])
        self.assertFalse(tr.removals)

    def test_riichi_onset_survives_brief_occlusion_before_next_discard(self):
        tr = RiverTracker()
        tr.prime({"right": [], "top": []}, t=0)
        tile = slot(0, "9m")
        tile.sideways = True
        self.assertFalse(tr.update({"right": [tile]}, t=1))
        self.assertFalse(tr.update({"right": [slot(i, "P") for i in range(6)]}, t=1.25))
        out = []
        for t in (1.96, 2.45):
            out.extend(tr.update({"right": [tile], "top": [slot(0, "W")]}, t=t))
        self.assertEqual([(e.actor, e.pai, e.sideways, e.t) for e in out],
                         [(1, "9m", True, 1), (2, "W", False, 1.96)])

    def test_fast_chi_no_phantom_draw_then_normal_turn(self):
        tr = OpponentStreamTracker(init_frames=3)
        for t in (0, 0.25, 0.5):
            tr.update(curve((88, 674)), t=t)
        stream = Mock()
        stream.own_tracker = SimpleNamespace(meld_candidates=[], call_candidates=[])
        stream.river_tracker.removals = [RiverRemoval("self", 10, "4m", 124.266)]
        stream.river_tracker.suppressed_readds = []
        first = Event("dahai", actor=1, t=125.252, pai="1p")
        stream.process.side_effect = [
            FrameSignals(None, {}, [], [first]), FrameSignals(None, {}, [], [])]
        session = Mock()
        reader = SimpleNamespace(frame_w=8, frame_h=8,
                                 read=lambda im: curve((216, 674)))
        rt = FrameRuntime(session, frame_stream=stream, curve_reader=reader,
                          opp_tracker=tr, meld_snapshot_reader=lambda *a, **kw:
                          MeldSnapshot.from_labels("right", ["3m", "2m", "4m"]))
        img = Image.new("RGB", (8, 8))
        hints = [h for t in (125.647, 126.165)
                 for h in rt.process(img, t=t).opp_hints]
        call, = session.add_direct.call_args.args[0]
        self.assertEqual((call.kind, call.target, call.consumed),
                         ("chi", 0, ("2m", "3m")))
        self.assertEqual([(h.kind, h.tsumogiri) for h in hints], [("discard", False)])
        tr.schedule_discard("right", 128)
        hints = tr.update(curve((216, 674)), t=128.3)
        self.assertEqual([h.kind for h in hints], ["draw", "discard"])

    def test_late_pon_preserves_pending_discard_once(self):
        tr = OpponentStreamTracker(init_frames=3)
        for t in (0, 0.25, 0.5):
            tr.update(curve((88, 674)), t=t)
        tr.schedule_discard("right", 636.923, 2198)
        rt = FrameRuntime(Mock(), frame_stream=Mock(), opp_tracker=tr)
        ev = Event("pon", actor=1, target=3, t=636.128, pai="6m",
                   consumed=("6m", "6m"))
        rt._accept_opponent_call("right", ev, MeldSnapshot.from_labels(
            "right", ["6m"] * 3), 0)
        hints = tr.update(curve((216, 674)), t=638.734)
        self.assertEqual([(h.kind, h.t, h.tsumogiri) for h in hints],
                         [("discard", 636.923, False)])
        tr.schedule_discard("right", 636.923, 2198)
        self.assertFalse(tr.update(curve((216, 674)), t=639))

    def test_pon_before_initial_calibration(self):
        tr = OpponentStreamTracker(init_frames=3)
        tr.on_call_resolved("right", "pon", since_t=462.755)
        tr.schedule_discard("right", 464.728)
        hints = [h for t in (465, 465.3, 465.7, 466)
                 for h in tr.update(curve((216, 674)), t=t)]
        self.assertEqual([h.kind for h in hints], ["discard"])
        self.assertAlmostEqual(tr.state["right"].pitch, 45.8)

    def test_no_extra_low_score_1s_and_later_refill(self):
        tr = RiverTracker()
        base = [slot(i, p) for i, p in enumerate("F P 3s 9s 7s 9p".split())]
        tr.prime({"left": base}, t=877)
        base.append(slot(6, "4p", 0.246))
        events = []
        for t, extra in ((878.363, []), (878.627, []),
                         (878.889, [slot(7, "1s", 0.189)]),
                         (879.146, [slot(7, "1s", 0.189)]),
                         (880, []), (880.25, []),
                         (894.429, [slot(7, "1p", 0.767)]),
                         (894.681, [slot(7, "1p", 0.767)])):
            events.extend(tr.update({"left": base + extra}, t=t))
        self.assertEqual([e.pai for e in events], ["4p", "1p"])
        self.assertFalse(tr.removals)

    def test_glow_stays_filtered_across_score_jitter(self):
        tr = RiverTracker()
        tr.prime({"left": [slot(0, "F")]}, t=36)
        events = []
        for t, score in ((37.302, 0), (37.560, 0.32), (37.817, 0.31),
                         (38.331, 0.34), (38.589, 0.36), (38.846, 0.36),
                         (39.103, 0.36), (41.933, 0), (42.19, 0)):
            tiles = [slot(0, "F"), slot(1, "3s", 0.73)]
            if score:
                tiles.append(slot(2, "1s", score))
            events.extend(tr.update({"left": tiles}, t=t))
        self.assertEqual([e.pai for e in events], ["3s"])
        self.assertFalse(tr.removals)

    def test_merged_actions_precede_earlier_river_observation(self):
        for source, before in (
            ("call_stream", Event("pon", actor=0, t=123.484, pai="4m",
                                  target=2, consumed=("4m", "4m"))),
            ("fast_tsumogiri", Event("tsumo", actor=0, t=123.2275, pai="7p")),
        ):
            own = Event("dahai", actor=0, t=before.t + 0.001, pai="7p",
                        tsumogiri=before.kind == "tsumo", source=source)
            river = Event("dahai", actor=0, t=123.227, pai="7p")
            result = fuse_events([before, own], [river])
            self.assertEqual([e.kind for e in result.events], [before.kind, "dahai"])
            self.assertFalse(result.issues)

    def test_failed_exchange_stops_at_acknowledged_prefix(self):
        proc = Mock()
        proc.read_action.side_effect = [None, None, None,
                                        MortalExited(4, "fifth 1s")]
        hand = tuple("1m 2m 3m 4m 5m 6m 1p 2p 3p 4p 5p 6p 7p".split())
        head = RoundHeader(dora_marker="1s", tehais=(hand,) + (("?",) * 13,) * 3)
        session = LiveSession(head, mortal=proc)
        session.add_direct([Event("tsumo", actor=1, t=1, pai="?"),
                            Event("dahai", actor=1, t=2, pai="1s", tsumogiri=True)])
        result = session.advance(5)
        self.assertTrue(result.blocked)
        self.assertEqual(result.blocking_issues[0].kind, "mortal_error")
        self.assertIn("fifth 1s", result.note)
        self.assertEqual([e.kind for e in result.committed_events], ["tsumo"])
        self.assertEqual(session.committed_events, result.committed_events)
        self.assertEqual([c.args[0]["type"] for c in proc.send.call_args_list],
                         ["start_game", "start_kyoku", "tsumo", "dahai"])
        self.assertTrue(session.advance(6).blocked)
        self.assertEqual(proc.send.call_count, 4)

    def test_failed_host_is_replaced(self):
        old, new = Mock(), Mock()
        old.proc.poll.return_value = new.proc.poll.return_value = None
        with patch("majsoul_eye.mortal.client.MortalProcess", side_effect=[old, new]):
            with MortalHost(["test"], warm_timeout=3) as host:
                self.assertIs(host.acquire(), old)
                host.restart()
                self.assertIs(host.acquire(), new)
            old.close.assert_called_once()
            new.close.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
