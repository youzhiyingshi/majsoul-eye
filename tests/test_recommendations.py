"""立直、食替、候选动作与结束判据的实战回归。"""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from majsoul_eye.mortal.recommendations import annotate, rank_actions
from majsoul_eye.protocol import Event, RoundHeader
from majsoul_eye.state.auto_round import AutoRoundRuntime
from majsoul_eye.state.live_session import LiveSession, expand_riichi_events
from majsoul_eye.state.opponent_stream import OpponentStreamTracker
from majsoul_eye.state.river_tracker import RiverTracker
from majsoul_eye.ui.advice import AdvicePresenter, action_headline, ranked_advice
from majsoul_eye.vision.detect import Box
from majsoul_eye.vision.own_hand import _disabled_tile
from majsoul_eye.vision.win_sign import _templates, win_sign


def slot(i, pai, sideways=False, score=0.91):
    return NS(order=i, label=pai, occupied=True, sideways=sideways, score=score)


class TestRecommendations(unittest.TestCase):
    def test_weighted_choices_replace_duplicate_headline_and_history(self):
        action = dict(type="dahai", pai="1m", recommendations=[
            dict(type="dahai", pai="1m", weight=.55),
            dict(type="reach", pai="4p", weight=.30),
            dict(type="dahai", pai="9s", weight=.15)])
        presenter = AdvicePresenter()
        state = presenter.update(NS(active=True, advice=action))
        self.assertEqual(state.choices, (("1. 打 1m", "55.0%"), ("2. 立直打 4p", "30.0%"),
                                         ("3. 打 9s", "15.0%")))
        self.assertEqual(state.headline.count("打 1m"), 1)
        self.assertFalse(state.history or state.detail)
        self.assertFalse(presenter.update(NS(active=False, note="自摸，本局结束")).choices)

    def test_top_three_keep_full_denominator(self):
        meta = dict(mask_bits=0b1111, q_values=[0, 0, 0.3, 0])
        result = rank_actions(meta)
        self.assertEqual([i for i, _ in result], [2, 0, 1])
        self.assertAlmostEqual(result[0][1], math.e / (3 + math.e))
        self.assertEqual(rank_actions(dict(mask_bits=3, q_values=[0])), [])

    def test_reach_tile_and_alternatives(self):
        action = dict(type="reach", meta=dict(mask_bits=(1 << 37) | 3, q_values=[0, 1, 2]))
        peek = Mock(return_value="4p")
        annotate(action, dict(type="tsumo"), None, peek)
        peek.assert_called_once()
        self.assertEqual(action_headline(action), "立直打 4p")
        self.assertIn("立直打 4p", ranked_advice(action)[0])
        self.assertIn("打 2m", ranked_advice(action)[1])

    def test_skip_chi_pon_and_red_five(self):
        action = dict(type="none", meta=dict(
            mask_bits=(1 << 38) | (1 << 41) | (1 << 45), q_values=[0.1, 0, 0.2]))
        annotate(action, dict(type="dahai", pai="4s"),
                 NS(akas_in_hand=[False, False, True]), None)
        self.assertTrue(action["can_call"])
        lines = ranked_advice(action)
        self.assertIn("跳过 4s", lines[0])
        self.assertIn("用 5sr 6s 吃 4s", lines[1])
        self.assertIn("用 4s 4s 碰 4s", lines[2])

    def test_skip_without_weights_uses_legal_calls(self):
        for legal in (False, True):
            action = dict(type="none")
            annotate(action, dict(type="dahai", pai="3p"),
                     NS(last_cans=NS(can_pon=legal)), None)
            self.assertEqual(action_headline(action) == "跳过 3p", legal)
            self.assertEqual(bool(action.get("can_call")), legal)

    def test_skip_only_when_call_available(self):
        proc = Mock()
        proc.read_action.return_value = {"type": "none"}
        hand = tuple("1m 2m 3m 4m 5m 6m 1p 2p 3p 4p 5p 6p 7p".split())
        header = RoundHeader(oya=3, dora_marker="E", tehais=(hand,) + (("?",) * 13,) * 3)
        session = LiveSession(header, mortal=proc, eager=True)
        session.add_direct([Event("tsumo", actor=3, pai="?", t=1)])
        self.assertIsNone(session.advance(1).advice)
        proc.read_action.return_value = dict(type="none", can_call=True, pai="4m")
        session.add_direct([Event("dahai", actor=3, pai="4m", t=2, tsumogiri=True)])
        self.assertEqual(action_headline(session.advance(2).advice), "跳过 4m")

    def test_late_riichi_does_not_erase_pending_discard(self):
        hud = AdvicePresenter()
        hud.update(NS(active=True, advice=dict(type="dahai", pai="C")))
        session = NS(committed_events=[Event("reach_accepted", actor=3)])
        update = NS(active=True, runtime_update=NS(
            session=session, signals=NS(own=NS(drawn=object()))))
        state = hud.update(update)
        self.assertIn("上家立直", state.title)
        self.assertEqual(state.headline, "打 C")
        session.committed_events = [Event("dahai", actor=0, pai="C")]
        self.assertNotEqual(hud.update(update).headline, "打 C")


class TestLiveCases(unittest.TestCase):
    def test_late_chi_cannot_add_a_draw_before_forced_discard(self):
        proc = Mock()
        proc.read_action.return_value = {"type": "none"}
        hand = tuple("1m 2m 3m 4m 5m 6m 1p 2p 3p 4p 5p 6p 7p".split())
        header = RoundHeader(oya=1, dora_marker="E", tehais=(hand,) + (("?",) * 13,) * 3)
        session = LiveSession(header, mortal=proc, eager=True)
        session.add_direct([
            Event("tsumo", actor=1, t=1, pai="?"),
            Event("dahai", actor=1, t=2, pai="6p", tsumogiri=False),
            Event("chi", actor=2, t=3, pai="6p", consumed=("4p", "5p"), target=1),
            Event("tsumo", actor=2, t=4.17, pai="?", source="opp_events"),
            Event("dahai", actor=2, t=4.18, pai="7m", tsumogiri=True),
        ])
        result = session.advance(5)
        self.assertFalse(result.blocked, result.note)
        self.assertEqual([e.kind for e in result.committed_events],
                         ["tsumo", "dahai", "chi", "dahai"])
        self.assertFalse(result.committed_events[-1].tsumogiri)

    def test_late_call_rebases_instead_of_consuming_next_turn(self):
        tracker = OpponentStreamTracker()
        state = tracker.state["top"]
        state.ready = True
        state.last_discard_t = 696.36
        tracker.on_call_resolved("top", "chi", since_t=695.175)
        self.assertFalse(state.awaiting_post_call)
        self.assertTrue(state.rebase_waiting)
        tracker.on_call_resolved("top", "chi", since_t=720.63)
        self.assertTrue(state.awaiting_post_call)

    def test_replaced_declaration_and_open_hand_cannot_reach(self):
        tile = Event("dahai", actor=1, pai="1m", sideways=True)
        past = expand_riichi_events([Event("dahai", actor=1, pai="2p", sideways=True)])
        past.append(Event("pon", actor=3, pai="2p"))
        for history in (past, [Event("chi", actor=1)]):
            events = expand_riichi_events([tile], history)
            self.assertEqual([e.kind for e in events], ["dahai"])
            self.assertFalse(events[0].sideways)
        self.assertEqual(len(expand_riichi_events([tile], [Event("ankan", actor=1)])), 3)
        out = expand_riichi_events([Event("chi", actor=1), tile])
        self.assertEqual([e.kind for e in out], ["chi", "dahai"])

    def test_flash_weak_upright_eight_dots(self):
        tr = RiverTracker()
        tr.prime({"right": []}, t=0)
        rows = [slot(0, "8p", True), slot(0, "8p", False, 0.31), slot(0, "8p", True)]
        results = [tr.update({"right": [row]}, t=1 + j * 0.3) for j, row in enumerate(rows)]
        self.assertEqual([len(row) for row in results], [0, 0, 1])
        self.assertEqual((results[2][0].t, results[2][0].sideways), (1, True))

    def test_cover_with_three_spurious_tiles_keeps_riichi_time(self):
        tr = RiverTracker()
        base = [slot(0, "E")]
        tr.prime({"left": base}, t=0)
        row = base + [slot(1, "4s", True)]
        tr.update({"left": row}, t=1)
        tr.update({"left": [slot(i, "1p") for i in range(4)]}, t=1.435)
        events = tr.update({"left": row + [slot(2, "1p", False, 0.126)]}, t=1.897)
        self.assertEqual([(e.t, e.sideways) for e in events], [(1, True)])

    def test_dimmed_kuikae_tile_requires_gray_face(self):
        image = Image.new("RGB", (1920, 1080), "#304060")
        boxes = [Box(x, 917, x + 90, 1058) for x in range(335, 900, 92)]
        melds = [Box(1450, 950, 1525, 1030)] * 6
        classifier = Mock(return_value=[("4m", 0.95)])
        self.assertIsNone(_disabled_tile(image, boxes, melds, classifier))
        image.paste((134, 134, 132), (243, 917, 333, 1058))
        recovered = _disabled_tile(image, boxes, melds, classifier)
        self.assertEqual((recovered.label, recovered.box[0]), ("4m", 243))

    def test_win_announcement_preempts_frame_processing(self):
        for name, feature in _templates():
            a = np.full((216, 384, 3), (174, 36, 76), dtype=np.uint8)
            h, w = feature.shape
            a[60:60+h, 150:150+w, 0] = 190
            a[60:60+h, 150:150+w, 1] = np.clip(feature.astype(int) + 40, 0, 255)
            image = Image.fromarray(a)
            self.assertEqual(win_sign(image), name)
            runtime = Mock()
            manager = AutoRoundRuntime(runtime_factory=Mock(), watch_stream_factory=Mock())
            manager._runtime = runtime
            result = manager.process(image, t=1)
            runtime.process.assert_not_called()
            self.assertFalse(result.active)
            self.assertIn(name, result.note)
            button = Image.new("RGB", (384, 216), (174, 36, 76))
            button.paste(image.crop((150, 60, 150 + w, 60 + h)).resize((26, 14)),
                         (180, 168))
            self.assertIsNone(win_sign(button))


if __name__ == "__main__":
    unittest.main(verbosity=2)
