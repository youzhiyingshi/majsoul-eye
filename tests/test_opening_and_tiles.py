"""零分、延迟局头、低分二四筒和可见牌上限回归。"""
import sys
from pathlib import Path
from threading import Event as Signal
from types import SimpleNamespace as NS
from unittest.mock import Mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.protocol import Event, RoundHeader
from majsoul_eye.state.auto_round import CleanStartDetector
from majsoul_eye.state.live_session import visible_tile_issue
from majsoul_eye.state.own_events import make_observation
from majsoul_eye.state.river_tracker import RiverTracker
from majsoul_eye.vision.field_reader import FieldObservation, FieldReader, _single_zero


def test_zero():
    im = Image.new("RGB", (1920, 1080))
    assert not _single_zero(im, "top")
    pen = ImageDraw.Draw(im)
    gold = (230, 184, 85)
    pen.ellipse((953, 361, 965, 377), outline=gold, width=2)
    assert _single_zero(im, "top")
    pen.ellipse((936, 361, 948, 377), outline=gold, width=2)
    assert not _single_zero(im, "top")
    reader = FieldReader()
    reader._rec_crop = Mock(return_value=("16700", .9))
    for _ in range(2):
        reader._cached_crop(im, (936, 361, 948, 377))
    assert reader._rec_crop.call_count == 1
    im.putpixel((937, 362), gold)
    reader._cached_crop(im, (936, 361, 948, 377))
    assert reader._rec_crop.call_count == 2


def test_opening():
    release = Signal()
    def read(im):
        assert release.wait(2)
        return FieldObservation(bakaze="S", kyoku=2, oya=0, honba=0, kyotaku=0,
                                remaining=69, scores=(31600, 51700, 0, 16700),
                                dora_marker="9s")
    detector = CleanStartDetector(NS(read=read), background=True)
    grids = {k: [] for k in ("left", "right", "top", "self")}
    im = Image.new("RGB", (1, 1))
    own = make_observation("1m 2m 3m 4m 5m 6m 7m 8m 9m 1s 2s 3s 4s".split())
    try:
        assert detector.update(im, own, grids, t=0.) is None
        assert detector.ocr_status["state"] == "pending"
        release.set()
        detector._job.result(timeout=2)
        assert detector.update(im, own, grids, t=.2).header.scores[2] == 0
        detector.reset()
        assert detector.update(im, own, grids, t=1.) is None
        assert detector.update(im, own, dict(grids, left=[NS(occupied=True)]), t=1.2) is None
        assert detector._job is None
    finally:
        release.set()
        detector.close()


def test_weak_tail():
    tr = RiverTracker(fast_draw=True)
    def grid(pai=None, score=0., prev=.94):
        tiles = [("P", .95), ("3p", prev)]
        if pai:
            tiles.append((pai, score))
        return {"left": [NS(occupied=True, order=i, label=p, score=c, sideways=False)
                         for i, (p, c) in enumerate(tiles)]}
    tr.prime(grid(), t=0)
    out = []
    for i, g in enumerate([grid("4p", .32), grid("2p", .283, .254),
                           grid("2p", .283, .254)] + [grid("4p", .306)]*3):
        out += tr.update(g, t=1.+i*.2, frame=i)
        if i < 5:
            assert tr.recheck_slots() == {"left": 2}
            assert tr.eager_limit(1.+i*.2) < 1.
    assert [(e.pai, e.t) for e in out] == [("4p", 1.)]
    assert tr.recheck_slots() == {}


def test_counts():
    h = RoundHeader(tehais=(("5pr",)+("?",)*12,)+(("?",)*13,)*3)
    ev = [Event("dahai", actor=0, pai="5pr"),
          Event("pon", actor=2, target=0, pai="5pr", consumed=("5p","5p")),
          Event("kakan", actor=2, pai="5p", consumed=("5p","5p","5pr"))]
    assert visible_tile_issue(h, ev) is None
    assert visible_tile_issue(h, ev+[Event("tsumo", actor=0, pai="5p")]).kind == "visible_tile_overflow"
    assert visible_tile_issue(h, ev+[Event("dora", dora_marker="5p")])
    assert visible_tile_issue(RoundHeader(), [Event("ankan", actor=1, consumed=("2p",)*4),
                                               Event("dahai", actor=2, pai="2p")])


if __name__ == "__main__":
    test_zero()
    test_opening()
    test_weak_tail()
    test_counts()
