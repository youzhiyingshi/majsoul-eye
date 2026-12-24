"""快路径必须保留牌面边界、颜色判据及自家摸牌的两帧确认。"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.state.own_events import OwnHandTracker, make_observation
from majsoul_eye.vision import detect, extract, river_grid
from majsoul_eye.vision.classifier import load_classifier
from scripts.run_advisor import FramePacer


def test_draw():
    hand = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "F", "F"]
    for fast, score, frame, expect in [(True, .86, 2, True), (True, .96, 2, True), (True, .8, 2, False),
                                        (True, .96, 3, False), (False, .96, 2, False)]:
        tracker = OwnHandTracker(fast_draw=fast)
        tracker.prime(make_observation(hand))
        draw = make_observation(hand, "7p", score=score)
        assert not tracker.update(draw, t=1., frame=1)
        assert tracker.draw_pending == (fast and score >= .85)
        events = tracker.update(draw, t=1.14, frame=frame)
        assert bool(events) == expect
        if not events:
            events = tracker.update(draw, t=1.30, frame=frame+1)
        assert [(e.kind, e.pai, e.t) for e in events] == [("tsumo", "7p", 1.)]
    assert FramePacer().period(.12, True, True) == .14
    assert FramePacer(4).period(.12, True, True) == .25
    assert FramePacer().period(.2, True, True) == .25


def test_masks():
    a = np.random.default_rng(7).integers(0, 256, (100, 300, 3), dtype=np.uint8)
    im = Image.fromarray(a)
    a = a.astype(np.int16)
    r, g, b = a.transpose(2, 0, 1)
    chroma = np.ptp(a, axis=2)
    assert np.array_equal(detect.tile_mask(im),
                          (a.mean(axis=2) > detect.LUM_MIN) & (chroma < detect.CHROMA_MAX))
    assert np.array_equal(river_grid.tile_face_mask(im), (r > 135) & (g > 130)
                          & (b > 120) & (chroma < 70) & (np.abs(r-b) < 55))
    color = (240, 110, 25)
    assert np.array_equal(extract.tileback_mask_color(im, color),
                          np.abs(a-color).max(axis=2) <= 48)
    m = np.array([[1, 0, 0], [0, 1, 1]], dtype=bool)
    assert detect.label_components(m) == [(0, 0, 0, 0, 1), (1, 1, 2, 1, 2)]


def test_batch():
    clf = load_classifier()
    if clf.model is None:
        return
    import torch
    torch.set_num_threads(1)
    images = [Image.open(path).convert("RGB") for path in
              sorted((Path(__file__).resolve().parents[1] / "assets/tiles").glob("*.png"))]
    assert clf.classify_many([]) == []
    for im, ranked in zip(images, clf.classify_many(images), strict=True):
        single = clf(im)
        assert single[0][0] == ranked[0][0]
        assert abs(single[0][1]-ranked[0][1]) < 1e-5


if __name__ == "__main__":
    test_draw()
    test_masks()
    test_batch()
