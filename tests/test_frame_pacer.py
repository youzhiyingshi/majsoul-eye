"""默认采集节奏、手动限速和横牌连通域。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_advisor import FramePacer
from majsoul_eye.vision.river_grid import _components


def test_frame_pacer():
    pacer = FramePacer()
    for _ in range(2):
        assert [pacer.period(.08, True) for _ in range(4)] == [.25, .25, .25, 1 / 6]
        assert pacer.period(.18, True) == .25
    assert [pacer.period(.11, True) for _ in range(4)][-1] == .20
    assert pacer.period(.06, True, motion=True) == .16
    assert pacer.period(.06, True, True, skipped=1) == .25
    assert pacer.period(.06, True, True, queue_sec=.05) == .25
    assert pacer.period(.15, True, True) == .25
    assert pacer.period(.03, False) == .25
    assert pacer.period(.03, True) == .25
    assert FramePacer(8).period(.3, False) == .125
    fixed = FramePacer(4)
    assert all(fixed.period(.03, True) == .25 for _ in range(8))


def test_components():
    mask = np.array([[0, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=bool)
    assert _components(mask) == [(1, 0, 3, 2, 3), (0, 1, 1, 2, 1), (1, 2, 2, 3, 1)]
    assert _components(~np.ones_like(mask)) == []


if __name__ == "__main__":
    test_frame_pacer()
    test_components()
