import sys
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.capture.latest import Desktop, LatestCapture
from majsoul_eye.state.call_stream import CallCandidate, RiverRemoval, resolve_self_call_events
from majsoul_eye.vision.meld_reader import MeldSnapshot


def test_latest():
    stop = Event()
    ids = []
    def grab(box):
        ids.append(get_ident())
        return len(ids), "fake"

    with patch.object(Desktop, "grab", side_effect=grab), patch.object(
            Desktop, "close", side_effect=lambda: ids.append(get_ident())):
        stream = LatestCapture(stop, lambda: SimpleNamespace(bbox=(0, 0, 2, 2)), (2, 2), .01)
        stream.start()
        try:
            with stream.condition:
                assert stream.condition.wait_for(lambda: stream.skipped >= 2, 2)
                packet, skipped = stream.take()
                assert packet[4] == skipped + 1
        finally:
            stop.set()
            stream.pace(.01)
            stream.join(2)
        assert not stream.is_alive() and set(ids) == {stream.ident}


def test_calls():
    call = CallCandidate(1, 1, (), (), ("6p", "7p", "7p"), ("5pr", "6p", "7p"))
    events = resolve_self_call_events(call, [RiverRemoval("left", 7, "5pr", .5)], set())
    assert [(e.kind, e.pai) for e in events] == [("chi", "5pr"), ("dahai", "7p")]
    call = CallCandidate(1, 1, (), (), ("1s", "2s"), ("3s", "1s", "2s"))
    assert resolve_self_call_events(call, [RiverRemoval("left", 7, "3s", 1.67)], set())
    assert not resolve_self_call_events(call, [RiverRemoval("left", 7, "3s", 2.1)], set())
    prev = MeldSnapshot.from_labels("right", ["5sr", "3s", "?"])
    curr = MeldSnapshot.from_labels("right", ["5sr", "3s", "8s", "3m", "2m", "4m"])
    for snap in (prev, curr):
        for i, tile in enumerate(snap.tiles):
            tile.box = (0, 30*i, 50, 30*i+30)
    assert curr.added_since(prev) == ({"3m": 1, "2m": 1, "4m": 1}, 3)


if __name__ == "__main__":
    test_latest()
    test_calls()
