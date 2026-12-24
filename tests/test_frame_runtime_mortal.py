"""t37 · FrameRuntime → LiveSession → 真实本地 Mortal 的最小链路。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_failures: list[str] = []


def check(label: str, fn) -> None:
    try:
        ok = fn()
    except Exception:
        print(f"  FAIL  {label}")
        for line in traceback.format_exc().strip().splitlines()[-3:]:
            print(f"        {line}")
        _failures.append(label)
        return
    if ok is False:
        print(f"  FAIL  {label}")
        _failures.append(label)
    else:
        print(f"  PASS  {label}")


def main() -> int:
    print("=" * 72)
    print("t37 · FrameRuntime + 真实 Mortal")
    print("=" * 72)
    from majsoul_eye.protocol import Event, RoundHeader
    from majsoul_eye.state.frame_runtime import FrameRuntime
    from majsoul_eye.state.frame_stream import FrameSignals
    from majsoul_eye.state.live_session import LiveSession

    base = ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F")
    header = RoundHeader(dora_marker="1s", oya=0,
                         tehais=(base,) + (("?",) * 13,) * 3)
    sigs = [
        FrameSignals(own=None, grids={}, river_events=[], own_events=[
            Event("tsumo", actor=0, t=1.0, pai="6s")]),
        FrameSignals(own=None, grids={}, river_events=[], own_events=[
            Event("dahai", actor=0, t=1.2, pai="6s", tsumogiri=True)]),
        FrameSignals(own=None, grids={}, river_events=[], own_events=[]),
    ]

    class Own:
        call_candidates = []
        meld_candidates = []

    class River:
        removals = []

    class ScriptFS:
        clf = None
        own_tracker = Own()
        river_tracker = River()

        def __init__(self):
            self.i = 0

        def process(self, im, *, t, frame=-1, read_field=False):
            s = sigs[min(self.i, len(sigs) - 1)]
            self.i += 1
            return s

    class Curve:
        frame_w, frame_h = 1920, 1080

        def read(self, im):
            return {}

    class Opp:
        def schedule_discard(self, *a, **k):
            pass

        def update(self, curves, *, t, frame=-1):
            return []

    session = LiveSession.start_local(header, timeout=120)
    try:
        rt = FrameRuntime(session, frame_stream=ScriptFS(),
                          curve_reader=Curve(), opp_tracker=Opp())
        updates = [
            rt.process(Image.new("RGB", (1920, 1080)), t=tt, frame=int(tt * 10))
            for tt in (1.0, 1.1, 4.0)
        ]
        last = updates[-1].session
        check("稳定事件提交后 Mortal 返回非空建议",
              lambda: bool(last.actions))
        check("整条链路没有阻塞",
              lambda: not any(u.session.blocked for u in updates))
    finally:
        session.close()

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
