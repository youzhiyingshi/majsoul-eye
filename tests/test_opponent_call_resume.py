"""t30 · 对家吃/碰后的强制弃牌与手牌区重设。"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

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
        detail = f"  ({ok})" if isinstance(ok, str) else ""
        print(f"  PASS  {label}{detail}")


def curve(start: int, end: int, width: int = 300) -> list[int]:
    out = [0] * width
    for i in range(max(0, start), min(width, end)):
        out[i] = 60
    return out


def main() -> int:
    print("=" * 72)
    print("t30 · 对家吃碰后的跟踪恢复")
    print("=" * 72)

    import numpy as np
    from majsoul_eye.state.opponent_stream import OpponentStreamTracker

    tr = OpponentStreamTracker(init_frames=3, after_window=0.45,
                               meld_hold_sec=0.65)
    st = tr.state["top"]
    st.ready = True
    st.pitch = 10.0
    st.region_hi = 205.0
    st.region_lo = 53.0
    st.block_lo, st.block_hi = 70.0, 200.0
    st.base_width = 130.0
    st.reserve = 17.0
    st.from_mask = False

    base_curve = np.array(curve(70, 200), dtype=np.float32)
    short_11 = np.array(curve(90, 200), dtype=np.float32)
    short_10 = np.array(curve(100, 200), dtype=np.float32)

    tr.update({"top": base_curve}, t=0.0, frame=0)
    st.meld_emitted = True           # 模拟已经发出 meld、但副露牌还没读全
    tr.schedule_discard("top", 1.0, 10)
    early = []
    for tt, c in ((0.2, base_curve), (0.7, short_11), (1.0, short_11),
                  (1.2, short_11), (1.4, short_10)):
        early.extend(tr.update({"top": c}, t=tt, frame=int(tt * 10)))
    check("解析完成前已出现的副露后弃牌被保留",
          lambda: not early and len(tr.state["top"].pending) == 1)
    tr.on_call_resolved("top", "pon", since_t=0.7)
    check("等待副露后弃牌时不提前发摸牌",
          lambda: tr.state["top"].awaiting_post_call)
    hints = tr.update({"top": short_10}, t=1.5, frame=15)
    check("副露后第一打只出强制手切，不补推断摸牌",
          lambda: [h.kind for h in hints] == ["discard"]
          and hints[0].tsumogiri is False and abs(hints[0].t - 1.0) < 1e-9)
    check("弃牌后用更短的稳定手牌块重设基准",
          lambda: not tr.state["top"].awaiting_post_call
          and not tr.state["top"].rebase_waiting
          and abs(tr.state["top"].base_width - 100.0) < 1e-6
          and abs(tr.state["top"].region_lo - 83.0) < 1e-6)

    # 重设后，正常弃牌重新允许推断摸牌（证据足够时可在 after_window 之前给出）。
    tr.schedule_discard("top", 2.0, 20)
    normal = []
    for tt, fr in ((2.0, 20), (2.2, 22), (2.5, 25)):
        normal.extend(tr.update({"top": short_10}, t=tt, frame=fr))
    check("重设后下一次正常打牌重新推断摸牌",
          lambda: sorted(h.kind for h in normal) == ["discard", "draw"])

    # 明杠：等待手牌缩到约 3 格，随后按正常“摸牌 + 打牌”处理岭上牌。
    tr2 = OpponentStreamTracker(init_frames=3, after_window=0.45,
                                meld_hold_sec=0.65)
    st2 = tr2.state["top"]
    st2.ready, st2.pitch = True, 10.0
    st2.region_hi, st2.region_lo = 205.0, 53.0
    st2.block_lo, st2.block_hi, st2.base_width, st2.reserve = \
        70.0, 200.0, 130.0, 17.0
    tr2.update({"top": base_curve}, t=0.0, frame=0)
    st2.meld_emitted = True
    tr2.schedule_discard("top", 1.0, 10)
    for tt, c in ((0.7, short_10), (1.0, short_10),
                  (1.2, short_10), (1.4, short_10)):
        tr2.update({"top": c}, t=tt, frame=int(tt * 10))
    check("明杠等待期间保留岭上弃牌",
          lambda: len(st2.pending) == 1)
    tr2.on_call_resolved("top", "daiminkan", since_t=0.7)
    hints2 = tr2.update({"top": short_10}, t=1.5, frame=15)
    kinds2 = sorted(h.kind for h in hints2)
    check("明杠后先重设基准，再推断摸牌",
          lambda: kinds2 == ["discard", "draw"]
          and not st2.awaiting_daiminkan
          and not st2.meld_emitted
          and not any("强制手切" in h.evidence for h in hints2))

    # 暗杠：手牌基准少约 4 张，重设后也按“摸牌 + 打牌”处理。
    tr3 = OpponentStreamTracker(init_frames=3, after_window=0.45,
                                meld_hold_sec=0.65)
    st3 = tr3.state["top"]
    st3.ready, st3.pitch = True, 10.0
    st3.region_hi, st3.region_lo = 205.0, 53.0
    st3.block_lo, st3.block_hi, st3.base_width, st3.reserve = \
        70.0, 200.0, 130.0, 17.0
    tr3.update({"top": base_curve}, t=0.0, frame=0)
    st3.meld_emitted = True
    tr3.schedule_discard("top", 1.0, 10)
    for tt in (0.7, 1.0, 1.2, 1.4):
        tr3.update({"top": np.array(curve(110, 200), dtype=np.float32)},
                   t=tt, frame=int(tt * 10))
    tr3.on_call_resolved("top", "ankan", since_t=0.7)
    hints3 = tr3.update({"top": np.array(curve(110, 200), dtype=np.float32)},
                        t=1.5, frame=15)
    check("暗杠后重设到更短的基准并推断摸牌",
          lambda: sorted(h.kind for h in hints3) == ["discard", "draw"]
          and not st3.awaiting_daiminkan
          and abs(st3.base_width - 90.0) < 1e-6)

    # 加杠：手牌基准少约 1 张；摸牌由 FrameRuntime 补发，这里抑制重复推断。
    tr4 = OpponentStreamTracker(init_frames=3, after_window=0.45,
                                meld_hold_sec=0.65)
    st4 = tr4.state["top"]
    st4.ready, st4.pitch = True, 10.0
    st4.region_hi, st4.region_lo = 205.0, 53.0
    st4.block_lo, st4.block_hi, st4.base_width, st4.reserve = \
        70.0, 200.0, 130.0, 17.0
    tr4.update({"top": base_curve}, t=0.0, frame=0)
    st4.meld_emitted = True
    tr4.schedule_discard("top", 1.0, 10)
    short_12 = np.array(curve(80, 200), dtype=np.float32)
    for tt in (0.7, 1.0, 1.2, 1.4):
        tr4.update({"top": short_12}, t=tt, frame=int(tt * 10))
    tr4.on_call_resolved("top", "kakan", since_t=0.7)
    hints4 = tr4.update({"top": short_12}, t=1.5, frame=15)
    check("加杠后不重复推断摸牌，并重设到少一张的基准",
          lambda: [h.kind for h in hints4] == ["discard"]
          and not st4.awaiting_daiminkan
          and abs(st4.base_width - 120.0) < 1e-6)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
