"""t22 · 别家结构流式曲线、摸切分类与副露阻塞。"""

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


def main() -> int:
    print("=" * 72)
    print("t22 · 别家结构流式跟踪")
    print("=" * 72)

    from PIL import Image
    import numpy as np
    from majsoul_eye.state import opp_events as OE
    from majsoul_eye.state.opponent_stream import (
        OPP_SEATS, OpponentCurveReader, OpponentStreamTracker)

    shot = ROOT / "out" / "shot14.png"
    if shot.exists():
        reader = OpponentCurveReader(1920, 1080)
        curves = reader.read(Image.open(shot).convert("RGB"))
        check("整帧可提取三家曲线",
              lambda: set(curves) == set(OPP_SEATS)
              and all(isinstance(v, np.ndarray) and v.size > 0 for v in curves.values()))
        check("曲线是 float32",
              lambda: all(v.dtype == np.float32 for v in curves.values()))
    else:
        print("  SKIP  out/shot14.png 不存在")

    # 合成曲线：打牌后的第一段干净手牌已经足以判定摸切/手切时，不等满
    # after_window 就输出结构事件（实时链路降低鸣牌/摸牌建议延迟）。
    def _curve(start, end, width=300):
        out = [0] * width
        for i in range(max(0, start), min(width, end)):
            out[i] = 60
        return np.array(out, dtype=np.float32)

    tr = OpponentStreamTracker(init_frames=3, after_window=0.9,
                               early_window=0.18, meld_hold_sec=0.65)
    st = tr.state["top"]
    st.ready, st.pitch = True, 10.0
    st.region_hi, st.region_lo = 205.0, 53.0
    st.block_lo, st.block_hi, st.base_width, st.reserve = \
        70.0, 205.0, 135.0, 17.0
    base_curve = _curve(70, 205)
    tr.update({"top": base_curve}, t=0.0, frame=0)
    tr.schedule_discard("top", 1.0, 10)
    early = tr.update({"top": base_curve}, t=1.25, frame=12)
    check("证据充分时在 after_window 之前给出摸切判定",
          lambda: sorted(h.kind for h in early) == ["discard", "draw"]
          and [h.tsumogiri for h in early if h.kind == "discard"] == [True])
    check("提前判定只发出一次", lambda: tr.update(
        {"top": base_curve}, t=1.5, frame=15) == [])

    # 丢弃后的判定窗口全被动画遮住时，不立刻发 tsumogiri=None；等到
    # unknown_deadline 之前出现干净手牌帧再给出正确判定。
    tr_def = OpponentStreamTracker(init_frames=3, after_window=0.9,
                                   early_window=0.18, meld_hold_sec=0.65,
                                   unknown_deadline=1.7)
    st_def = tr_def.state["top"]
    st_def.ready, st_def.pitch = True, 10.0
    st_def.region_hi, st_def.region_lo = 205.0, 53.0
    st_def.block_lo, st_def.block_hi, st_def.base_width, st_def.reserve = \
        70.0, 205.0, 135.0, 17.0
    tr_def.update({"top": base_curve}, t=0.0, frame=0)
    tr_def.schedule_discard("top", 1.0, 10)
    blank = np.zeros_like(base_curve)
    for tt in (1.0, 1.1, 1.3, 1.5, 1.7, 1.9):
        hidden = tr_def.update({"top": blank}, t=tt, frame=int(tt * 10))
    check("判定窗口全遮挡时不提前发摸切未知的阻塞 hint",
          lambda: [h for h in hidden if h.kind == "discard"] == []
          and len(st_def.pending) == 1)
    later = []
    for tt in (2.0, 2.1):
        later.extend(tr_def.update({"top": base_curve}, t=tt,
                                   frame=int(tt * 10)))
    check("遮挡结束后的干净帧仍能补出摸切判定",
          lambda: [h for h in later if h.kind == "discard"]
          and later[[h.kind for h in later].index("discard")].tsumogiri is True)

    probe = ROOT / "probe" / "vid_1234b"
    if not list(probe.glob("zones_*.npz")):
        print("  SKIP  probe/vid_1234b 不存在")
    else:
        refs, _diag = OE.run_events(probe)
        times = OE.load_times(probe)
        curves = {}
        for seat in OPP_SEATS:
            c = None
            if seat in ("left", "right"):
                mc = OE.load_mask_curves(probe, seat)
                if mc is not None:
                    c = mc
            if c is None:
                c = OE.load_curves(probe, seat)
            curves[seat] = c[:len(times)]

        tracker = OpponentStreamTracker(init_frames=6, after_window=0.45,
                                        meld_hold_sec=0.65,
                                        infer_opponent_draws=True)
        ref_disc = sorted((e for e in refs if e.kind == "discard"),
                          key=lambda e: e.t)
        idx_disc = 0
        hints = []
        for i in range(len(times)):
            t = float(times[i])
            while idx_disc < len(ref_disc) and ref_disc[idx_disc].t <= t + 1e-9:
                e = ref_disc[idx_disc]
                tracker.schedule_discard(e.seat, e.t, e.frame)
                idx_disc += 1
            cm = {s: curves[s][i] for s in OPP_SEATS if i < len(curves[s])}
            hints.extend(tracker.update(cm, t=t, frame=i))

        check("三家都完成初始标定",
              lambda: all(tracker.ready(s) for s in OPP_SEATS))
        first_meld = {
            s: min((e.t for e in refs if e.kind == "meld" and e.seat == s),
                   default=1e9)
            for s in OPP_SEATS
        }
        pre = []
        for e in ref_disc:
            if e.t >= first_meld[e.seat]:
                continue
            m = [h for h in hints if h.kind == "discard" and h.seat == e.seat
                 and abs(h.t - e.t) < 1e-3]
            pre.append((e, m[0] if m else None))
        check("副露前 5 次别家打牌全部得到结构判定",
              lambda: len(pre) >= 5 and all(m is not None for _e, m in pre))
        check("副露前摸切/手切标签与现有模型一致",
              lambda: all(m is not None and m.tsumogiri == e.tsumogiri
                          for e, m in pre))
        check("每次结构打牌前都推断了摸牌事件",
              lambda: all(any(h.kind == "draw" and h.seat == e.seat
                              and abs(h.t - (e.t - 0.01)) < 1e-3
                              for h in hints)
                          for e, _m in pre))
        for s in OPP_SEATS:
            ms = [h for h in hints if h.kind == "meld" and h.seat == s]
            check(f"{s} 的首次副露被检测并阻塞",
                  lambda s=s, ms=ms: len(ms) >= 1
                  and abs(ms[0].t - first_meld[s]) <= 1.2)
            chk = [h for h in hints if h.kind == "discard" and h.seat == s]
            check(f"{s} 副露后不再输出不可靠的手切判定",
                  lambda chk=chk, ms=ms: not ms or not chk
                  or max(h.t for h in chk) <= ms[0].t + 1e-6)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
