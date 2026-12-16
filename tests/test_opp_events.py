"""验收脚本 t08 —— 别家打牌候选的误判回归。

    python tests/test_opp_events.py

覆盖：
  1. 上一张打牌残留的非 base-like 手牌，只要和当前候选之间隔着稳定平台，
     就不能把当前纯像素候选放行。
  2. 真正持续到候选前的手牌/鸣牌动作、候选后的手牌空洞、候选前的多牌，
     仍然能通过。
  3. 样例录像 probe/vid_1234b 不再生成 top 6.35 的假摸切，left 6.40 保留。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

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


class FakeModel:
    pitch = 40.0
    region_hi = 600.0

    def __init__(self) -> None:
        self.times = np.arange(0.0, 7.0, 1.0 / 32.0)


def _u(*, hole: float = 0.0, tail: bool = False,
       lo: float = 80.0, hi: float = 600.0) -> dict:
    return {"lo": lo, "hi": hi, "hole": hole, "full": True, "tail": tail,
            "base": 80.0, "span": hi - lo}


def _gate(td: float, weird, *, weird_range: tuple[float, float],
          floor: float | None = None) -> bool:
    from majsoul_eye.state import opp_events as OE

    m = FakeModel()
    real = OE._hand_union

    def fake_union(model, i):
        t = float(model.times[i])
        if weird_range[0] <= t <= weird_range[1]:
            return weird
        return _u()

    OE._hand_union = fake_union
    try:
        return OE._discard_hand_active(m, td, floor=floor)
    finally:
        OE._hand_union = real


def main() -> int:
    print("=" * 72)
    print("t08 · 别家打牌候选误判回归")
    print("=" * 72)

    td = 6.354

    check("上一张牌残留、之后已恢复稳定 → 拒绝",
          lambda: _gate(td, _u(hole=47.0), weird_range=(5.53, 5.58)) is False)
    check("贴着候选持续存在的非 base-like 手牌 → 接受",
          lambda: _gate(td, _u(hole=47.0), weird_range=(6.00, 6.25)) is True)
    check("候选后出现手牌空洞 → 接受",
          lambda: _gate(td, _u(hole=47.0), weird_range=(6.40, 6.45)) is True)
    check("候选前有独立摸牌位 → 接受",
          lambda: _gate(td, _u(tail=True), weird_range=(5.50, 5.60)) is True)
    check("前后都静止 → 拒绝",
          lambda: _gate(td, _u(), weird_range=(0.0, 0.0)) is False)

    d = ROOT / "probe" / "vid_1234b"
    if not list(d.glob("zones_*.npz")):
        print("  SKIP  样例 probe/vid_1234b 不存在")
    else:
        from majsoul_eye.state import opp_events as OE

        events, _diag = OE.run_events(d)
        top_false = [e for e in events
                     if e.seat == "top" and e.kind == "discard"
                     and abs(e.t - 6.354) <= 0.05]
        left_real = [e for e in events
                     if e.seat == "left" and e.kind == "discard"
                     and abs(e.t - 6.40) <= 0.05]
        check("样例中不再出现 top 6.35 假打牌", lambda: not top_false)
        check("样例中保留 left 6.40 真打牌", lambda: len(left_real) == 1)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
