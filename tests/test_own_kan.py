"""t33 · 自家暗杠/加杠候选检测（事件生成前的安全阻塞）。"""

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
        print(f"  PASS  {label}")


def main() -> int:
    print("=" * 72)
    print("t33 · 自家暗杠/加杠候选")
    print("=" * 72)

    from majsoul_eye.state.own_events import OwnHandTracker
    from majsoul_eye.vision.own_hand import OwnHandObservation, TileObservation

    def tile(label, *, drawn=False):
        return TileObservation(
            label=label, score=0.95, ranked=[(label, 0.95)],
            box=(0, 0, 1, 1), drawn=drawn, back=(label == "?"))

    def obs(concealed, drawn, melds):
        return OwnHandObservation(
            concealed=[tile(x) for x in concealed],
            drawn=tile(drawn, drawn=True) if drawn is not None else None,
            melds=[tile(x) for x in melds])

    def run(prev, cur, **kw):
        tr = OwnHandTracker(min_stable_frames=2, min_stable_sec=0.0, **kw)
        tr.update(prev, t=0.0)
        tr.update(prev, t=0.1)
        tr.update(cur, t=1.0)
        events = tr.update(cur, t=1.1)
        return tr, events

    base = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F"]
    # 暗杠：摸牌回合中副露区多 4 张，2 张可见同牌 + 2 张牌背。
    prev = obs(base, "5m", [])
    cur = obs(base[:9], "6s", ["5m", "5m", "?", "?"])
    tr, ev = run(prev, cur)
    check("暗杠稳定变化产生 ankan + 岭上摸牌",
          lambda: [e.kind for e in ev] == ["ankan", "tsumo"]
          and ev[0].t < ev[1].t and not tr.meld_candidates)
    check("暗杠候选给出牌名与四张组成",
          lambda: len(tr.kan_candidates) == 1
          and tr.kan_candidates[0].kind == "ankan"
          and tr.kan_candidates[0].ok
          and tr.kan_candidates[0].pai == "5m"
          and tr.kan_candidates[0].consumed == ("5m",) * 4)

    # 加杠：摸牌回合中副露区只多 1 张，且之前已有三张同牌名的明牌。
    prev = obs(base, "E", ["E", "E", "E"])
    cur = obs(base[:12], "6s", ["E", "E", "E", "E"])
    tr, ev = run(prev, cur)
    check("加杠候选给出新增牌与已有刻子",
          lambda: [e.kind for e in ev] == ["kakan", "tsumo"]
          and tr.kan_candidates
          and tr.kan_candidates[0].kind == "kakan"
          and tr.kan_candidates[0].ok
          and tr.kan_candidates[0].pai == "E"
          and tr.kan_candidates[0].consumed == ("E", "E", "E"))

    # 牌名不一致时保留候选但不认为可直接生成事件。
    cur = obs(base[:9], "6s", ["5m", "6m", "?", "?"])
    tr, ev = run(prev, cur)
    check("不一致的暗杠牌组标记为无效",
          lambda: ev == [] and tr.kan_candidates
          and not tr.kan_candidates[0].ok)

    # 无前置摸牌位的 4 张新增属于鸣牌路径，不应误判成暗杠。
    prev = obs(base, None, [])
    cur = obs(base[:11], None, ["9s", "9s", "9s", "?"])
    tr, ev = run(prev, cur)
    check("无摸牌位的副露新增不被当作暗杠",
          lambda: ev == [] and tr.kan_candidates == []
          and len(tr.call_candidates) == 1)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
