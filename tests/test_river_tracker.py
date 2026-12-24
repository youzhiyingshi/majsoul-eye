"""t14 · 牌河增量弃牌事件回归。"""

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


class Slot:
    def __init__(self, order: int, label: str, score: float = 0.95):
        self.order = order
        self.occupied = True
        self.label = label
        self.score = score
        self.sideways = False


def grid(labels: list[str]) -> list[Slot]:
    return [Slot(i, lab) for i, lab in enumerate(labels) if lab is not None]


def main() -> int:
    print("=" * 72)
    print("t14 · 牌河增量事件")
    print("=" * 72)

    from majsoul_eye.state.river_tracker import RiverTracker

    tr = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)

    def feed(labels: list[str], t: float = 0.0, frame: int = 0):
        return tr.update({"self": grid(labels)}, t=t, frame=frame)

    check("首次状态只建立基线", lambda: feed(["1m", "2m"]) == [])
    check("基线稳定帧不重复出事件", lambda: feed(["1m", "2m"]) == [])
    check("新槽位第一帧不急着确认",
          lambda: feed(["1m", "2m", "3m"], 1.0, 1) == [])
    evs = feed(["1m", "2m", "3m"], 2.0, 2)
    check("稳定后输出一条自家打牌事件",
          lambda: len(evs) == 1 and evs[0].pai == "3m"
          and evs[0].actor == 0 and evs[0].kind == "dahai")
    check("事件带槽位来源", lambda: "槽位 2" in evs[0].evidence)

    check("牌被鸣走：第一帧不提交",
          lambda: feed(["1m", None, "3m"], 3.0, 3) == [])
    check("牌被鸣走：稳定后不产生新打牌",
          lambda: feed(["1m", None, "3m"], 4.0, 4) == [])

    check("鸣牌后的新弃牌落在空位",
          lambda: feed(["1m", None, "3m", "7s"], 5.0, 5) == [])
    evs2 = feed(["1m", None, "3m", "7s"], 6.0, 6)
    check("跨越被鸣空位仍能输出新事件",
          lambda: len(evs2) == 1 and evs2[0].pai == "7s"
          and "槽位 3" in evs2[0].evidence)

    # 同一槽位短暂被遮挡成空，再恢复同一张牌：不能重复发弃牌事件。
    trb = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for t in (0.0, 0.1):
        trb.update({"left": grid(["1m", "2m", "S"])}, t=t)
    for t in (1.0, 1.1):
        trb.update({"left": grid(["1m", "2m"])}, t=t)
    trb.update({"left": grid(["1m", "2m", "S"])}, t=1.4)
    evs_b = trb.update({"left": grid(["1m", "2m", "S"])}, t=1.5)
    check("牌河槽位短暂清空后同牌恢复不重复出弃牌",
          lambda: evs_b == []
          and any(s[0] == "left" and s[3] == "S"
                  for s in trb.suppressed_readds))

    # 真正被鸣走的槽位随后回填不同牌，仍应输出新弃牌。
    trc = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for t in (0.0, 0.1):
        trc.update({"left": grid(["1m", "2m", "S"])}, t=t)
    for t in (1.0, 1.1):
        trc.update({"left": grid(["1m", "2m"])}, t=t)
    trc.update({"left": grid(["1m", "2m", "7p"])}, t=1.4)
    evs_c = trc.update({"left": grid(["1m", "2m", "7p"])}, t=1.5)
    check("真正被鸣走后的槽位回填新牌仍出事件",
          lambda: len(evs_c) == 1 and evs_c[0].pai == "7p")

    # 单帧遮挡/识别抖动不应制造新事件
    tr2 = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    tr2.update({"top": grid(["A", "B"])})
    tr2.update({"top": grid(["A", "B"])})
    tr2.update({"top": grid(["A"])})
    check("单帧掉牌后恢复，不产生事件",
          lambda: tr2.update({"top": grid(["A", "B"])}) == [])

    # 一次多出两张，属于重排/异常，只更新基线
    tr3 = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr3.update({"left": grid(["1p"])})
    tr3.update({"left": grid(["1p", "2p", "3p"])})
    evs3 = tr3.update({"left": grid(["1p", "2p", "3p"])})
    check("一次多出两槽位时不拆成两条事件",
          lambda: evs3 == [] and len(tr3.resyncs) == 1)
    tr3.update({"left": grid(["1p", "2p", "3p", "4p"])}, t=9, frame=9)
    evs4 = tr3.update({"left": grid(["1p", "2p", "3p", "4p"])}, t=9, frame=9)
    check("resync 后下一张正常事件继续工作",
          lambda: len(evs4) == 1 and evs4[0].actor == 3 and evs4[0].pai == "4p")

    # 流局揭示/结算动画：一次删掉多个旧槽位，同时只新增一个槽位。
    # 这个新增不能当成新弃牌，否则会造出一条没有手牌事件对应的自家弃牌。
    tr3b = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr3b.update({"self": grid(["1m", "2m", "3m", "4m"])})
    tr3b.update({"self": grid(["1m", "2m", None, None, "5m"])}, t=1.0, frame=1)
    evs3b = tr3b.update({"self": grid(["1m", "2m", None, None, "5m"])},
                        t=1.1, frame=2)
    check("多槽位重排时唯一新增不当作新弃牌",
          lambda: evs3b == [] and len(tr3b.resyncs) == 1)

    # 同一个槽位牌名更正，不产生新弃牌
    tr4 = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr4.update({"right": grid(["9s"])})
    tr4.update({"right": grid(["8s"])})
    check("槽位牌名更正不产生事件",
          lambda: tr4.update({"right": grid(["8s"])}) == []
          and tr4.corrections[0][3:] == ("9s", "8s"))

    # 多座位同帧各新增一张
    tr5 = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
    for _ in range(2):
        tr5.update({"self": grid(["1m"]), "right": grid(["2p"]),
                    "top": grid(["3s"]), "left": grid(["4m"])})
    tr5.update({"self": grid(["1m", "5m"]), "right": grid(["2p", "6p"]),
                "top": grid(["3s"]), "left": grid(["4m"])})
    evs5 = tr5.update({"self": grid(["1m", "5m"]), "right": grid(["2p", "6p"]),
                       "top": grid(["3s"]), "left": grid(["4m"])})
    check("四家各自稳定新增时都出事件",
          lambda: sorted((e.actor, e.pai) for e in evs5) == [(0, "5m"), (1, "6p")])

    # 真实截图：初始牌河只建立基线，不误报
    shot = ROOT / "out" / "shot14.png"
    if shot.exists():
        from PIL import Image
        from majsoul_eye.vision import river_grid, tile_cls

        model, labels, _ = tile_cls.load_model(ROOT / "models" / "tile_cls.pt")
        clf = lambda im: tile_cls.predict(im, model, labels, topk=3)
        img = Image.open(shot).convert("RGB")
        grids = river_grid.read_river_grid(img, classifier=clf)
        tr6 = RiverTracker(min_stable_frames=2, min_stable_sec=0.0)
        check("真实截图首帧只建立基线",
              lambda: tr6.update(grids, t=0, frame=0) == [])
        check("真实截图第二帧不出事件",
              lambda: tr6.update(grids, t=1, frame=1) == [])
        check("真实截图未误报 resync", lambda: tr6.resyncs == [])
    else:
        print("  SKIP  out/shot14.png 不存在")

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
