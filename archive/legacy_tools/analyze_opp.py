"""tools/analyze_opp.py —— ⚠️ 已过时，用 `opp_motion.py` 代替（保留原因见下）

判据（等这一步验证）
--------------------
别家 13 张牌背长得一模一样，唯一的线索是结构：

    摸切 → 连块一直是 n 张宽，独立位那张直接飞走
    手切 → 连块先变成 n+1 张宽（摸牌并进来），过几帧再回落到 n

⚠️ 2026-12-13：这个思路本身是对的，但**实现方式错了**——
`_levels()` 用 `round(extent / pitch)` 做绝对量化，pitch 只要偏 2%，
13 张就会 round 成 14，整条状态机立刻全错（120 秒只吐出 4 个事件）。
正确做法是"锚定量化 + 并块持续时间判定"，见 `opp_motion.py`
和 `docs/OPP_TSUMOGIRI.md`。本文件只留作对照，别再拿它判事件。

所以本工具的输出就是每个座位「连块张数」的时间序列，以及每次变化的帧号。

做法
----
牌背是橙色，在绿通道里约 130，桌布约 55，阈值一切就开。
然后连通域（复用 detect.label_components，行游程 + 并查集），
按面积/长宽比筛掉 UI 文字和头像，剩下的就是牌块。

用法
----
    python tools/analyze_opp.py --dir probe/opp_xxxxxx
    python tools/analyze_opp.py --dir probe/opp_xxxxxx --seat left --verbose
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import detect  # noqa: E402

#: 各座位连块沿哪个轴排列
AXIS = {"top": 0, "left": 1, "right": 1}


def tile_boxes(zone: np.ndarray, seat: str) -> list[tuple[int, int, int, int]]:
    """一张牌背带 → 牌块列表 (x0,y0,x1,y1)。"""
    thr = 95                       # 牌背 ~130，桌布 ~55，中间偏上
    mask = zone > thr
    out = []
    for x0, y0, x1, y1, area in detect.label_components(mask):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if area < 120 or area > 3000:
            continue
        if not (10 <= w <= 34 and 22 <= h <= 60):     # 半分辨率下的牌背尺寸
            continue
        if not (0.25 <= w / h <= 0.95):
            continue
        out.append((x0, y0, x1, y1))
    return out


def profile_along(mask: np.ndarray):
    """把掩码投影到牌行的主方向上，返回 (排序后的一维坐标, 主轴方向)。

    为什么不用连通域数张数：实测对家那排 13 张牌背，牌缝只有 1px，
    半分辨率下会粘成一条，连通域数出来是 1 块而不是 13 块。
    投影成 1 维之后，牌缝就是一个"低占用"的坑，与副露/UI 无关，稳得多。
    """
    ys, xs = np.nonzero(mask)
    if xs.size < 200:
        return None
    xs = xs.astype(np.float64)
    ys = ys.astype(np.float64)
    cov = np.cov(np.stack([xs, ys]))
    w, v = np.linalg.eigh(cov)
    ax = v[:, int(np.argmax(w))]           # 主方向 = 牌行方向
    s = (xs - xs.mean()) * ax[0] + (ys - ys.mean()) * ax[1]
    return np.sort(s), ax


def describe(mask: np.ndarray, seat: str) -> dict:
    """牌背掩码 → 连块在牌行方向上的长度 / 内部最大缝。

    mask 已经是采集时按颜色算好的 0/255 掩码（副露的米白明牌不在里面），
    所以这里不用再调阈值——阈值挪到采集端是刻意的：判据只有一处。
    """
    got = profile_along(mask > 127)
    if got is None:
        return {"n": 0, "extent": 0.0, "gap": 0.0}
    s, ax = got
    lo, hi = float(s[0]), float(s[-1])
    extent = hi - lo
    # 按 1px 分箱，找内部空档
    if extent < 8:
        return {"n": 0, "extent": extent, "gap": 0, "axis": ax}
    hist, _ = np.histogram(s, bins=int(extent) + 1)
    occ = hist > (s.size / max(1, int(extent)) * 0.25)   # 低于平均占有 25% 就算缝
    runs = []
    cur = None
    for i, o in enumerate(occ):
        if o and cur is None:
            cur = i
        elif not o and cur is not None:
            runs.append((cur, i - 1))
            cur = None
    if cur is not None:
        runs.append((cur, len(occ) - 1))
    gaps = [b[0] - a[1] for a, b in zip(runs, runs[1:])]
    return {"n": len(runs), "extent": extent,
            "gap": max(gaps) if gaps else 0, "axis": ax}


def load_series(files, seat: str) -> tuple[list[float], list[float]]:
    """读完整段：返回 (时间, extent 序列)。"""
    ts, ex = [], []
    for f in files:
        z = np.load(f)
        t = z["t"]
        for i in range(z[seat].shape[0]):
            ts.append(float(t[i]))
            ex.append(describe(z[seat][i], seat)["extent"])
    return ts, ex


def _levels(ex: list[float], pitch: float) -> list[int]:
    """extent → 档位编号。

    实测（无副露时，对家半分辨率）三档：
        298.8 → 13 档（连块 13 张，无摸牌）
        323.2 → 14 档（连块 14 张，摸牌已并进来）
        354.2 → 15 档（13 张 + 独立摸牌，中间还隔着一个缝）
    所以"有没有并块"就是看档位有没有经过 14 这一档。
    """
    # 3 帧中值滤波去掉 ±1px 抖动
    sm = []
    for i in range(len(ex)):
        w = ex[max(0, i - 1): i + 2]
        sm.append(sorted(w)[len(w) // 2])
    return [int(round(v / pitch)) for v in sm]


def _pitch_of(ex: list[float]) -> float:
    """从数据里估牌距：取稳定档位之间相邻差的中位数。

    不写死的原因：三家透视不同（对家 45.8px、上家 34、下家 41，全分辨率），
    而且换桌子/换视角还会变。用数据自己说。
    """
    v = np.array([x for x in ex if x > 20])
    if v.size < 50:
        return 23.0
    hist, edges = np.histogram(v, bins=60)
    peaks = []
    for i in range(1, len(hist) - 1):
        if hist[i] > hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > len(v) * 0.02:
            peaks.append((edges[i] + edges[i + 1]) / 2)
    d = np.diff(sorted(peaks))
    d = d[(d > 8) & (d < 60)]
    return float(np.median(d)) if d.size else 23.0


def run_states(files, seat: str) -> None:
    """状态机：把 extent 档位序列翻译成 摸切 / 手切 / 副露 事件。

    规则（全部来自实测）：
      · 档位从 base 涨到 base+2 → 摸牌出现（独立位）
      · 档位经过 base+1（并块）再回到 base → **手切**
      · 档位从 base+2 直接回到 base，中间没有 base+1 → **摸切**
      · 档位一次掉 ≥2 档（连块缩短）→ **副露**；此后到下次摸牌之前的打牌，
        按 P1 硬先验一律算**手切**（鸣牌后没有摸牌，几何上什么都没变）
    """
    ts, ex = load_series(files, seat)
    pitch = _pitch_of(ex)
    lv = _levels(ex, pitch)
    print(f"===== {seat}  pitch={pitch:.1f}px(半分辨率)  帧数={len(lv)} =====")

    base = None
    merge_seen = False
    above_since = None
    events = []
    for i, k in enumerate(lv):
        if base is None:
            base = k
            continue
        if k >= base + 2:                      # 摸牌出现（独立位）
            if above_since is None:
                above_since = i
        elif k == base + 1:                    # 并块
            merge_seen = True
        elif k <= base - 2:                    # 连块缩短 → 副露
            events.append((ts[i], "副露", f"{base}→{k}"))
            base = k
            merge_seen = False
            above_since = None
        elif k == base and above_since is not None:   # 回到基线 = 打牌完成
            verdict = "手切" if merge_seen else "摸切"
            dur = ts[i] - ts[above_since]
            events.append((ts[i], verdict, f"并块={merge_seen} 持续{dur*1000:.0f}ms"))
            merge_seen = False
            above_since = None

    for t, v, ev in events:
        print(f"  t={t:7.2f}s  {v:4s}  {ev}")
    n_td = sum(1 for e in events if e[1] == "手切")
    n_tg = sum(1 for e in events if e[1] == "摸切")
    n_m = sum(1 for e in events if e[1] == "副露")
    print(f"  合计：手切 {n_td}  摸切 {n_tg}  副露 {n_m}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default=None, choices=["top", "left", "right"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--states", action="store_true", help="跑状态机，输出摸切/手切事件")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.dir) / "zones_*.npz")))
    if not files:
        print("没找到 zones_*.npz")
        return 2
    seats = [args.seat] if args.seat else ["top", "left", "right"]

    if args.states:
        for seat in seats:
            run_states(files, seat)
        return 0

    for seat in seats:
        print(f"===== {seat} =====")
        prev = None
        for fi, f in enumerate(files):
            z = np.load(f)
            t = z["t"]
            zone = z[seat]
            for i in range(len(zone)):
                d = describe(zone[i], seat)
                cur = (d["n"], round(d["extent"]), round(d["gap"]))
                if cur != prev:
                    print(f"  {Path(f).name[-7:-4]} #{i:03d} t={t[i]:6.2f}s  "
                          f"n={d['n']:2d}  extent={d['extent']:5.1f}  最大缝={d['gap']:4.1f}")
                    prev = cur
                elif args.verbose:
                    print(f"     {i:03d} n={d['n']} extent={d['extent']:.1f} gap={d['gap']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
