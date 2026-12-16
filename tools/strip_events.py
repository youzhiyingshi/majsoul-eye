"""从存的 2-D 掩码条直接判摸切/手切（排查用）。

用户给的判据（最本质的版本）：
    · 有一张**分离的摸牌**时，看打出去的是"那张分离的"还是"连续块里的"：
        - 分离的摸牌消失、连续块长度不变 → 摸切
        · 分离的摸牌消失、连续块缩短 ≈1 张 → 手切
    · 牌与牌之间有没有缝**不重要** —— 只需要连续块和分离块的边界。

用法：
    python tools/strip_events.py --dir probe/opp_xxx --seat right
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def groups_along(cols: np.ndarray, seam: int = 3) -> list[tuple[int, int]]:
    """连续非空列 → 段列表（沿 u 轴）。"""
    on = cols > 0
    out: list[tuple[int, int]] = []
    i = 0
    while i < on.size:
        if on[i]:
            j = i
            while j + 1 < on.size and (on[j + 1] or (j + 2 < on.size and on[j + 2])):
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def analyze(strips, ts, pitch_strip: float, min_dur: float = 0.25) -> list[dict]:
    """每一帧 → (连续块跨度, 有没有分离摸牌)；再把稳定段连成时间线。"""
    frames = []
    for s in strips:
        cols = s.sum(axis=0)
        gs = groups_along(cols)
        if not gs:
            frames.append(None)
            continue
        block = max(gs, key=lambda g: g[1] - g[0])
        others = [g for g in gs if g is not block]
        tail = None
        for g in others:
            w = g[1] - g[0]
            if 0.4 * pitch_strip <= w <= 1.8 * pitch_strip:      # 一张牌的宽度
                tail = g
        frames.append({"block": block, "tail": tail,
                       "span": block[1] - block[0]})
    runs: list[dict] = []
    for f, t in zip(frames, ts):
        if f is None:
            continue
        key = (int(f["span"] // max(2.0, 0.25 * pitch_strip)),
               f["tail"] is not None,
               None if f["tail"] is None else int(f["tail"][0] // pitch_strip))
        if runs and runs[-1]["key"] == key:
            runs[-1]["t1"] = t
        else:
            runs.append({"key": key, "t0": t, "t1": t, "span": f["span"]})
    return [r for r in runs if r["t1"] - r["t0"] >= min_dur]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="从 2-D 掩码条判摸切/手切")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="right")
    ap.add_argument("--pitch", type=float, default=None,
                    help="牌距（条上的像素，0.5 倍）。不给就按块跨度/张数估")
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    strips, ts = [], []
    for f in sorted(d.glob("zones_*.npz")):
        z = np.load(f)
        key = f"mask_{args.seat}"
        if key not in z:
            print(f"[x] 没有 {key}")
            return 2
        strips.extend(np.asarray(a) for a in z[key])
        ts.extend(float(x) for x in z["t"])

    pitch = args.pitch
    if pitch is None:
        cols = strips[len(strips) // 2].sum(axis=0)
        nz = np.nonzero(cols)[0]
        pitch = float(nz.max() - nz.min()) / 13.0 if nz.size else 22.0
    runs = analyze(strips, ts, pitch)
    print(f"{args.seat}: {len(strips)} 帧，{len(runs)} 个稳定段，牌距 {pitch:.1f}（条上像素）")
    n_draw = n_disc = 0
    for a, b in zip(runs, runs[1:]):
        d_span = b["span"] - a["span"]
        head = (f"  t={b['t0']:7.2f}  块 {a['span']:3d}→{b['span']:3d} "
                f"(Δ{d_span:+4d})  摸牌 {int(a['key'][1])}→{int(b['key'][1])}")
        if not a["key"][1] and b["key"][1]:
            n_draw += 1
            print(head + "  → 摸牌")
        elif a["key"][1] and not b["key"][1]:
            n_disc += 1
            if abs(d_span) <= 0.5 * pitch:
                print(head + "  → 摸切（连续块没变）")
            elif 0.5 * pitch < d_span <= 2.2 * pitch:
                print(head + f"  → 手切（连续块缩了 {d_span / pitch:.2f} 张）")
            else:
                print(head + f"  → 看不懂（缩了 {d_span / pitch:.2f} 张）")
    print(f"小结：摸牌 {n_draw}  打牌 {n_disc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
