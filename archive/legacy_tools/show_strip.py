"""show_strip.py —— 把录制里存的 2-D 掩码条画出来，看掩码到底把什么当成了手牌。

用法
----
    python tools/show_strip.py --dir probe/opp_xxx --seat right --t 20
    python tools/show_strip.py --dir probe/opp_xxx --seat right --t 0 40 80
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def load_strips(d: Path, seat: str):
    out, ts = [], []
    for f in sorted(d.glob("zones_*.npz")):
        z = np.load(f)
        key = f"mask_{seat}"
        if key not in z:
            return [], []
        out.extend(np.asarray(a) for a in z[key])
        ts.extend(float(x) for x in z["t"])
    return out, ts


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="看 2-D 掩码条")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seat", default="right")
    ap.add_argument("--t", nargs="+", type=float, default=[0.0])
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    strips, ts = load_strips(d, args.seat)
    if not strips:
        print(f"[x] {d} 里没有 mask_{args.seat}（录制时 --mask-strips 0 了？）")
        return 2

    picks = []
    for t in args.t:
        i = int(np.argmin([abs(x - t) for x in ts]))
        picks.append((ts[i], strips[i]))
    w = max(s.shape[1] for _, s in picks)
    h = sum(s.shape[0] for _, s in picks)
    out = Image.new("L", (w, h), 0)
    y = 0
    for t, s in picks:
        im = Image.fromarray((s * 255).astype(np.uint8))
        if args.zoom > 1:
            im = im.resize((im.width * args.zoom, im.height * args.zoom), Image.NEAREST)
        out.paste(im.crop((0, 0, min(im.width, w), im.height)), (0, y))
        y += im.height
    path = Path(args.out) if args.out else (d / f"strip_{args.seat}.png")
    out.save(path)
    for t, s in picks:
        print(f"  t={t:6.2f}  条 {s.shape[1]}x{s.shape[0]}  占用 {int(s.sum())} 像素")
    print(f"[ok] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
