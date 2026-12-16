"""frame_at.py —— 按时间 t 取出那一帧的画面（核对事件用）。

录制时加了 `--frames 2` 才会存帧；本工具按 `zones_*.npz` 里的时间戳找到
最接近 t 的那一帧，裁出指定座位的手牌区（或整屏），存成 PNG 并打印路径。

用法
----
    python scripts/calibration/frame_at.py --dir probe/opp_1213_193039 --t 20.486
    python scripts/calibration/frame_at.py --dir probe/opp_1213_193039 --t 20.486 --seat left
    python scripts/calibration/frame_at.py --dir probe/opp_1213_193039 --t 20.486 --full
    python scripts/calibration/frame_at.py --dir probe/opp_1213_193039 --csv probe/events/left.csv

最后一种用法会把整张事件表里每个事件对应的小图都出一遍（只出几张的话用 --limit）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision import layout  # noqa: E402
from majsoul_eye.state import opp_motion as OM  # noqa: E402

AREAS = {
    "top": layout.TOP_HAND_AREA,
    "left": layout.LEFT_HAND_AREA,
    "right": layout.RIGHT_HAND_AREA,
    "self": layout.SELF_HAND_AREA,
}


def load_times(d: Path) -> list[float]:
    ts: list[float] = []
    for f in sorted(d.glob("zones_*.npz")):
        z = np.load(f)
        ts.extend(float(x) for x in z["t"])
    return ts


def frames_of(d: Path) -> dict[int, Path]:
    """帧号 → 文件（文件名 f_000123.jpg，帧号就是采集序号）。"""
    out: dict[int, Path] = {}
    fd = d / "frames"
    if not fd.exists():
        return out
    for p in sorted(fd.glob("f_*.jpg")):
        try:
            out[int(p.stem.split("_")[1])] = p
        except (IndexError, ValueError):
            continue
    return out


def pick(times: list[float], frames: dict[int, Path], t: float) -> tuple[int, float]:
    """t → (帧号, 该帧真实时间)。只在**存了帧**的那些序号里找最近的。"""
    cand = [i for i in frames if i < len(times)]
    if not cand:
        return -1, 0.0
    best = min(cand, key=lambda i: abs(times[i] - t))
    return best, times[best]


def crop(frame: Image.Image, seat: str | None, scale: float) -> Image.Image:
    if seat is None:
        return frame
    area = AREAS.get(seat)
    if area is None:
        return frame
    p = area.to_pixels(frame.width, frame.height)
    xs, ys = p[0::2], p[1::2]
    pad = 6
    box = (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
           min(frame.width, int(max(xs)) + pad), min(frame.height, int(max(ys)) + pad))
    im = frame.crop(box)
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    return im


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="按时间 t 取画面")
    ap.add_argument("--dir", required=True, help="录制目录 probe/opp_xxx")
    ap.add_argument("--t", type=float, default=None, help="时间（秒），和 CSV 里的 t 一致")
    ap.add_argument("--csv", default=None, help="把 CSV 里每个事件都出一张小图")
    ap.add_argument("--seat", default="left", choices=list(AREAS), help="裁哪家（默认 left）")
    ap.add_argument("--full", action="store_true", help="不裁，出整屏")
    ap.add_argument("--limit", type=int, default=0, help="--csv 时最多出几张（0=全部）")
    ap.add_argument("--zoom", type=float, default=3.0, help="裁出来的小图放大倍数")
    ap.add_argument("--out", default=None, help="输出目录（默认 <dir>/at）")
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    frames = frames_of(d)
    if not frames:
        print(f"[x] {d} 里没有 frames/ —— 录制时没加 --frames。")
        print(r"    下次这样录：python scripts\probe_opp.py --seconds 150 --delay 20 --frames 2")
        return 2
    times = load_times(d)
    out = Path(args.out) if args.out else (d / "at")
    out.mkdir(parents=True, exist_ok=True)
    seat = None if args.full else args.seat

    jobs: list[tuple[float, str]] = []
    if args.csv:
        with open(args.csv, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                jobs.append((float(row["t"]), f"{row['kind']}"))
        if args.limit > 0:
            jobs = jobs[:args.limit]
    elif args.t is not None:
        jobs = [(args.t, "t")]
    else:
        print("[x] 要么给 --t，要么给 --csv")
        return 2

    made = 0
    for t, tag in jobs:
        idx, real_t = pick(times, frames, t)
        if idx < 0:
            continue
        im = Image.open(frames[idx]).convert("RGB")
        # 存帧是按 --frame-scale 缩过的，坐标要按同比例还原
        scale_back = 1.0 / (frames[idx].stat().st_size and 1.0 or 1.0)
        im = crop(im, seat, args.zoom)
        name = f"t{t:07.3f}_{tag}_{('full' if seat is None else seat)}.png"
        path = out / name
        im.save(path)
        print(f"  t={t:7.3f} → 帧 {idx}（实际 {real_t:7.3f}s，Δ{(real_t - t) * 1000:+.0f}ms）  {path}")
        made += 1
    print(f"[ok] 出了 {made} 张 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
