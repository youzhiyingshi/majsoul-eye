"""scripts/self_video_events.py —— 用整屏录像回放自家手牌识别与摸打事件。

主要用于检查动画期间的稳定性：

    python scripts\\self_video_events.py --video data\\videos\\模切手切.mp4
    python scripts\\self_video_events.py --video data\\videos\\xxx.mp4 --stride 2 --json out\\self_events.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.state.own_events import OwnHandTracker  # noqa: E402
from majsoul_eye.vision import classifier, own_hand  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="录像回放：自家手牌 → tsumo/dahai")
    ap.add_argument("--video", required=True)
    ap.add_argument("--stride", type=int, default=2, help="每隔几帧识别一次（默认 2）")
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--stable-sec", type=float, default=0.30)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    src = Path(args.video)
    if not src.is_absolute():
        src = REPO / src
    if not src.exists():
        print(f"找不到录像：{src}", file=sys.stderr)
        return 2

    clf = classifier.load_classifier()
    tracker = OwnHandTracker(min_stable_frames=args.min_frames,
                             min_stable_sec=args.stable_sec)
    meta = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    info = next(meta)
    w, h = info["size"]
    fps = float(info.get("fps") or 30.0)
    print(f"{src.name}  {w}x{h}  fps={fps:.2f}")

    t0 = time.perf_counter()
    events = []
    n_frames = 0
    n_seen = 0
    for idx, raw in enumerate(meta):
        t = idx / fps
        if args.max_seconds and t > args.max_seconds:
            break
        if idx % max(1, args.stride):
            continue
        img = Image.frombytes("RGB", (w, h), raw)
        obs = own_hand.read_own_hand(img, classifier=clf)
        out = tracker.update(obs, t=t, frame=idx)
        for e in out:
            row = {**e.to_dict(),
                   "t": round(e.t, 3), "pai": e.pai,
                   "tsumogiri": e.tsumogiri}
            events.append(row)
            print(f"t={e.t:7.2f}  {e.kind:5s}  {e.pai:3s}  "
                  f"tsumogiri={e.tsumogiri}  conf={e.conf:.2f}")
        n_frames += 1
        n_seen = idx + 1

    print(f"处理 {n_frames} 帧（到第 {n_seen} 帧），用时 {time.perf_counter() - t0:.1f}s")
    print(f"事件 {len(events)} 条；异常 {len(tracker.irregular)} 条；"
          f"副露候选 {len(tracker.meld_candidates)} 条")
    for t, why in tracker.irregular[:10]:
        print(f"  [异常 t={t:.2f}] {why}")
    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = REPO / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "video": str(src),
            "events": events,
            "irregular": tracker.irregular,
            "meld_candidates": tracker.meld_candidates,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
