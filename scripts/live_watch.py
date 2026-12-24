r"""scripts/live_watch.py —— 实时/录像视觉事件监视器。

输出自家摸打事件与四家新增弃牌牌名；可选读取场况。它还没有别家结构跟踪，
所以不直接给 Mortal 建议。

    python scripts\live_watch.py --video data\videos\模切手切.mp4 --seconds 9 --fps 4
    python scripts\live_watch.py --seconds 60 --fps 4 --read-field
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageGrab

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.capture import winfind  # noqa: E402
from majsoul_eye.state.frame_stream import FrameStream  # noqa: E402


def _print_events(sig) -> None:
    for e in sorted(sig.own_events + sig.river_events, key=lambda x: x.t):
        ts = "" if e.tsumogiri is None else (
            " 摸切" if e.tsumogiri else " 手切")
        print(f"t={e.t:7.2f}  {e.source:10s}  actor={e.actor}  "
              f"{e.kind:5s} {e.pai or '?'}{ts}  {e.evidence}")


def _print_field(field) -> None:
    print(f"[场况] {field.bakaze}{field.kyoku}局 本场{field.honba} "
          f"供托{field.kyotaku} 亲家={field.oya} 分数={field.scores} "
          f"宝牌指示={field.dora_marker} issues={field.issues}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="整帧视觉事件监视器")
    ap.add_argument("--video", default=None, help="回放录像而不是实时窗口")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="运行秒数；0 表示一直运行到录像结束")
    ap.add_argument("--fps", type=float, default=4.0, help="目标处理帧率")
    ap.add_argument("--read-field", action="store_true", help="首帧读取场况")
    args = ap.parse_args()

    stream = FrameStream()
    field_done = False
    processed = 0
    t_wall0 = time.perf_counter()

    if args.video:
        src = Path(args.video)
        if not src.is_absolute():
            src = REPO / src
        gen = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
        info = next(gen)
        w, h = info["size"]
        vfps = float(info.get("fps") or 30.0)
        stride = max(1, int(round(vfps / max(0.2, args.fps))))
        print(f"录像 {src.name}  {w}x{h}  {vfps:.2f}fps  采样步长={stride}")
        try:
            for idx, raw in enumerate(gen):
                t = idx / vfps
                if args.seconds and t > args.seconds:
                    break
                if idx % stride:
                    continue
                img = Image.frombytes("RGB", (w, h), raw)
                sig = stream.process(img, t=t, frame=idx)
                processed += 1
                if args.read_field and not field_done:
                    try:
                        _print_field(stream.field_reader.read(img))
                    except Exception as exc:
                        print(f"[场况] 读取失败：{exc}")
                    field_done = True
                _print_events(sig)
        finally:
            try:
                gen.close()
            except Exception:
                pass
    else:
        winfind.enable_dpi_awareness()
        win = winfind.find_majsoul()
        if win is None:
            print("没有找到雀魂窗口", file=sys.stderr)
            return 2
        print(f"窗口 {win.title}  {win.width}x{win.height}  目标 {args.fps:.1f}fps")
        period = 1.0 / max(0.2, args.fps)
        try:
            while True:
                t = time.perf_counter() - t_wall0
                if args.seconds and t > args.seconds:
                    break
                img = ImageGrab.grab(bbox=win.bbox, all_screens=False).convert("RGB")
                sig = stream.process(img, t=t, frame=processed)
                processed += 1
                if args.read_field and not field_done:
                    try:
                        _print_field(stream.field_reader.read(img))
                    except Exception as exc:
                        print(f"[场况] 读取失败：{exc}")
                    field_done = True
                _print_events(sig)
                spent = (time.perf_counter() - t_wall0) - t
                if spent < period:
                    time.sleep(period - spent)
        except KeyboardInterrupt:
            pass

    elapsed = time.perf_counter() - t_wall0
    print(f"处理 {processed} 帧，用时 {elapsed:.1f}s，"
          f"{processed / max(elapsed, 1e-6):.2f} 帧/秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
