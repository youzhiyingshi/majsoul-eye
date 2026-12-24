r"""scripts/validate_round.py —— 用完整录像验证整帧 → Mortal 建议链路。

录像必须从一局的干净发牌开始（四家牌河为空、自家 13 张且无副露）。

    python scripts\validate_round.py --video data\videos\round_clean.mp4 --fps 4 --out out\round_report.json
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

from majsoul_eye.reporting import RoundReport  # noqa: E402
from majsoul_eye.frame_capture import RecentFrameBuffer  # noqa: E402
from majsoul_eye.state.auto_round import AutoRoundRuntime  # noqa: E402
from majsoul_eye.vision.field_reader import FieldReader  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="完整录像上的实时链路验证")
    ap.add_argument("--video", required=True)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--start-seconds", type=float, default=0.0,
                    help="从录像的该秒数开始处理，跳过前面的画面")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--player", type=int, default=0, choices=range(4))
    ap.add_argument("--out", default=None, help="报告 JSON 路径")
    ap.add_argument("--capture-frames", type=int, default=24,
                    help="在开局/换局/阻塞时保存之前 N 帧的画面，0 表示关闭")
    ap.add_argument("--capture-dir", default="out/round_captures")
    args = ap.parse_args()

    src = Path(args.video)
    if not src.is_absolute():
        src = REPO / src
    if not src.exists():
        print(f"找不到录像：{src}", file=sys.stderr)
        return 2

    field_reader = FieldReader()
    report = RoundReport()
    capture = None
    if args.capture_frames > 0:
        capture = RecentFrameBuffer(max_frames=args.capture_frames)
    manager = AutoRoundRuntime.start_local(
        player_id=args.player, field_reader=field_reader, timeout=120.0)
    gen = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    info = next(gen)
    w, h = info["size"]
    vfps = float(info.get("fps") or 30.0)
    stride = max(1, int(round(vfps / max(0.2, args.fps))))
    print(f"录像 {src.name}  {w}x{h}  {vfps:.2f}fps  步长={stride}")

    t0 = time.perf_counter()
    processed = 0
    try:
        for idx, raw in enumerate(gen):
            t = idx / vfps
            if t < args.start_seconds:
                continue
            if args.max_seconds and t > args.max_seconds:
                break
            if idx % stride:
                continue
            img = Image.frombytes("RGB", (w, h), raw)
            if capture is not None:
                capture.append(img, t=t, frame=idx)
            had_session = len(report.sessions) > 0
            proc_t0 = time.perf_counter()
            u = manager.process(img, t=t, frame=idx)
            report.add_timing((time.perf_counter() - proc_t0) * 1000.0)
            report.record(t, u)
            if capture is not None:
                if u.blocked:
                    dest = capture.save(REPO / args.capture_dir,
                                        reason="blocked", t=t, frame=idx)
                    if dest:
                        print(f"t={t:7.2f} 阻塞截图 → {dest}")
                elif u.started:
                    reason = "new_round" if had_session else "first_start"
                    dest = capture.save(REPO / args.capture_dir,
                                        reason=reason, t=t, frame=idx)
                    if dest:
                        print(f"t={t:7.2f} 开局截图 → {dest}")
            processed += 1
            if u.started:
                hd = u.clean.header
                print(f"t={t:7.2f} 新 Session：{hd.bakaze}{hd.kyoku}局 "
                      f"亲={hd.oya} 分数={hd.scores} 宝牌={hd.dora_marker}")
            if getattr(u, "advice", None):
                print(f"t={t:7.2f} 建议 {u.advice.get('type')} "
                      f"{u.advice.get('pai', '')}")
            if u.blocked:
                print(f"t={t:7.2f} 阻塞：{u.note}")
            elif u.note:
                print(f"t={t:7.2f} {u.note}")
    finally:
        try:
            gen.close()
        except Exception:
            pass
        manager.close()

    elapsed = time.perf_counter() - t0
    report.frames = processed
    print("-" * 72)
    for line in report.summary_lines():
        print(line)
    print(f"处理 {processed} 帧，用时 {elapsed:.1f}s，"
          f"{processed / max(elapsed, 1e-6):.2f} 帧/秒")
    if report.sessions == []:
        print("警告：没有检测到干净发牌开局；请确认录像从一局发牌开始。")

    out = Path(args.out) if args.out else REPO / "out" / "round_report.json"
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"报告 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
