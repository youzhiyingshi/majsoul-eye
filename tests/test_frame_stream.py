"""t21 · 整帧视觉链路：缓存、自家/牌河事件与录像回放。"""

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


def main() -> int:
    print("=" * 72)
    print("t21 · 整帧视觉链路")
    print("=" * 72)

    from PIL import Image
    from majsoul_eye.state.frame_stream import FrameStream
    from majsoul_eye.vision import classifier, river_grid

    shot = ROOT / "out" / "shot14.png"
    if shot.exists():
        clf = classifier.load_classifier()
        img = Image.open(shot).convert("RGB")

        calls = {"n": 0}

        def counted(im, topk=3):
            calls["n"] += 1
            return clf(im, topk=topk)

        first = river_grid.read_river_grid(img, classifier=counted)
        first_calls = calls["n"]
        calls["n"] = 0
        second = river_grid.read_river_grid(img, classifier=counted,
                                            previous=first)
        check("第二次读同一帧不再重复跑 CNN",
              lambda: first_calls > 0 and calls["n"] == 0)
        check("缓存前后牌河识别结果一致",
              lambda: all(
                  [(s.order, s.occupied, s.label, s.sideways) for s in first[k]]
                  == [(s.order, s.occupied, s.label, s.sideways) for s in second[k]]
                  for k in first))

        fs = FrameStream(classifier=clf)
        sig0 = fs.process(img, t=0.0, frame=0)
        sig1 = fs.process(img, t=0.2, frame=1)
        check("首帧建立基线不出事件",
              lambda: sig0.own_events == [] and sig0.river_events == [])
        check("第二帧同一画面也不出事件",
              lambda: sig1.own_events == [] and sig1.river_events == [])
        check("整帧同时给出自家手牌与四家牌河",
              lambda: len(sig1.own.concealed) == 13
              and all(len(sig1.grids[k]) == 24 for k in river_grid.SEATS))
    else:
        print("  SKIP  out/shot14.png 不存在")

    video = ROOT / "data" / "videos" / "模切手切.mp4"
    if not video.exists():
        print("  SKIP  模切手切.mp4 不存在")
    else:
        try:
            import imageio_ffmpeg
            clf = classifier.load_classifier()
            fs = FrameStream(classifier=clf)
            gen = imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")
            info = next(gen)
            w, h = info["size"]
            vfps = float(info.get("fps") or 30.0)
            own_events = []
            try:
                for idx, raw in enumerate(gen):
                    if idx % 5:
                        continue
                    t = idx / vfps
                    if t > 7.5:
                        break
                    sig = fs.process(Image.frombytes("RGB", (w, h), raw),
                                     t=t, frame=idx)
                    own_events.extend(sig.own_events)
            finally:
                try:
                    gen.close()
                except Exception:
                    pass
            tsumo = [e for e in own_events if e.kind == "tsumo"]
            dapai = [e for e in own_events if e.kind == "dahai"]
            check("录像里识别到自家摸牌 7m",
                  lambda: any(e.pai == "7m" for e in tsumo))
            check("录像里识别到自家手切 4p",
                  lambda: any(e.pai == "4p" and e.tsumogiri is False
                              for e in dapai))
        except Exception:
            check("录像回放", lambda: (_ for _ in ()).throw(sys.exc_info()[1]))

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
