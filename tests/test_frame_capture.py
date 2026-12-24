"""t34 · 最近帧缓冲与过渡截图落盘。"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

from PIL import Image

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
    print("t34 · 过渡帧采集")
    print("=" * 72)
    from majsoul_eye.frame_capture import RecentFrameBuffer

    buf = RecentFrameBuffer(max_frames=3)
    for i, color in enumerate(("red", "green", "blue", "white")):
        buf.append(Image.new("RGB", (32, 24), color), t=float(i), frame=i)
    snap = buf.snapshot()
    check("只保留最近 N 帧", lambda: [f.frame for f in snap] == [1, 2, 3])
    check("帧数据可解码为 JPEG",
          lambda: Image.open(__import__("io").BytesIO(snap[-1].jpeg)).size
          == (32, 24))

    with tempfile.TemporaryDirectory() as td:
        dest = buf.save(Path(td), reason="new_round", t=3.0, frame=3)
        files = sorted(p.name for p in dest.glob("*.jpg"))
        meta = json.loads((dest / "meta.json").read_text(encoding="utf-8"))
        check("落盘保存对应帧和元数据",
              lambda: len(files) == 3 and meta["reason"] == "new_round"
              and len(meta["frames"]) == 3 and meta["frame"] == 3)

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
