"""保留最近若干帧，用于把开局、换局、阻塞前的画面落盘排查。"""

from __future__ import annotations

import io
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class CapturedFrame:
    t: float
    frame: int
    jpeg: bytes


class RecentFrameBuffer:
    def __init__(self, max_frames: int = 8, quality: int = 85):
        self.max_frames = max(1, int(max_frames))
        self.quality = int(quality)
        self._frames: deque[CapturedFrame] = deque(maxlen=self.max_frames)

    def append(self, image: Image.Image, *, t: float, frame: int) -> None:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=self.quality)
        self._frames.append(CapturedFrame(float(t), int(frame),
                                          buf.getvalue()))

    def snapshot(self) -> list[CapturedFrame]:
        return list(self._frames)

    def save(self, directory: Path, *, reason: str, t: float,
             frame: int) -> Path | None:
        frames = list(self._frames)
        if not frames:
            return None
        dest = Path(directory) / f"{reason}_{int(round(float(t) * 1000)):09d}"
        dest.mkdir(parents=True, exist_ok=True)
        for i, cf in enumerate(frames, 1):
            name = f"{i:02d}_{cf.t:08.2f}s_f{cf.frame}.jpg"
            (dest / name).write_bytes(cf.jpeg)
        meta = {
            "reason": reason,
            "t": float(t),
            "frame": int(frame),
            "frames": [
                {"index": i, "t": cf.t, "frame": cf.frame}
                for i, cf in enumerate(frames, 1)
            ],
        }
        (dest / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return dest
