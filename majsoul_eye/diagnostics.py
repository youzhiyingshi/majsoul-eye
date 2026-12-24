"""手动保存实战识别现场。点击时固定窗口，后台写入，不中断对局。"""

from __future__ import annotations

import io
import json
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image

from .ui.event_log import format_event
from .vision.replay import replay_controls_visible as _replay_controls_visible


class ManualCapture:
    """普通启动仅在内存保留压缩帧，诊断启动复用已有的原图和逐帧数据。"""

    def __init__(self, directory=None, snapshot=None):
        base = Path(os.environ.get("MAJSOUL_DIAG_OUT",
                                   Path(__file__).resolve().parents[1] / "majsoul-diag"))
        self.directory = directory or base / datetime.now().strftime("out_%Y%m%d_%H%M%S")
        self._snapshot = snapshot
        self._frames = deque(maxlen=max(8, int(os.getenv("MAJSOUL_DIAG_RING_FRAMES", "40"))))
        self._lock = threading.Lock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="manual-save")
        self._pending = None

    def record(self, image, update, hud, *, t, frame):
        """在与 HUD 相同的处理周期保存已提交事件及其识别证据。"""
        runtime = update.runtime_update
        info = {"frame": frame, "t": round(t, 3), "hud": vars(hud),
                "committed_events": [], "structure_hints": [], "log": []}
        if runtime is not None:
            events = runtime.session.committed_events
            info["committed_events"] = [e.to_dict() for e in events]
            info["structure_hints"] = [vars(h) for h in runtime.opp_hints]
            info["log"] = [format_event(e)[0] for e in events]
        jpeg = None
        if self._snapshot is None:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=88)
            jpeg = buf.getvalue()
            info["seq"] = frame + 1
            if runtime is not None:
                sig = runtime.signals
                info.update(
                    own=sig.own.to_dict() if sig.own else None,
                    own_events=[e.to_dict() for e in sig.own_events],
                    river_events=[e.to_dict() for e in sig.river_events],
                    river_slots={s: [[v.order, v.label, round(float(v.score), 3)]
                                     for v in slots if v.occupied]
                                 for s, slots in sig.grids.items()},
                    sideways_slots={s: [v.order for v in slots if v.occupied and v.sideways]
                                    for s, slots in sig.grids.items()})
        with self._lock:
            self._frames.append((info, jpeg))

    def request(self):
        """仅由界面线程调用。保存期间重复点击共用同一份结果。"""
        if self._pending is not None and not self._pending.done():
            return self._pending
        with self._lock:
            items = list(self._frames)
        if self._snapshot is not None:
            # 同一帧开局检测与正式识别可能分别记录一次，只合并到最后一条。
            extra = {(rec["frame"], rec["t"]): rec for rec, _ in items}
            merged = []
            for rec, img in reversed(self._snapshot()):
                details = extra.pop((rec["frame"], rec["t"]), {})
                merged.append(({**rec, **details}, img))
            items = list(reversed(merged))
        if not items:
            raise ValueError("暂无画面")
        self._pending = self._writer.submit(self._write, items, datetime.now())
        return self._pending

    def _write(self, items, clicked):
        folder = self.directory / clicked.strftime("manual_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=False)
        records, files, lines = [], [], []
        replay_votes = 0
        for i, (rec, img) in enumerate(items, 1):
            records.append(rec)
            if img is None:
                continue
            name = f"{i:02d}_seq{rec['seq']:05d}_t{rec['t']:.3f}_f{rec['frame']}.jpg"
            if isinstance(img, bytes):
                (folder / name).write_bytes(img)
            else:
                img.save(folder / name, format="JPEG", quality=88)
            if i > len(items) - 3:
                if isinstance(img, bytes):
                    img = Image.open(io.BytesIO(img))
                replay_votes += _replay_controls_visible(img)
            files.append(dict(seq=rec["seq"], t=rec["t"], frame=rec["frame"], file=name))
            for label in rec.get("log", []):
                lines.append(f"{rec['t']:.3f}s  {label}")
            for hint in rec.get("structure_hints", []):
                lines.append(f"  {hint['seat']}  {hint['evidence']}")
        if not files:
            raise OSError("没有可保存的截图")
        replay = replay_votes >= 2
        payload = dict(dumped_at=clicked.timestamp(), manual_at=records[-1]["t"],
                       context=dict(where="manual", replay_controls_visible=replay),
                       issues=[], ring_size=len(records), files=files, records=records)
        (folder / "failure.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        title = f"手动保存  {clicked:%Y-%m-%d %H:%M:%S}  {len(files)} 帧"
        if replay:
            title += "  [牌谱回放]"
        (folder / "summary.txt").write_text(
            "\n".join([title, *lines]) + "\n", encoding="utf-8")
        return folder

    def close(self):
        self._writer.shutdown(wait=True)


