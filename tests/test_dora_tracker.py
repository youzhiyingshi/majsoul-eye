"""t32 · 多宝牌指示牌读取与新增跟踪。"""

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
    print("t32 · 宝牌指示牌")
    print("=" * 72)

    from PIL import Image
    from majsoul_eye.protocol import Event, MjaiExporter, RoundHeader
    from majsoul_eye.state.dora_tracker import DoraTracker
    from majsoul_eye.vision.dora_reader import (
        DoraObservation, read_dora_observation)

    shot12 = ROOT / "out" / "shot12.png"
    shot14 = ROOT / "out" / "shot14.png"
    if shot12.exists():
        obs = read_dora_observation(Image.open(shot12).convert("RGB"))
        check("真实帧 shot12 读出 2 张指示牌",
              lambda: obs.count == 2 and obs.ready
              and obs.labels == ("5p", "1s"))
        if shot14.exists():
            obs14 = read_dora_observation(
                Image.open(shot14).convert("RGB"))
            check("真实帧 shot14 读出 5 张指示牌",
                  lambda: obs14.count == 5 and obs14.ready
                  and obs14.labels == ("5m", "2m", "5s", "1p", "1s"))
    else:
        print("  SKIP  缺少 out/shot12.png / out/shot14.png")

    def obs(labels):
        return DoraObservation(tuple(labels),
                               tuple(1.0 for _ in labels),
                               tuple((0, 0, 1, 1) for _ in labels))

    tr = DoraTracker(initial=("5p",))
    check("第一帧相同数量不产生新宝牌",
          lambda: tr.update_observation(obs(("5p",))) == ())
    check("数量增加且前缀一致时输出新增指示牌",
          lambda: tr.update_observation(obs(("5p", "1s"))) == ("1s",))
    check("连续多张新增按从左到右输出",
          lambda: tr.update_observation(obs(("5p", "1s", "9m", "3z")))
          == ("9m", "3z"))
    check("低置信度未知牌不推进",
          lambda: tr.update_observation(obs(("5p", "1s", "9m", None))) == ())
    check("数量减少不产生假宝牌",
          lambda: tr.update_observation(obs(("5p", "1s"))) == ())

    # 协议层已有 dora 事件；确认导出器与校验逻辑可用。
    base = ("1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s",
            "E", "E", "F", "F")
    header = RoundHeader(dora_marker="5p",
                         tehais=(base,) + (("?",) * 13,) * 3)
    mj = MjaiExporter(header).build([
        Event("dora", t=1.0, dora_marker="1s")])
    check("dora 事件可导出为 mjai",
          lambda: any(x.get("type") == "dora"
                      and x.get("dora_marker") == "1s" for x in mj))

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
