"""t18 · 场况 OCR / 亲家 / 分数 / 本场供托 / 宝牌回归。"""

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


def _raises(fn, exc_type) -> bool:
    try:
        fn()
    except exc_type:
        return True
    return False


def main() -> int:
    print("=" * 72)
    print("t18 · 场况读取")
    print("=" * 72)

    from PIL import Image
    from majsoul_eye.protocol import RoundHeader
    from majsoul_eye.vision.field_reader import (
        FieldObservation,
        FieldReadError,
        FieldReader,
    )
    from majsoul_eye.vision import own_hand

    shot12 = ROOT / "out" / "shot12.png"
    shot13 = ROOT / "out" / "shot13.png"
    shot14 = ROOT / "out" / "shot14.png"
    if not (shot12.exists() and shot13.exists() and shot14.exists()):
        print("  SKIP  缺少 out/shot12.png、shot13.png 或 shot14.png")
        print("全部通过（跳过）")
        return 0

    reader = FieldReader()
    im12 = Image.open(shot12).convert("RGB")
    im13 = Image.open(shot13).convert("RGB")
    im14 = Image.open(shot14).convert("RGB")
    f12 = reader.read(im12)
    f13 = reader.read(im13)
    f14 = reader.read(im14)

    # 中央四个风位牌：左下=自家、右下=下家、右上=对家、左上=上家。
    # shot12 的红东在右下 → 下家（actor=1）亲。旧映射把 right/top 写反了。
    check("shot12 东1局、下家亲、25000 均分",
          lambda: (f12.bakaze, f12.kyoku, f12.oya, f12.scores)
          == ("E", 1, 1, (25000, 25000, 25000, 25000)))
    check("shot12 供托 0、本场 1", lambda: (f12.kyotaku, f12.honba) == (0, 1))
    check("shot12 宝牌指示牌 5p", lambda: f12.dora_marker == "5p")
    check("shot12 无未识别字段", lambda: f12.missing() == [])

    check("shot13 庄家是对家（actor=2）", lambda: f13.oya == 2)
    check("shot13 场风局数与宝牌",
          lambda: (f13.bakaze, f13.kyoku, f13.dora_marker) == ("E", 1, "5p"))

    check("shot14 东3局、庄家是 actor=3",
          lambda: (f14.bakaze, f14.kyoku, f14.oya) == ("E", 3, 3))
    check("shot14 四家分数按座位映射",
          lambda: f14.scores == (24500, 24400, 24200, 23900))
    check("shot14 供托 3、本场 1", lambda: (f14.kyotaku, f14.honba) == (3, 1))
    check("shot14 第一张宝牌指示牌 5m", lambda: f14.dora_marker == "5m")

    obs = own_hand.read_own_hand(im12, classifier=reader._clf)
    header = f12.to_header(obs.hand_tiles)
    check("FieldReader → RoundHeader",
          lambda: isinstance(header, RoundHeader)
          and header.oya == 1 and header.dora_marker == "5p")
    check("RoundHeader 自家 13 张、其他家 13 个 ?",
          lambda: len(header.tehais[0]) == 13
          and header.tehais[0] == tuple(obs.hand_tiles)
          and all(t == "?" for t in header.tehais[1]))

    overridden = f12.apply_overrides({"honba": 2, "oya": 3,
                                      "scores": [10000, 20000, 30000, 40000]})
    check("manual override 覆盖不可靠字段",
          lambda: overridden.honba == 2 and overridden.oya == 3
          and overridden.scores == (10000, 20000, 30000, 40000))
    check("空场况 + 人工字段可直接构造局头",
          lambda: FieldObservation(bakaze="S", kyoku=2, honba=0, kyotaku=1,
                                   oya=1, scores=(25000,) * 4,
                                   dora_marker="E")
          .to_header(obs.hand_tiles).bakaze == "S")
    check("缺字段时 to_header 抛 FieldReadError",
          lambda: _raises(lambda: FieldObservation().to_header(obs.hand_tiles),
                          FieldReadError))

    print("=" * 72)
    if _failures:
        print(f"FAIL {len(_failures)} 项：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
