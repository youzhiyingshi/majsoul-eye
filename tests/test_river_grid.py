"""验收脚本 t09 —— 牌河固定槽位与占用检测。

    python tests/test_river_grid.py
"""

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
    print("t09 · 牌河固定槽位")
    print("=" * 72)

    from PIL import Image

    from majsoul_eye.vision import river_grid as RG

    blank = Image.new("RGB", (1920, 1080), (40, 80, 140))
    check("四家拍平画布都是 576×384",
          lambda: all(RG.rectify_river(blank, s).size == (576, 384)
                      for s in RG.SEATS))

    check("每家 24 个槽位且不重复（含第四排）",
          lambda: all(len({(c, r) for c, r in RG.discard_order(s)}) == 24
                      and len(RG.discard_order(s)) == 24 for s in RG.SEATS))
    check("self 从左上开始、top 从右下开始",
          lambda: (RG.discard_order("self")[0] == (0, 0)
                   and RG.discard_order("self")[-1] == (5, 3)
                   and RG.discard_order("top")[0] == (5, 3)
                   and RG.discard_order("top")[-1] == (0, 0)))
    check("四家槽位框都在画布内",
          lambda: all(0 <= RG.slot_box(s, c, r)[0] < 576
                      and 0 <= RG.slot_box(s, c, r)[1] < 384
                      and RG.slot_box(s, c, r)[2] <= 576
                      and RG.slot_box(s, c, r)[3] <= 384
                      for s in RG.SEATS
                      for c, r in RG.discard_order(s)))
    check("空蓝底槽位占用率低",
          lambda: RG.slot_occupancy(blank.crop((0, 0, 74, 72))) < RG.OCCUPANCY_MIN)

    from majsoul_eye.vision import tiles

    tile = {t.label: t.image
            for t in tiles.load_templates(ROOT / "assets" / "tiles")}["1m"]

    def sideways_probe(angle: int):
        canvas = Image.new("RGB", (RG.CANON_W, RG.CANON_H), (45, 78, 124))
        img = tile.rotate(angle, expand=True) if angle else tile
        w, h = RG.CROP_SIZE_ROWS["self"][0]
        scale = min(w * 0.9 / img.width, h * 0.95 / img.height)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
        cx, cy = RG.slot_center("self", 2, 0)
        canvas.paste(img, (int(cx - img.width / 2), int(cy - img.height / 2)))
        return RG.sideways_crop(canvas, "self", 2, 0)

    check("正常竖牌不判成横牌", lambda: sideways_probe(0) is None)
    check("横置牌能被检测出来", lambda: sideways_probe(90) is not None)

    shot = ROOT / "out" / "shot14.png"
    if not shot.exists():
        print("  SKIP  out/shot14.png 不存在")
    else:
        img = Image.open(shot).convert("RGB")
        counts = {}
        for s in RG.SEATS:
            _canvas, slots = RG.read_river_slots(img, s)
            counts[s] = sum(x.occupied for x in slots)
        check("样例 shot14 占用张数 14/14/15/15",
              lambda: counts == {"self": 14, "top": 14, "left": 15, "right": 15})
        print(f"        实际：{counts}")

    riichi = ROOT / "tests" / "fixtures" / "real_riichi_3s_467.jpg"
    if riichi.exists():
        from majsoul_eye.vision.classifier import load_classifier

        _canvas, rslots = RG.read_river_slots(
            Image.open(riichi).convert("RGB"), "right",
            classifier=load_classifier())
        riichi_slot = rslots[7]
        check("真实横置立直牌识别为 3s 且标记 sideways",
              lambda: riichi_slot.label == "3s"
              and riichi_slot.sideways and riichi_slot.score >= 0.55)
    else:
        print("  SKIP  缺少 tests/fixtures/real_riichi_3s_467.jpg")

    print("=" * 72)
    if _failures:
        print("FAIL：" + "；".join(_failures))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
