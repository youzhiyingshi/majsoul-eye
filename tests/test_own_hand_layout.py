"""t39 · 真实手牌帧里的牌内花纹不应被误判为副露。"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    print("=" * 72)
    print("t39 · 自家手牌分割（真实帧）")
    print("=" * 72)
    fixture = ROOT / "tests" / "fixtures" / "real_own_hand_225.jpg"
    if not fixture.exists():
        print("  SKIP  缺少真实手牌夹具")
        return 0
    from PIL import ImageDraw
    from majsoul_eye.vision import extract
    from majsoul_eye.state.frame_stream import _own_signature, _OWN_SIG_MAX_MAD

    img = Image.open(fixture).convert("RGB")
    big, drawn, small = extract.locate_own_hand(img)
    ok1 = len(big) == 13
    ok2 = len(small) == 0
    mod = img.copy()
    b = big[0]
    draw = ImageDraw.Draw(mod)
    bg = img.getpixel((int((b.x0 + b.x1) / 2), int(b.y0 + 12)))
    draw.rectangle((int(b.x0 + 12), int(b.y0 + 20),
                    int(b.x1 - 12), int(b.y1 - 12)), fill=bg)
    one_tile_mad = float(abs(_own_signature(img) - _own_signature(mod)).mean())
    ok3 = one_tile_mad > _OWN_SIG_MAX_MAD
    print(f"  {'PASS' if ok1 else 'FAIL'}  真实手牌帧切出 13 张暗手（实际 {len(big)}）")
    print(f"  {'PASS' if ok2 else 'FAIL'}  牌内圆/花纹不被当成副露（副露块 {len(small)}）")
    print(f"  {'PASS' if ok3 else 'FAIL'}  单张牌变化会刷新手牌缓存"
          f"（MAD={one_tile_mad:.3f} > 阈值 {_OWN_SIG_MAX_MAD:.2f}）")
    print("=" * 72)
    if ok1 and ok2 and ok3:
        print("全部通过")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
