"""scripts/own_hand.py —— 识别一张截图里的自家手牌并输出核对图。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision import own_hand  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="识别自家手牌（暗手 + 独立摸牌）")
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default=None, help="核对图路径；默认 out/own_hand/<图像名>.png")
    ap.add_argument("--model", default=None)
    ap.add_argument("--templates-only", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    src = Path(args.img)
    if not src.is_absolute():
        src = REPO / src
    img = Image.open(src).convert("RGB")
    obs = own_hand.read_own_hand(img, model_path=args.model,
                                 templates_only=args.templates_only)

    print(f"图片 {img.size}")
    print(f"暗手 {len(obs.concealed)} 张：{' '.join(obs.hand_tiles)}")
    if obs.drawn:
        print(f"摸牌：{obs.drawn.label} ({obs.drawn.score:.2f})")
    else:
        print("摸牌：无")
    if obs.melds:
        print(f"副露区 {len(obs.melds)} 张："
              + " ".join(t.label for t in obs.melds))
    if obs.low_confidence:
        print("注意：有低置信度牌，见核对图上的 ? 标记")

    out = Path(args.out) if args.out else REPO / "out" / "own_hand" / f"{src.stem}.png"
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    preview = img.copy()
    draw = ImageDraw.Draw(preview)
    for t in obs.concealed + ([obs.drawn] if obs.drawn else []) + obs.melds:
        color = (255, 210, 0) if t.low_conf else (60, 220, 120)
        draw.rectangle(t.box, outline=color, width=3)
        text = "?" if t.low_conf else f"{t.label} {t.score:.2f}"
        if t.drawn:
            text = "摸:" + text
        draw.text((t.box[0] + 3, max(0, t.box[1] - 18)), text, fill=color)
    preview.save(out)
    print(f"核对图 → {out}")

    if args.json:
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
