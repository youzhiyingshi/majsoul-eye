"""scripts/river_grid.py —— 用固定槽位查看四家牌河识别结果。

用法：
    python scripts/river_grid.py --img out/shot14.png
    python scripts/river_grid.py --img out/shot14.png --out out/river_grid/shot14

每家的输出：
    canvas_<seat>.png   拍平画布 + 槽位框 + 弃牌序号
    sheet_<seat>.png    按弃牌顺序排好的 18 个槽位，带 top-1/top-2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision import river_grid as RG  # noqa: E402
from majsoul_eye.vision import tile_cls, tiles  # noqa: E402


def _font(size: int):
    for p in (r"C:\Windows\Fonts\msyh.ttc",
              r"C:\Windows\Fonts\simhei.ttf",
              r"C:\Windows\Fonts\simsun.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_canvas(canvas: Image.Image, slots: list[RG.RiverSlot], path: Path) -> None:
    img = canvas.copy()
    d = ImageDraw.Draw(img)
    f = _font(13)
    for s in slots:
        col = (255, 40, 40) if s.occupied else (160, 160, 160)
        d.rectangle(s.box, outline=col, width=2)
        d.text((s.box[0] + 3, s.box[1] + 3), f"{s.order:02d}", fill=(0, 255, 80), font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def make_sheet(slots: list[RG.RiverSlot], path: Path) -> None:
    """18 个槽位按弃牌顺序排成 6×3，每格放裁剪图和识别结果。"""
    cell_w, cell_h = 156, 184
    pad = 8
    cols = 6
    rows = (len(slots) + cols - 1) // cols
    img = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (250, 250, 248))
    d = ImageDraw.Draw(img)
    f13 = _font(13)
    f11 = _font(11)
    for idx, s in enumerate(slots):
        r, c = divmod(idx, cols)
        x = pad + c * cell_w
        y = pad + r * cell_h
        d.rectangle((x, y, x + cell_w - 8, y + cell_h - 8), outline=(220, 220, 215))
        crop = s.image.resize((s.image.width * 2, s.image.height * 2), Image.LANCZOS)
        cx = x + (cell_w - 8 - crop.width) // 2
        cy = y + 6
        if s.occupied:
            img.paste(crop, (cx, cy))
            head = (f"#{s.order:02d}  {s.label}  {s.score:.2f}"
                    + ("  横" if s.sideways else "")
                    + ("  ?" if s.low_conf else ""))
            d.text((x + 8, y + 150), head, fill=(32, 32, 32), font=f13)
            if len(s.ranked) > 1:
                lab, sc = s.ranked[1]
                d.text((x + 8, y + 167), f"2nd {lab} {sc:.2f}", fill=(110, 110, 110), font=f11)
        else:
            d.text((x + 8, y + 160), f"#{s.order:02d}  --", fill=(130, 130, 130), font=f13)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="固定槽位牌河识别")
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--model", default=None, help="默认 models/tile_cls.pt（存在时自动用）")
    ap.add_argument("--templates-only", action="store_true",
                    help="强制使用旧的模板匹配")
    args = ap.parse_args()

    src = Path(args.img)
    if not src.is_absolute():
        src = REPO / src
    img = Image.open(src).convert("RGB")
    out = Path(args.out) if args.out else REPO / "out" / "river_grid" / src.stem
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)

    templates = None
    classifier = None
    model_path = Path(args.model) if args.model else REPO / "models" / "tile_cls.pt"
    if not model_path.is_absolute():
        model_path = REPO / model_path
    if not args.templates_only and model_path.exists():
        model, labels, _size = tile_cls.load_model(model_path)

        def classifier(im):
            return tile_cls.predict(im, model, labels, topk=args.topk)

        print(f"模型：{model_path}")
    else:
        templates = tiles.load_templates(REPO / "assets" / "tiles")
        print("模型未使用，走模板匹配")

    summary = {}
    for seat in RG.SEATS:
        canvas, slots = RG.read_river_slots(
            img, seat, templates, topk=args.topk, classifier=classifier)
        draw_canvas(canvas, slots, out / f"canvas_{seat}.png")
        make_sheet(slots, out / f"sheet_{seat}.png")
        summary[seat] = [
            {
                "order": s.order,
                "row": s.row,
                "col": s.col,
                "box": list(s.box),
                "occupancy": round(s.occupancy, 3),
                "occupied": s.occupied,
                "label": s.label if s.occupied else None,
                "score": round(s.score, 3),
                "low_conf": s.low_conf,
                "sideways": s.sideways,
                "topk": [[lab, round(sc, 3)] for lab, sc in s.ranked],
            }
            for s in slots
        ]

        n = sum(s.occupied for s in slots)
        print(f"{seat}: {n} 张")
        for r in range(RG.ROWS):
            line = []
            for s in slots[r * RG.COLS:(r + 1) * RG.COLS]:
                if s.occupied:
                    line.append(f"{s.label}({s.score:.2f})")
                else:
                    line.append("--")
            print("  " + "  ".join(line))
        print(f"  → {out / f'sheet_{seat}.png'}")

    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] 结果 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
