"""把 out/extract/ 里的结果拼成对照图，肉眼验收。

既可以单独跑，也被 run.py 调用：
    python scripts/preview_extract.py [--extract out/extract] [--out out]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

ORDER = ["hand"] + [f"river_{s}" for s in ("self", "top", "left", "right")] \
        + [f"meld_{s}" for s in ("self", "top", "left", "right")] + ["dora", "info"]


def _sheet(items, path: Path, cols: int, thumb_w: int = 110, label_h: int = 16) -> None:
    scaled = []
    for name, im in items:
        h = max(1, int(im.height * thumb_w / im.width))
        scaled.append((name, im.resize((thumb_w, h), Image.LANCZOS)))
    row_h = max(s[1].height for s in scaled) + label_h + 6
    rows = (len(scaled) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (thumb_w + 6) + 6, rows * row_h + 6), (24, 24, 28))
    pen = ImageDraw.Draw(canvas)
    for i, (name, im) in enumerate(scaled):
        r, c = divmod(i, cols)
        x = 6 + c * (thumb_w + 6)
        y = 6 + r * row_h
        canvas.paste(im, (x, y))
        pen.text((x, y + im.height + 2), name, fill=(200, 200, 200))
    canvas.save(path)


def main(extract_dir: Path | None = None, out_dir: Path | None = None) -> list[Path]:
    ex = extract_dir or (ROOT / "out" / "extract")
    out = out_dir or (ROOT / "out")
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = ex / "manifest.json"
    if not manifest_path.exists():
        print(f"[预览] {manifest_path} 不存在，先跑一次切图")
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    made: list[Path] = []
    for key in ORDER:
        pieces = manifest.get(key)
        if not pieces:
            continue
        items = []
        for p in pieces:
            f = ex / p["file"]
            if not f.exists():
                continue
            im = Image.open(f)
            label = Path(p["file"]).stem
            if p.get("note"):
                label += "*"
            items.append((label, im))
        if not items:
            continue
        cols = 14 if key == "hand" else (8 if "river" in key else 6)
        path = out / f"ex_{key}.png"
        _sheet(items, path, cols)
        made.append(path)
        print(f"        {key:14s} {len(items):2d} 张 -> {path.name}")
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    e = Path(args.extract) if args.extract else None
    o = Path(args.out) if args.out else None
    main(e, o)
