"""从 area/ 的标注图里提取红框 —— 支持"四条直线画的四边形"，不只是正矩形。

输出两组坐标：
  bbox  外接矩形（少量场景够用）
  quad  四个角点（斜放的框必须用这个，否则会把框外的头像也圈进来）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
AREA = ROOT / "data" / "calibration" / "area"


def red_mask(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("RGB"), dtype=np.int16)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    # 标注框固定是纯红 (237,28,36)，容差 ±6
    return (np.abs(r - 237) <= 6) & (np.abs(g - 28) <= 8) & (np.abs(b - 36) <= 8)


def four_corners(mask: np.ndarray):
    """取四边形的四个角：在 x+y / x-y 的四个极值方向上各取一点。

    对"斜放的矩形/梯形"这类标注，这比外接矩形准得多 ——
    外接矩形会把斜框外的东西一起圈进来。
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None, None
    s = xs + ys
    d = xs - ys
    corners = {
        "tl": (int(xs[np.argmin(s)]), int(ys[np.argmin(s)])),   # 左上
        "br": (int(xs[np.argmax(s)]), int(ys[np.argmax(s)])),   # 右下
        "tr": (int(xs[np.argmax(d)]), int(ys[np.argmax(d)])),   # 右上
        "bl": (int(xs[np.argmin(d)]), int(ys[np.argmin(d)])),   # 左下
    }
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return corners, bbox


def main() -> int:
    files = sorted(AREA.glob("*.png"))
    if not files:
        print(f"{AREA} 里没有 png")
        return 1

    table = {}
    print(f"{'区域':<16} {'四角（tl / tr / br / bl）':<58} {'是否斜放'}")
    print("-" * 96)
    for f in files:
        im = Image.open(f)
        mask = red_mask(im)
        corners, bbox = four_corners(mask)
        if corners is None:
            print(f"{f.stem:<16} 没找到红框")
            continue

        W, H = im.size
        tl, tr, br, bl = corners["tl"], corners["tr"], corners["br"], corners["bl"]
        # 判断是不是斜的：四个角里有没有哪个明显偏离外接矩形的角
        x0, y0, x1, y1 = bbox
        off = max(abs(tl[0] - x0), abs(tl[1] - y0), abs(br[0] - x1), abs(br[1] - y1),
                  abs(tr[0] - x1), abs(tr[1] - y0), abs(bl[0] - x0), abs(bl[1] - y1))
        skew = off > 8

        table[f.stem] = {
            "size": (W, H),
            "bbox": bbox,
            "quad": {"tl": tl, "tr": tr, "br": br, "bl": bl},
            "skew": bool(skew),
        }
        q = (f"tl{tl} tr{tr} br{br} bl{bl}")
        print(f"{f.stem:<16} {q:<58} {'斜' if skew else ''}")

    out = ROOT / "out" / "areas.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n共 {len(table)} 个区域 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
