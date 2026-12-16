"""tiles.py —— 把牌从画面里"切"出来。

L07a 只做切，不做认：每张牌裁成统一尺寸的 RGB 小图。
认牌（模板匹配）是 L07b 的事，接口先占位。

为什么要统一尺寸
----------------
手牌的牌大约 61x88，牌河里的只有 35x50。后面的识别（模板匹配 / CNN）
都要求输入尺寸一致，所以裁完立刻 resize 到 PATCH_SIZE。

为什么必须是 RGB 不是灰度
-------------------------
赤 5（红色的五）和普通 5 只有**颜色**不同，形状完全一样。
转灰度后两者亮度接近，永远分不开。所以整条链路都保留 RGB。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import detect  # noqa: E402
import layout  # noqa: E402

#: 所有牌统一缩放到这个尺寸。比例 3:4，和牌本身（约 61x88）接近，变形很小。
PATCH_SIZE = (48, 64)

#: 判断某个区域"有没有牌"的阈值：牌面像素占比超过它就认为有牌。
OCCUPANCY_MIN = 0.35


@dataclass(frozen=True)
class Box:
    """像素矩形，右/下开区间，可直接用于 crop。"""

    x0: int
    y0: int
    x1: int
    y1: int


# --------------------------------------------------------------------------- #
# 裁剪
# --------------------------------------------------------------------------- #
def make_patch(img: Image.Image, box) -> Image.Image:
    """从截图里裁一块，缩放成 PATCH_SIZE 的 RGB 图。

    box 可以是 (x0, y0, x1, y1) 元组，也可以是 detect.Box / tiles.Box。
    """
    if isinstance(box, (tuple, list)):
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    patch = img.crop((x0, y0, x1, y1))
    return patch.convert("RGB").resize(PATCH_SIZE, Image.LANCZOS)


def occupancy(img: Image.Image, rect) -> float:
    """某个 loc 区域内，牌面像素占多少比例。用来判断"这里有没有牌"。"""
    x0, y0, x1, y1 = rect.to_pixels(*img.size)
    mask = detect.tile_mask(img.crop((x0, y0, x1, y1)))
    return float(mask.mean()) if mask.size else 0.0


# --------------------------------------------------------------------------- #
# 手牌
# --------------------------------------------------------------------------- #
def hand_boxes(img: Image.Image) -> list[tuple[str, Box]]:
    """自家手牌的 13 格 + 摸牌格。没摸牌时只返回 13 个。

    返回 [(名字, Box)]，名字形如 "hand_00" / "hand_13"。
    """
    W, H = img.size
    out: list[tuple[str, Box]] = []

    for i in range(13):
        x0, y0, x1, y1 = layout.SELF_HAND_13.cell(i, 0, 13, 1).to_pixels(W, H)
        out.append((f"hand_{i:02d}", Box(x0, y0, x1, y1)))

    # 摸牌格：可能空着
    dx0, dy0, dx1, dy1 = layout.SELF_DRAWN.to_pixels(W, H)
    if occupancy(img, layout.SELF_DRAWN) >= OCCUPANCY_MIN:
        out.append(("hand_13", Box(dx0, dy0, dx1, dy1)))

    return out


def cut_hand(img: Image.Image) -> list[tuple[str, Image.Image]]:
    """切出自家手牌。返回 [(名字, patch)]。"""
    return [(name, make_patch(img, box)) for name, box in hand_boxes(img)]


# --------------------------------------------------------------------------- #
# 牌河
# --------------------------------------------------------------------------- #
RIVER_ROIS = {
    "self": "SELF_RIVER_ROI",
    "top": "TOP_RIVER_ROI",
    "left": "LEFT_RIVER_ROI",
    "right": "RIGHT_RIVER_ROI",
}

#: 有些牌河的"行"在画面上是倒着的：牌从玩家手边开始摆，
#: 自家的手边在屏幕下方，所以最先打出的那一行 = 屏幕最下面。
#: True 表示要把 group_rows 给出的"从上到下"反过来。
RIVER_ROWS_REVERSED = {"self": True, "top": False, "left": False, "right": False}


def cut_river(img: Image.Image, which: str) -> list[list[tuple[str, Image.Image]]]:
    """切一条牌河，按行返回。which 取 self / top / left / right。

    返回 [[(名字, patch), ...], ...]，外层是行，内层是行内从左到右。
    """
    roi = getattr(layout, RIVER_ROIS[which])
    rows, _ = detect.find_river(img, roi)
    if RIVER_ROWS_REVERSED.get(which):
        rows = rows[::-1]        # 让第 0 行 = 最先打出的那一行

    out: list[list[tuple[str, Image.Image]]] = []
    for r, row in enumerate(rows):
        line: list[tuple[str, Image.Image]] = []
        for c, box in enumerate(row):
            patch = make_patch(img, box)
            # 立直宣言牌是横过来打的，旋转回来再存（否则认牌会认错）
            if box.aspect > 1.1:
                patch = patch.rotate(90, expand=True).resize(PATCH_SIZE, Image.LANCZOS)
            line.append((f"river_{which}_r{r}_{c:02d}", patch))
        out.append(line)
    return out


def cut_all_rivers(img: Image.Image) -> dict[str, list[list[tuple[str, Image.Image]]]]:
    return {w: cut_river(img, w) for w in RIVER_ROIS}


# --------------------------------------------------------------------------- #
# 认牌（L07b）
# --------------------------------------------------------------------------- #
#: material/ 里的数字字牌命名 → mjai 字母记法。
#: 注意这套素材按中文顺序：5z=中、6z=發、7z=白。
#: mjai 的字牌是：P=白、F=發、C=中。
Z_TO_MJAI = {"1z": "E", "2z": "S", "3z": "W", "4z": "N", "5z": "C", "6z": "F", "7z": "P"}


def normalize_label(name: str) -> str:
    """把模板文件名统一成 mjai 的标签。"""
    return Z_TO_MJAI.get(name, name)


@dataclass
class Template:
    label: str
    image: Image.Image
    _arr: object = None
    _spec: object = None

    def array(self):
        import numpy as np

        if self._arr is None:
            self._arr = _prep(self.image)
        return self._arr

    def spec(self):
        if self._spec is None:
            self._spec = _spec_of(self.array())
        return self._spec


#: 赤五和普通五的对应关系，用于"红不红"的最后判定。
RED_PAIRS = {"5m": "5mr", "5p": "5pr", "5s": "5sr"}


def _prep(img: Image.Image):
    """把图变成"去均值的 RGB 数组"，作为匹配信号。

    保留颜色很重要：赤五和普通五只差颜色，灰度化就分不开了。
    """
    import numpy as np

    a = np.asarray(img.convert("RGB").resize(PATCH_SIZE, Image.LANCZOS), dtype=np.float64)
    return a - a.mean(axis=(0, 1), keepdims=True)


def _spec_of(a):
    """预先算好 FFT 频谱，匹配时可以复用。"""
    import numpy as np

    h, w, _ = a.shape
    return np.stack([np.fft.rfft2(a[:, :, c], s=(2 * h, 2 * w)) for c in range(3)])


def _ncc_max_shift(pa, sa, pb, sb) -> float:
    """两张图在**任意平移**下的最大归一化互相关。

    为什么必须容错平移：素材里的牌带一圈黑边、内容占比也不同，
    缩放到统一尺寸后，图案在框里的位置会差几像素到十几像素。
    不做平移搜索的话，正确模板的分数会掉到 0.1（实测 9s 就是这种情况）。

    用 FFT 一次算出所有平移位置，O(N log N)，比逐像素扫快两个数量级。
    """
    import numpy as np

    h, w, _ = pa.shape
    acc = None
    for c in range(3):
        corr = np.fft.irfft2(np.conj(sa[c]) * sb[c], s=(2 * h, 2 * w))
        acc = corr if acc is None else acc + corr
    denom = float(np.linalg.norm(pa) * np.linalg.norm(pb))
    return float(acc.max() / denom) if denom > 1e-9 else 0.0


def _redness(img: Image.Image) -> float:
    """红色像素的平均强度，用来区分赤五和普通五。"""
    import numpy as np

    a = np.asarray(img.convert("RGB").resize(PATCH_SIZE, Image.LANCZOS), dtype=np.float64)
    red = np.clip(a[:, :, 0] - np.maximum(a[:, :, 1], a[:, :, 2]), 0, None)
    return float(red.mean())


def classify(patch: Image.Image, templates: list[Template], topk: int = 3):
    """返回最像的 topk 个 (标签, 分数)，分数越高越像。

    同一类有多张模板时取最高分。赤五 / 普通五 用红色强度做最后裁决。
    """
    if not templates:
        return []
    pa = _prep(patch)
    sa = _spec_of(pa)

    best: dict[str, float] = {}
    for t in templates:
        s = _ncc_max_shift(pa, sa, t.array(), t.spec())
        if s > best.get(t.label, -2.0):
            best[t.label] = s

    # 赤五裁决：如果 5x 和 5xr 挤在前两名，比谁的红更多
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    red = _redness(patch)
    for normal, redlab in RED_PAIRS.items():
        if normal in best and redlab in best:
            d_normal = abs(red - _redness(next(t.image for t in templates if t.label == normal)))
            d_red = abs(red - _redness(next(t.image for t in templates if t.label == redlab)))
            winner, loser = (redlab, normal) if d_red < d_normal else (normal, redlab)
            if best[winner] > best[loser] - 0.25:      # 只在两者本来就接近时才改判
                best[winner] = max(best[winner], best[loser]) + 0.02
            ranked = sorted(best.items(), key=lambda kv: -kv[1])

    return ranked[:topk]


def load_templates(dir_path: str | Path | None = None) -> list[Template]:
    """从目录读模板。文件名就是标签，比如 1m.png / 5pr.png / 1z.png。

    同一类可以有多张样本，用双下划线加序号：1m__0.png / 1m__1.png。
    加载时会把 "__n" 去掉，都归到 "1m"。
    字牌的 1z..7z 会被统一映射成 E S W N C F P。
    """
    d = Path(dir_path) if dir_path else ROOT / "templates"
    if not d.exists():
        return []
    out: list[Template] = []
    for p in sorted(d.glob("*.png")):
        label = normalize_label(p.stem.split("__")[0])
        img = Image.open(p).convert("RGB")
        if img.size != PATCH_SIZE:
            img = img.resize(PATCH_SIZE, Image.LANCZOS)
        out.append(Template(label, img))
    return out


def read_hand(img: Image.Image, templates: list[Template] | None = None) -> list[str]:
    """读自家手牌，返回牌名列表。没加载到模板时返回 "?" 占位。"""
    if templates is None:
        templates = load_templates()
    patches = cut_hand(img)
    if not templates:
        return ["?"] * len(patches)
    out = []
    for _name, patch in patches:
        ranked = classify(patch, templates, topk=1)
        out.append(ranked[0][0] if ranked else "?")
    return out


def read_river(img: Image.Image, which: str, templates: list[Template] | None = None):
    """读一条牌河，按行返回标签。"""
    if templates is None:
        templates = load_templates()
    rows = cut_river(img, which)
    return [[(classify(p, templates, topk=1) or [("?", 0.0)])[0][0] for _n, p in row] for row in rows]


# --------------------------------------------------------------------------- #
# 存图 + 对照表（肉眼验收用）
# --------------------------------------------------------------------------- #
def save_patches(img: Image.Image, out_dir: str | Path) -> int:
    """把所有切出来的牌存到目录里。返回存了几张。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0

    for name, patch in cut_hand(img):
        patch.save(out / f"{name}.png")
        n += 1

    for which, rows in cut_all_rivers(img).items():
        for row in rows:
            for name, patch in row:
                patch.save(out / f"{name}.png")
                n += 1
    return n


def contact_sheet(items: list[tuple[str, Image.Image]], path, cols: int = 14, scale: int = 2):
    """把若干 patch 拼成一张带名字的对照表，方便一眼看完。"""
    if not items:
        return None
    pw, ph = PATCH_SIZE
    cw, ch = pw * scale, ph * scale
    pad, label_h = 4, 14
    rows = (len(items) + cols - 1) // cols
    W = cols * (cw + pad) + pad
    H = rows * (ch + pad + label_h) + pad
    sheet = Image.new("RGB", (W, H), (24, 24, 28))
    pen = ImageDraw.Draw(sheet)

    for i, (name, patch) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (cw + pad)
        y = pad + r * (ch + pad + label_h)
        sheet.paste(patch.resize((cw, ch), Image.LANCZOS), (x, y))
        short = "_".join(name.split("_")[-2:]) if name.startswith("river") else name.split("_")[-1]
        pen.text((x, y + ch + 1), short, fill=(200, 200, 200))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #
def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="切牌（L07a）")
    ap.add_argument("--img", required=True, help="截图路径")
    ap.add_argument("--out", default=str(ROOT / "out" / "patches"), help="patch 输出目录")
    ap.add_argument("--sheet", action="store_true", help="额外拼一张对照表")
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB")
    print(f"图像 {img.size}")

    n = save_patches(img, args.out)
    print(f"存了 {n} 张 patch → {args.out}")

    hand = cut_hand(img)
    print(f"手牌: {len(hand)} 张")
    for which, rows in cut_all_rivers(img).items():
        print(f"牌河 {which:5s}: " + " ".join(f"{len(r)}" for r in rows) + f"  共 {sum(len(r) for r in rows)} 张")

    if args.sheet:
        p1 = contact_sheet(hand, ROOT / "out" / "sheet_hand.png", cols=14)
        print(f"手牌对照表 → {p1}")
        for which, rows in cut_all_rivers(img).items():
            flat = [it for row in rows for it in row]
            p = contact_sheet(flat, ROOT / "out" / f"sheet_river_{which}.png", cols=6)
            print(f"牌河 {which} 对照表 → {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
