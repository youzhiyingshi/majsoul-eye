"""scripts/train_tile_cnn.py —— 用牌面素材生成合成训练集并训练 37 类小 CNN。

用法：
    python scripts/train_tile_cnn.py --samples 250 --epochs 15
    python scripts/train_tile_cnn.py --samples 400 --epochs 25 --out models/tile_cls.pt
"""

from __future__ import annotations

import argparse
import io
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.vision import tile_cls, tiles  # noqa: E402


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _background(rng: random.Random) -> Image.Image:
    # 雀魂牌河背景主要是蓝、暗蓝灰，偶尔带木色/高光。
    base = rng.choice([
        (45, 78, 124), (50, 86, 132), (62, 92, 136),
        (52, 70, 88), (64, 66, 70), (30, 32, 38),
        (92, 70, 45), (120, 96, 66),
    ])
    jitter = [rng.randint(-12, 12) for _ in range(3)]
    color = tuple(max(0, min(255, c + j)) for c, j in zip(base, jitter))
    img = Image.new("RGB", tile_cls.INPUT_SIZE, color)
    a = np.asarray(img).astype(np.int16)
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, 5, a.shape)
    a = np.clip(a + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def _with_base(tile: Image.Image, rng: random.Random) -> Image.Image:
    """给素材牌加一小段灰色/红色牌脚，模拟截图里看到的 3D 牌底。"""
    if rng.random() > 0.75:
        return tile
    extra = rng.randint(2, 9)
    out = Image.new("RGB", (tile.width, tile.height + extra), (0, 0, 0))
    out.paste(tile, (0, 0))
    base = rng.choice([(110, 105, 100), (140, 120, 110), (150, 65, 65),
                       (90, 88, 86), (170, 140, 120)])
    strip = Image.new("RGB", (tile.width, extra), base)
    out.paste(strip, (0, tile.height))
    return out


def _decorate(img: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.85:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.72, 1.25))
    if rng.random() < 0.85:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.72, 1.25))
    if rng.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.55:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.25)))
    if rng.random() < 0.35:
        # 轻微压缩失真。
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(45, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.5:
        sigma = rng.uniform(1.0, 8.0)
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        a = np.clip(a + rng_np.normal(0, sigma, a.shape), 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def make_sample(tile: Image.Image, rng: random.Random) -> Image.Image:
    W, H = tile_cls.INPUT_SIZE
    canvas = _background(rng)

    # 真实槽位裁剪里牌通常占大部分，但位置/大小有少量变化。
    tw = rng.randint(int(W * 0.62), int(W * 0.98))
    th = rng.randint(int(H * 0.70), int(H * 1.08))
    timg = _with_base(tile, rng).resize((tw, th), Image.LANCZOS)
    ang = rng.uniform(-8.0, 8.0)
    timg = timg.rotate(ang, resample=Image.BICUBIC, expand=True,
                       fillcolor=None)
    # rotate(expand=True) 的背景会是黑色；贴到 canvas 前把纯黑边缘裁掉，
    # 避免把黑边当成牌的一部分。
    if ang:
        alpha = Image.new("L", timg.size, 255)
        alpha = alpha.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=0)
        bbox = alpha.getbbox()
        if bbox:
            timg = timg.crop(bbox)

    x = int((W - timg.width) / 2 + rng.randint(-5, 5))
    y = int((H - timg.height) / 2 + rng.randint(-4, 4))
    canvas.paste(timg, (x, y))

    # 随机裁掉一条边，模拟槽位框稍微偏了一点/邻牌遮挡。
    if rng.random() < 0.25:
        side = rng.choice(["l", "r", "t", "b"])
        cut = rng.randint(2, 7)
        fill = canvas.getpixel((rng.randrange(W), rng.randrange(H)))
        if side == "l":
            canvas.paste(fill, (0, 0, cut, H))
        elif side == "r":
            canvas.paste(fill, (W - cut, 0, W, H))
        elif side == "t":
            canvas.paste(fill, (0, 0, W, cut))
        else:
            canvas.paste(fill, (0, H - cut, W, H))

    return _decorate(canvas, rng)


def build_dataset(templates: list[tiles.Template], samples_per_class: int,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    by_label = {}
    for t in templates:
        by_label.setdefault(t.label, []).append(t.image)
    missing = [l for l in tile_cls.LABELS if l not in by_label]
    if missing:
        raise RuntimeError(f"素材缺少牌类：{missing}")

    n = len(tile_cls.LABELS) * samples_per_class
    X = np.zeros((n, tile_cls.INPUT_SIZE[1], tile_cls.INPUT_SIZE[0], 3), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    rng = _rng(seed)
    i = 0
    for ci, label in enumerate(tile_cls.LABELS):
        for _ in range(samples_per_class):
            tile = rng.choice(by_label[label])
            X[i] = np.asarray(make_sample(tile, rng), dtype=np.uint8)
            y[i] = ci
            i += 1
    return X, y


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=250, help="每类合成样本数")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default=str(REPO / "models" / "tile_cls.pt"))
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    templates = tiles.load_templates(REPO / "assets" / "tiles")
    print(f"素材 {len(templates)} 张，{len(tile_cls.LABELS)} 类；生成每类 {args.samples} 张…")
    X, y = build_dataset(templates, args.samples, args.seed)

    # 每类留 10% 做验证，固定划分。
    n_val = max(1, args.samples // 10)
    val_mask = np.zeros(len(y), dtype=bool)
    for ci in range(len(tile_cls.LABELS)):
        idx = np.where(y == ci)[0]
        val_mask[idx[-n_val:]] = True
    Xtr, ytr = X[~val_mask], y[~val_mask]
    Xva, yva = X[val_mask], y[val_mask]

    def to_tensor(a):
        t = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
        return (t - 0.5) / 0.25

    tr_ds = TensorDataset(to_tensor(Xtr), torch.from_numpy(ytr))
    va_ds = TensorDataset(to_tensor(Xva), torch.from_numpy(yva))
    tr_ld = DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=0)
    va_ld = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = tile_cls.build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in va_ld:
                xb, yb = xb.to(device), yb.to(device)
                correct += int((model(xb).argmax(1) == yb).sum())
        acc = correct / max(1, len(va_ds))
        print(f"epoch {ep:02d}/{args.epochs}  loss={total/len(tr_ds):.4f}  val={acc:.1%}")
        if acc >= best:
            best = acc
            torch.save({
                "state_dict": model.state_dict(),
                "labels": tile_cls.LABELS,
                "input_size": tile_cls.INPUT_SIZE,
                "val_acc": acc,
                "epoch": ep,
            }, out)
    print(f"[ok] best val={best:.1%} → {out}")
    print(f"    设备={device}  训练集={len(tr_ds)}  验证集={len(va_ds)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
