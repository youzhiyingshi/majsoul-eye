"""分析视频：找出画面里哪些区域在动（手牌区会在摸牌/出牌时动）。"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
d = ROOT / "out" / "vid"
files = sorted(d.glob("f_*.jpg"))
print(f"{len(files)} 帧")

small = (480, 270)
acc = None
acc2 = None
prev = None
change_frames = []

for i, f in enumerate(files):
    im = Image.open(f).convert("L").resize(small, Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    acc = a if acc is None else acc + a
    acc2 = a * a if acc2 is None else acc2 + a * a
    if prev is not None:
        change_frames.append(float(np.abs(a - prev).mean()))
    prev = a

n = len(files)
mean = acc / n
var = acc2 / n - mean * mean

# 运动热力图（放大回 1920x1080 方便看）
heat = np.clip(var / (var.max() or 1) * 255, 0, 255).astype(np.uint8)
Image.fromarray(heat).resize((1920, 1080), Image.BILINEAR).save(ROOT / "out" / "vid_motion.png")
print("运动热力图 -> out/vid_motion.png")

# 逐帧变化量，打印峰值位置（出牌的帧）
arr = np.array(change_frames)
thr = arr.mean() + arr.std() * 1.5
peaks = [i + 2 for i, v in enumerate(arr) if v > thr]
print(f"变化量 均值={arr.mean():.2f} 标准差={arr.std():.2f} 阈值={thr:.2f}")
print("显著变化的帧（出牌/摸牌）：", peaks[:40])
