"""tile_cls.py —— 37 类牌面小 CNN（训练与推理定义）。

输入 64×64 RGB，输出 37 类牌名（含 5mr/5pr/5sr）。
没有 PyTorch 时本模块仍可导入，只有调用训练/推理函数才报错。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = (64, 64)

#: 37 类，顺序固定。赤五排在各花色之后。
LABELS = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + ["5mr", "5pr", "5sr", "E", "S", "W", "N", "P", "F", "C"]
)


def _torch():
    import torch
    return torch


def build_model():
    torch = _torch()
    from torch import nn

    class TileCNN(nn.Module):
        def __init__(self, n_classes: int = len(LABELS)):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.head(self.features(x))

    return TileCNN()


def to_tensor(img: Image.Image):
    torch = _torch()
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    a = np.asarray(rgb.resize(INPUT_SIZE, Image.LANCZOS),
                   dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.25
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)


def predict(img: Image.Image, model, labels=None, topk: int = 3,
            device: str = "cpu"):
    torch = _torch()
    labels = list(labels or LABELS)
    x = to_tensor(img).to(device)
    if model.training:
        model.eval()
    if next(model.parameters()).device != torch.device(device):
        model.to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    idx = np.argsort(-probs)[:topk]
    return [(labels[int(i)], float(probs[int(i)])) for i in idx]


def load_model(path: str | Path):
    torch = _torch()
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_model()
    model.load_state_dict(ckpt["state_dict"])
    # 输入是 HWC 转来的视图；让 CPU 卷积和池化沿用相同内存布局。
    model.eval().to(memory_format=torch.channels_last)
    return model, ckpt.get("labels", LABELS), ckpt.get("input_size", INPUT_SIZE)
