"""牌面分类器的统一入口：模型存在时走 CNN，否则回退模板匹配。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..paths import ASSETS_TILES, MODELS_DIR
from . import tile_cls, tiles


@dataclass
class TileClassifier:
    model: object = None
    labels: tuple[str, ...] = tuple(tile_cls.LABELS)
    templates: list[tiles.Template] | None = None
    topk: int = 3
    kind: str = "templates"
    model_path: Path | None = None

    def classify_many(self, crops, topk: int | None = None):
        """同一画面中需要重读的牌一起推理，保留原顺序和分数。"""
        if self.model is None or len(crops) < 2:
            return [self(im, topk) for im in crops]
        import torch
        import numpy as np

        k = int(topk or self.topk)
        with torch.inference_mode():
            batch = torch.cat([tile_cls.to_tensor(im) for im in crops])
            probs = self.model(batch).softmax(dim=1).numpy()
        return [[(self.labels[int(i)], float(row[i])) for i in np.argsort(-row)[:k]]
                for row in probs]

    def __call__(self, img: Image.Image, topk: int | None = None) -> list[tuple[str, float]]:
        k = int(topk or self.topk)
        if self.model is not None:
            return tile_cls.predict(img, self.model, self.labels, topk=k)
        return tiles.classify(img, self.templates or [], topk=k)


def load_classifier(model_path: str | Path | None = None, *,
                    templates_only: bool = False,
                    topk: int = 3) -> TileClassifier:
    """加载默认 ``models/tile_cls.pt``；没有模型时使用 assets 模板。"""
    path = Path(model_path) if model_path else MODELS_DIR / "tile_cls.pt"
    if model_path is not None and not path.is_absolute():
        path = Path.cwd() / path
    if not templates_only and path.exists():
        model, labels, _size = tile_cls.load_model(path)
        return TileClassifier(model=model, labels=tuple(labels), topk=topk,
                              kind="cnn", model_path=path)
    return TileClassifier(templates=tiles.load_templates(ASSETS_TILES),
                          topk=topk, kind="templates")
