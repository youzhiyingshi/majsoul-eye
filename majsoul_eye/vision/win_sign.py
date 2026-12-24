"""识别牌桌上的大型“和 / 自摸”宣告，排除手牌上方的小操作按钮。"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from ..paths import REPO_ROOT


@lru_cache(maxsize=1)
def _templates():
    # 取自本项目人机场全局录像的第 9953、5277 帧，只保存字形的低分辨率特征。
    with np.load(REPO_ROOT / "assets" / "win_signs.npz") as data:
        return (("荣和", data["ron"]), ("自摸", data["tsumo"]))


def win_sign(image: Image.Image) -> str | None:
    if image.width < 384 or image.height < 216:
        return None
    thumb = image.resize((384, 216), Image.Resampling.BILINEAR)
    r, g, b = np.asarray(thumb, dtype=np.int16)[:162, :, :3].transpose(2, 0, 1)
    # 宣告有大面积红色底纹。先筛掉普通牌桌，避免逐帧调用文字 OCR。
    red = (r > 125) & (r - g > 58) & (r - b > 36)
    if np.count_nonzero(red) < 1800:
        return None
    glyph = np.clip((r - 170) * 3 + g - 100, 0, 255).astype(np.uint8)
    for name, template in _templates():
        similarity = cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)
        if similarity.max() >= 0.80:
            return name
    return None
