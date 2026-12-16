import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

import extract as E  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
for name in ("shot2", "shot3", "shot4"):
    p = ROOT / "out" / f"{name}.png"
    if not p.exists():
        continue
    img = Image.open(p).convert("RGB")
    print(f"{name}: 牌背采样色 = {E.sample_tileback_color(img)}")
