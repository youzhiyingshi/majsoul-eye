"""给切图管线做性能剖析：每个阶段耗时多少、瓶颈在哪。"""

from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import extract as E  # noqa: E402

img_name = sys.argv[1] if len(sys.argv) > 1 else "out/shot14.png"
img = Image.open(ROOT / img_name).convert("RGB")
out = ROOT / "out" / "_prof"
out.mkdir(parents=True, exist_ok=True)

print(f"图像 {img.size}  ({img_name})\n")

# ---- 分阶段计时 ----------------------------------------------------------- #
t0 = time.perf_counter()
res = E.extract_hand(img, out)
t_hand = (time.perf_counter() - t0) * 1000

t_rivers, t_melds = 0.0, 0.0
seat_times = {}
for seat in E.SEATS:
    t = time.perf_counter()
    E.extract_river(img, seat, out)
    dt = (time.perf_counter() - t) * 1000
    t_rivers += dt
    seat_times[f"river_{seat}"] = dt

for seat in E.SEATS:
    if seat == "self":
        continue
    t = time.perf_counter()
    E.extract_melds(img, seat, out)
    dt = (time.perf_counter() - t) * 1000
    t_melds += dt
    seat_times[f"meld_{seat}"] = dt

t = time.perf_counter()
E.extract_dora(img, out)
t_dora = (time.perf_counter() - t) * 1000

t = time.perf_counter()
E.extract_info(img, out)
t_info = (time.perf_counter() - t) * 1000

total = t_hand + t_rivers + t_melds + t_dora + t_info
print("=== 分阶段耗时 ===")
print(f"  手牌 + 自家副露   {t_hand:7.0f} ms")
print(f"  四家牌河          {t_rivers:7.0f} ms")
for k, v in seat_times.items():
    if "river" in k:
        print(f"      {k:14s} {v:6.0f} ms")
print(f"  三家副露          {t_melds:7.0f} ms")
for k, v in seat_times.items():
    if "meld" in k:
        print(f"      {k:14s} {v:6.0f} ms")
print(f"  宝牌              {t_dora:7.0f} ms")
print(f"  场况              {t_info:7.0f} ms")
print(f"  ---- 合计         {total:7.0f} ms")

# ---- 整体跑几次取平均 ----------------------------------------------------- #
times = []
for _ in range(3):
    t = time.perf_counter()
    E.extract_all(img, out)
    times.append((time.perf_counter() - t) * 1000)
print(f"\n=== extract_all 整体 ===")
print(f"  三次: {' / '.join(f'{v:.0f}' for v in times)} ms")
print(f"  平均: {sum(times)/len(times):.0f} ms")

# ---- 函数级剖析 ----------------------------------------------------------- #
pr = cProfile.Profile()
pr.enable()
E.extract_all(img, out)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(14)
print("\n=== 累计耗时 top（cProfile）===")
for line in s.getvalue().splitlines():
    if line.strip().startswith("ncalls") or "extract" in line or "detect" in line \
       or "label_components" in line or "quad_mask" in line or "tile_mask" in line \
       or "open4" in line or "erode" in line or "dilate" in line or "crop" in line:
        print("  " + line.strip())
