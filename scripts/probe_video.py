"""scripts/probe_video.py —— 用根目录录像回放生成与 probe_opp 同格式的数据。

用途：没有实时窗口时，直接把 1920×1080 的对局录像当成采集源，逐帧生成
zones_*.npz（prof/pext/mask_<side>/wall/river_n/meld），再交给
scripts/opp_wall.py 和 scripts/opp_review_sheets.py 验证。

用法：
    python scripts/probe_video.py --video "雀魂麻將 2026-12-15 02-34-35 - Trim.mp4"
"""
from __future__ import annotations

import argparse
import glob
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
for p in (Path(__file__).resolve().parent, REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import imageio_ffmpeg  # noqa: E402
from majsoul_eye.state import opp_motion as OM  # noqa: E402
from majsoul_eye.vision import extract as extract_mod, layout  # noqa: E402
from probe_opp import (HAND_SEATS, RIVER_ZONES, current_hand_box)  # noqa: E402

WALL_BOX = OM.WALL_BOX
CHUNK = 120


def cream_rgb(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    return (r > 190) & (g > 180) & (b > 150) & ((r - b) < 70)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()
    src = Path(args.video)
    if not src.is_absolute():
        src = REPO / src
    meta = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
    info = next(meta)
    w, h = info["size"]
    fps = float(info.get("fps") or 30.0)
    out = Path(args.out) if args.out else REPO / "probe" / (
        "vid_" + time.strftime("%m%d_%H%M%S"))
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)
    tmp_river = out / "_tmp_river"
    print(f"[ok] {src.name}  {w}x{h}  fps={fps:.3f}")

    rows = {s: OM.QuadRow(s, w, h, scale=1.0) for s in HAND_SEATS}
    river_px = {k: (round(v[0] * w), round(v[1] * h),
                    round(v[2] * w), round(v[3] * h))
                for k, v in RIVER_ZONES.items()}
    # 对手牌河矩形与自家牌河四边形的交集：从对手牌河统计中排除，
    # 否则自家出牌/长牌动画会被误算成对手牌河变化（如 left 17.21）。
    from PIL import ImageDraw as _ID
    river_excl = {}
    for k, (rx, ry, rw, rh) in river_px.items():
        mm = Image.new("L", (max(1, rw), max(1, rh)), 0)
        q = layout.SELF_RIVER_AREA.to_pixels(w, h)
        pts = [(q[0] - rx, q[1] - ry), (q[2] - rx, q[3] - ry),
               (q[4] - rx, q[5] - ry), (q[6] - rx, q[7] - ry)]
        _ID.Draw(mm).polygon(pts, fill=1)
        river_excl[k] = np.asarray(mm, dtype=bool)
    mm = Image.new("L", (w, h), 0)
    q = layout.SELF_RIVER_AREA.to_pixels(w, h)
    _ID.Draw(mm).polygon([(q[0], q[1]), (q[2], q[3]),
                          (q[4], q[5]), (q[6], q[7])], fill=1)
    self_river_full = np.asarray(mm, dtype=bool)

    cur = {k: [] for k in HAND_SEATS}
    cur_ext = {k: [] for k in HAND_SEATS}
    cur_mask = {k: [] for k in HAND_SEATS}
    cur_meld = {k: [] for k in HAND_SEATS}
    cur_rivn = {k: [] for k in HAND_SEATS}
    cur_wall = []
    stamps = []
    chunks = []

    # 逐帧状态
    riv_prev = {}
    riv_stable = {k: 0 for k in HAND_SEATS}
    riv_pending = {k: False for k in HAND_SEATS}
    riv_count = {k: 0 for k in HAND_SEATS}
    river_counts = {k: [] for k in HAND_SEATS}
    last_meld = {k: 0 for k in HAND_SEATS}
    hand_cache = {}
    gprof = {k: [] for k in HAND_SEATS}
    wprof = {k: [] for k in HAND_SEATS}
    n_frames = 0
    next_meld = 0.0
    t_begin = time.perf_counter()

    def flush():
        nonlocal cur, cur_ext, cur_mask, cur_meld, cur_rivn, cur_wall
        if not cur["top"]:
            return
        n = len(cur["top"])
        start = n_frames - n
        z = {
            "t": np.array(stamps[start:n_frames], dtype=np.float64),
            "wall": np.stack(cur_wall),
        }
        for k in HAND_SEATS:
            z[f"prof_{k}"] = np.stack(cur[k])
            z[f"pext_{k}"] = np.stack(cur_ext[k])
            z[f"meld_{k}"] = np.array(cur_meld[k], dtype=np.int16)
            z[f"river_n_{k}"] = np.array(cur_rivn[k], dtype=np.int16)
            if cur_mask[k]:
                z[f"mask_{k}"] = np.stack(cur_mask[k])
        for k in HAND_SEATS:
            z[f"river_{k}"] = np.array(river_counts[k][start:n_frames], dtype=np.int32)
        if n_frames <= CHUNK:
            for k in HAND_SEATS:
                if gprof[k]:
                    z[f"gprof_{k}"] = np.stack(gprof[k])
                if wprof[k]:
                    z[f"wprof_{k}"] = np.stack(wprof[k])
        chunks.append(z)
        cur = {k: [] for k in HAND_SEATS}
        cur_ext = {k: [] for k in HAND_SEATS}
        cur_mask = {k: [] for k in HAND_SEATS}
        cur_meld = {k: [] for k in HAND_SEATS}
        cur_rivn = {k: [] for k in HAND_SEATS}
        cur_wall = []

    f = 0
    for raw in meta:
        f += 1
        if f == 1:  # read_frames 第一条数据就是第一帧
            pass
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        tsec = (f - 1) / fps
        if args.max_seconds and tsec > args.max_seconds:
            break
        stamps.append(tsec)

        # 余数签名
        cur_wall.append(OM.wall_signature(rgb, bgra=False))
        # 牌河米白像素数 + 差分稳定→ extract_river
        pil = Image.fromarray(rgb)
        for k, (x, y, ww, hh) in river_px.items():
            sub = rgb[y:y + hh, x:x + ww]
            cnt = int((cream_rgb(sub[::2, ::2]) & ~river_excl[k][::2, ::2]).sum())
            river_counts[k].append(cnt)
            subc = sub.copy()
            subc[river_excl[k]] = 0
            g = subc[::4, ::4, :3].mean(axis=2).astype(np.int16)
            prev = riv_prev.get(k)
            if prev is not None and float(np.abs(g - prev).mean()) > 3.0:
                riv_stable[k] = 0
                riv_pending[k] = True
            else:
                riv_stable[k] += 1
            riv_prev[k] = g
            if riv_pending[k] and riv_stable[k] >= 2:
                riv_pending[k] = False
                try:
                    arr_rgb = rgb.copy()
                    arr_rgb[self_river_full] = 0
                    ps = extract_mod.extract_river(
                        Image.fromarray(arr_rgb), k, tmp_river)
                    riv_count[k] = len(ps)
                except Exception as exc:
                    print("  ! river", exc)
        for k in HAND_SEATS:
            cur_rivn[k].append(int(riv_count[k]))

        # 手牌曲线 + 2D mask（上下家）
        for k in HAND_SEATS:
            prof, _th, ext = rows[k].profile_row(rgb, bgra=False, want_extent=True)
            cur[k].append(prof)
            cur_ext[k].append(ext)
            hand_cache[k] = (prof, ext)
            if k in ("left", "right"):
                cur_mask[k].append(rows[k].mask_strip(rgb, bgra=False, scale=0.5))
            if n_frames < 40:
                gprof[k].append(rows[k].gray_profile(rgb, bgra=False))
                wprof[k].append(rows[k].white_profile(rgb, bgra=False))

        # 副露区 0.5Hz：静态最大副露区 − 当前手牌区
        if tsec >= next_meld:
            next_meld = tsec + 2.0
            for k in HAND_SEATS:
                hb = None
                cached = hand_cache.get(k)
                if cached is not None and cached[1] is not None:
                    hb = current_hand_box(cached[1], rows[k], w, h)
                try:
                    ps = extract_mod.extract_melds(
                        pil, k, None,
                        hand_boxes=[hb] if hb is not None else None,
                        save=False)
                    n = len(ps)
                    if n <= 16:
                        last_meld[k] = n
                except Exception as exc:
                    print("  ! meld", exc)
        for k in HAND_SEATS:
            cur_meld[k].append(last_meld[k])

        n_frames += 1
        if n_frames % CHUNK == 0:
            flush()
            print(f"  {tsec:6.1f}s  {n_frames} 帧")
    flush()
    try:
        meta.close()
    except Exception:
        pass

    for i, z in enumerate(chunks):
        np.savez_compressed(out / f"zones_{i:03d}.npz", **z)
    print(f"[ok] {n_frames} 帧, {len(chunks)} chunks -> {out}")
    print(f"[ok] 用时 {time.perf_counter() - t_begin:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
