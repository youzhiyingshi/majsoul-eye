"""burst.py —— 连拍工具：抓 N 秒的帧序列，用来研究出牌动画。

用途：手切 / 摸切的差别在**动画过程**里，静态截图看不出来。
先连拍一段对手出牌，再逐帧看手牌区有没有"N+1 张、最右多一张"的瞬间。

用法
----
    python tools/burst.py                 # 抓 3 秒，约 30fps
    python tools/burst.py --sec 5 --fps 60
    python tools/burst.py --crop hand     # 只存底部手牌区，文件小、看得清

产出
----
    out/burst/frame_000.png …
    out/burst/sheet.png                  缩略图总览（每帧一行）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import layout  # noqa: E402
import screenshot  # noqa: E402
import winfind  # noqa: E402

#: 连拍时优先裁的区域。"full" 表示整屏
CROPS = {
    "full": None,
    "hand": ("SELF_BOTTOM_ROI",),
    "left": ("LEFT_MELD_AREA",),
    "right": ("RIGHT_MELD_AREA",),
    "top": ("TOP_MELD_AREA",),
}


def grab() -> Image.Image | None:
    win = winfind.find_majsoul()
    if win is None:
        return None
    img = screenshot.grab_rect(win.bbox).convert("RGB")
    lo, hi = img.resize((64, 36)).getextrema()[0][:2]
    return None if hi < 25 else img


def main() -> int:
    ap = argparse.ArgumentParser(description="连拍帧序列，用于研究动画")
    ap.add_argument("--sec", type=float, default=3.0, help="连拍时长（秒）")
    ap.add_argument("--fps", type=float, default=30.0, help="目标帧率")
    ap.add_argument("--crop", default="full", choices=list(CROPS), help="只存某个区域")
    ap.add_argument("--out", default=str(ROOT / "out" / "burst"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        for f in out.glob("*.png"):
            f.unlink()
    out.mkdir(parents=True, exist_ok=True)

    interval = 1.0 / args.fps
    frames: list[Path] = []
    t_end = time.perf_counter() + args.sec
    n = 0
    next_t = time.perf_counter()

    print(f"连拍 {args.sec}s @ {args.fps}fps，区域={args.crop} → {out}")
    print("（开始后请让对手出牌）")
    while time.perf_counter() < t_end:
        img = grab()
        if img is None:
            print("[错误] 没截到雀魂画面（游戏没开 / 被遮挡）")
            return 1
        if args.crop != "full":
            # 手牌区在 extract 里，其余在 layout 里
            import extract as _E

            name = CROPS[args.crop][0]
            area = getattr(layout, name, None) or getattr(_E, name)
            bbox, _ = _E._area_box(img, area)
            x0, y0, x1, y1 = bbox.to_pixels(*img.size)
            img = img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))
        p = out / f"frame_{n:03d}.png"
        img.save(p)
        frames.append(p)
        n += 1
        next_t += interval
        sleep = next_t - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)

    print(f"抓到 {len(frames)} 帧，实际帧率 {len(frames) / args.sec:.1f} fps")

    # 缩略图总览
    if frames:
        thumbs = [Image.open(f) for f in frames]
        tw = 480
        th = max(1, int(thumbs[0].height * tw / thumbs[0].width))
        cols = 3
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tw + 4) + 4, rows * (th + 16) + 4), (20, 20, 24))
        pen = ImageDraw.Draw(sheet)
        for i, im in enumerate(thumbs):
            r, c = divmod(i, cols)
            x, y = 4 + c * (tw + 4), 4 + r * (th + 16)
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y))
            pen.text((x, y + th + 2), frames[i].stem, fill=(200, 200, 200))
        sp = out / "sheet.png"
        sheet.save(sp)
        print(f"总览 -> {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
