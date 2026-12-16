"""run.py —— 一条命令跑完：取图 → 切图 → 出预览。

用法
----
    python run.py                     从雀魂窗口截一张，切图，出预览
    python run.py --img 图片.png       用已有图片（截图/回放都行）
    python run.py --shot              只截图存到 extract/shot.png，不切
    python run.py --keep              保留上一轮输出（默认先清空）
    python run.py --out extract/x     换个输出目录

产出（默认全部落在项目根的 extract/ 下，**每次运行先清空**）
------------------------------------------------------------
    extract/
    ├── shot.png                      本次用的原图
    ├── hand/
    │   ├── concealed/00.png …        手牌
    │   ├── drawn.png                 摸到的（没摸牌时不存在）
    │   └── melds/00.png …            自家副露
    ├── rivers/self|top|left|right/   牌河，按出牌顺序 01.png 起
    ├── melds/top|left|right/         别家副露
    ├── dora/                         宝牌指示牌
    ├── info/                         分数、场次、本场、立直棒、自风
    ├── preview/ex_*.png              对照图
    └── manifest.json                 每张图的坐标/尺寸/备注
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from majsoul_eye.capture import screenshot, winfind  # noqa: E402
from majsoul_eye.vision import extract  # noqa: E402

#: 默认输出目录：项目根下的 extract/
DEFAULT_OUT = ROOT / "extract"


def wipe(path: Path) -> None:
    """清空输出目录（只删内容，不删目录本身）。

    安全底线：只允许清项目目录**里面**的子目录。
    参数写错（比如 --out . 或 --out D:\）时直接跳过，不会把源码或磁盘删了。
    """
    path = path.resolve()
    if path == ROOT.resolve() or ROOT.resolve() not in path.parents:
        print(f"[跳过清理] {path} 不在项目目录里，不清")
        return
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    print(f"        已清空上一轮输出: {path}")


def grab_live() -> Image.Image | None:
    """从雀魂窗口截一张。窗口找不到 / 被遮住（全黑）就返回 None。"""
    win = winfind.find_majsoul()
    if win is None:
        return None
    img = screenshot.grab_rect(win.bbox).convert("RGB")
    # BitBlt 截不到被遮挡的窗口，会得到一张近乎全黑的图
    small = img.resize((64, 36))
    lo, hi = small.getextrema()[0][0], small.getextrema()[0][1]
    if hi < 25:
        return None
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="取图 → 切图 → 出预览")
    ap.add_argument("--img", help="用已有图片；不给就从雀魂窗口现截")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录（默认 项目根/extract）")
    ap.add_argument("--shot", action="store_true", help="只截图，不切图")
    ap.add_argument("--keep", action="store_true", help="保留上一轮输出（默认先清空）")
    # 支持直接把图片拖到 run.bat 上：python run.py 图片路径
    argv = sys.argv[1:]
    if argv and not argv[0].startswith("-"):
        argv = ["--img", argv[0]] + argv[1:]
    args = ap.parse_args(argv)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    # ---- 1. 取图（先读图再清目录：万一 --img 指向的图就在输出目录里，
    #        顺序反了会把输入删掉）------------------------------------------- #
    if args.img:
        src = Path(args.img)
        if not src.is_absolute():
            src = (Path.cwd() / src) if (Path.cwd() / src).exists() else (ROOT / src)
        if not src.exists():
            print(f"[错误] 找不到图片：{src}")
            return 1
        img = Image.open(src).convert("RGB")
        label = src.name
    else:
        img = grab_live()
        if img is None:
            print("[错误] 没截到雀魂画面。两种可能：")
            print("       1) 游戏没开，或窗口标题不是「雀魂麻將」")
            print("       2) 游戏被别的窗口挡住了（BitBlt 截不到被遮挡的窗口）")
            print("       → 把雀魂切到前台再跑，或者用 --img 指定一张已有截图")
            return 1
        label = "雀魂实时截图"

    if img.size != (1920, 1080):
        print(f"[警告] 图像是 {img.size}，本项目的坐标是按 1920x1080 量的，"
              f"分辨率不同的话区域会偏。")

    # 图已经在内存里了，现在才清目录
    out.mkdir(parents=True, exist_ok=True)
    if not args.keep:
        wipe(out)

    shot = out / "shot.png"
    img.save(shot)
    print(f"[1/3] 取图  {label}  {img.size}  -> {shot.relative_to(ROOT)}")

    if args.shot:
        return 0

    # ---- 2. 切图 -------------------------------------------------------- #
    t0 = time.perf_counter()
    res = extract.extract_all(img, out)
    dt = (time.perf_counter() - t0) * 1000
    print(f"[2/3] 切图  用时 {dt:.0f} ms")
    total = 0
    for key, pieces in res.items():
        total += len(pieces)
        print(f"        {key:14s} {len(pieces):2d} 张")
    if total == 0:
        print()
        print("[警告] 一张牌都没找到 —— 截到的应该不是对局画面。")
        print("       请在大厅进入一局牌（能看到自己的手牌和牌河）之后再截。")
        return 2

    # ---- 3. 预览 -------------------------------------------------------- #
    sys.path.insert(0, str(HERE))
    import preview_extract

    made = preview_extract.main(out, out / "preview")
    print(f"[3/3] 预览  {len(made)} 张 -> {out.relative_to(ROOT)}/preview/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
