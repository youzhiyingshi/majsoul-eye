"""L01 参考答案（**先自己写，卡住再看**）。

对照要点：
  1. grab() 只做一件事：抓全屏、转 RGB、返回
  2. grab_rect() 的 box 是 (left, top, right, bottom)，宽度 = right - left
  3. 没有多余的抽象，没有类，没有配置文件 —— 第一课就该这么小
"""

from __future__ import annotations

import time

from PIL import Image, ImageGrab


def grab() -> Image.Image:
    """抓全屏，返回 RGB 图。"""
    # all_screens=False：只抓主显示器。多显示器要 True，但那样坐标原点会变，
    # 我们后面只用主屏，所以保持 False。
    return ImageGrab.grab(all_screens=False).convert("RGB")


def grab_rect(box: tuple[int, int, int, int]) -> Image.Image:
    """抓屏幕的一块。box = (left, top, right, bottom)，单位像素。"""
    left, top, right, bottom = box
    return ImageGrab.grab(bbox=(left, top, right, bottom)).convert("RGB")


def time_grab(n: int = 30) -> float:
    """抓 n 帧，返回平均毫秒数。"""
    t0 = time.perf_counter()
    for _ in range(n):
        grab()
    return (time.perf_counter() - t0) * 1000 / n


if __name__ == "__main__":
    img = grab()
    print(f"全屏 {img.size} mode={img.mode}")
    img.save("out/demo_full.png")
    print(f"平均 {time_grab():.1f} ms/帧")
