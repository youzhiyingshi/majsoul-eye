"""scripts/opp_review_sheets.py —— 把事件判定整理成 4 张核对长图。

每类事件一个 PNG：
    draw.png        判定为摸牌的事件（含未归属的 ?）
    tedashi.png     判定为手切的打牌
    tsumogiri.png   判定为摸切的打牌
    meld.png        判定为副露的事件

本录像没有逐帧整窗截图，图里的“画面”是用 probe 保存的 pext 手牌曲线
还原的手牌区示意条（每一条是事件前后若干帧）。它足以检查：
    · 摸牌位（连块左侧独立段）什么时候出现 / 消失
    · 手牌连块什么时候向摸牌端变长、什么时候远端缩一格
    · 手牌区（u 范围）是否只向内收缩
如果录像时加了 --frames 1，还可以另外用原始整帧截图核对；本工具只用曲线。

用法：
    python scripts/opp_review_sheets.py --dir probe/opp_1215_013329
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from majsoul_eye.state import opp_events as OE  # noqa: E402

BG = (250, 250, 248)
FG = (32, 32, 32)
DIM = (110, 110, 110)
ORANGE = (245, 170, 60)
LINE = (220, 220, 215)
KIND_COLOR = {
    "draw": (36, 110, 200),
    "meld": (200, 90, 30),
    "tedashi": (190, 50, 50),
    "tsumogiri": (40, 140, 80),
    "unknown": (120, 120, 120),
}

STRIP_W = 210
STRIP_H = 26
N_STRIPS = 7
LABEL_W = 560
ROW_H = 92
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def _font(size: int):
    for p in (FONT_PATH, r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _nearest_idx(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def _strip_curve(draw: ImageDraw.ImageDraw, canvas: Image.Image, curve: np.ndarray,
                 region_lo: float, region_hi: float, pitch: float,
                 x0: int, y0: int, w: int, h: int) -> None:
    a = max(0, int(region_lo - 0.25 * pitch))
    b = min(len(curve), int(region_hi + 0.35 * pitch) + 1)
    seg = np.asarray(curve[a:b], dtype=np.float64)
    if seg.size == 0:
        return
    nz = seg[seg > 0]
    th = float(np.median(nz)) if nz.size else 1.0
    on = seg > max(2.0, 0.40 * th)
    # 画背景 + 手牌区边界
    draw.rectangle((x0, y0, x0 + w, y0 + h), fill=(238, 238, 234))
    # 采样到固定宽度：每个输出列取该列对应源列的一小段里是否有占用
    for px in range(w):
        j0 = int(px * len(seg) / w)
        j1 = max(j0 + 1, int((px + 1) * len(seg) / w))
        if on[j0:j1].any():
            draw.rectangle((x0 + px, y0 + h - STRIP_H, x0 + px, y0 + h), fill=ORANGE)
    # 当前手牌区左边界（若在裁剪范围内）
    if a <= region_lo < b:
        xx = x0 + int((region_lo - a) * w / len(seg))
        draw.line((xx, y0, xx, y0 + h), fill=(150, 150, 150))


def _state_text(m: OE.SeatModel, t: float) -> str:
    if not m.obs:
        return ""
    i = _nearest_idx(m.times, t)
    o = m.obs[i]
    if o.ok:
        return (f"lo={o.lo} hi={o.hi} w={o.tiles:.1f} "
                f"tail={'1' if o.tail else '0'}")
    return "手牌区: 动画/无有效读数"


def _event_row(ev: OE.TableEvent, m: OE.SeatModel | None, times: np.ndarray,
               kind_key: str, idx: int, rows_img: Image.Image) -> None:
    draw = ImageDraw.Draw(rows_img)
    f13 = _font(13)
    f11 = _font(11)
    f10 = _font(10)
    y = idx * ROW_H
    # 左侧标签
    title = f"{ev.t:7.2f}s  {ev.seat}  "
    if ev.kind == "draw":
        title += "摸牌"
    elif ev.kind == "meld":
        title += "副露"
    else:
        title += "打牌"
    draw.text((8, y + 4), title, fill=BG, font=f13)
    draw.rectangle((0, y, 1100, y + 1), fill=LINE)
    # 实际文字（上面画在 BG 上是占位，重新用深色覆盖）
    draw.rectangle((0, y, 8, y + ROW_H), fill=BG)
    # 清理：重新铺一次底色（上面那行只是确保分隔线存在）
    draw.rectangle((0, y + 1, rows_img.width, y + ROW_H - 1), fill=BG)
    draw.line((0, y + ROW_H - 1, rows_img.width, y + ROW_H - 1), fill=LINE)
    draw.text((8, y + 4), title, fill=KIND_COLOR.get(kind_key, FG), font=f13)
    lines = textwrap.wrap(ev.evidence, width=46)[:3]
    for j, ln in enumerate(lines):
        draw.text((8, y + 26 + j * 17), ln, fill=FG, font=f11)

    if m is None:
        draw.text((LABEL_W, y + 28), "（这家未归属：可能是自家摸牌）", fill=DIM, font=f13)
        return

    # 事件前后 7 个时刻
    offsets = [-0.60, -0.35, -0.15, 0.0, 0.15, 0.35, 0.60]
    for k, off in enumerate(offsets):
        tt = float(ev.t + off)
        fi = _nearest_idx(times, tt)
        x0 = LABEL_W + k * (STRIP_W + 6)
        reg = float(m.regions[min(fi, len(m.regions) - 1)])
        _strip_curve(draw, rows_img, m.curves[fi], reg, m.region_hi,
                     m.pitch, x0, y + 8, STRIP_W, 34)
        draw.text((x0, y + 44), f"{times[fi]:6.2f}s", fill=DIM, font=f10)
        draw.text((x0, y + 55), _state_text(m, float(times[fi])), fill=DIM, font=f10)
    draw.rectangle((LABEL_W - 6, y + 4, LABEL_W + N_STRIPS * (STRIP_W + 6), y + 70),
                   outline=None)


def make_sheet(events: list[OE.TableEvent], diag: dict, kind_key: str,
               out_path: Path, title: str) -> None:
    times = diag["times"]
    models = diag["models"]
    rows = len(events)
    header_h = 70
    img = Image.new("RGB", (LABEL_W + N_STRIPS * (STRIP_W + 6) + 10,
                            header_h + max(1, rows) * ROW_H + 10), BG)
    draw = ImageDraw.Draw(img)
    f16 = _font(16)
    f12 = _font(12)
    draw.text((10, 10), title, fill=FG, font=f16)
    draw.text((10, 38),
              "每条横排 = 事件前后 7 帧（-0.60/-0.35/-0.15/0/+0.15/+0.35/+0.60s）。"
              "橙色条 = 该帧手牌区内的牌背占用；条内灰竖线 = 当前手牌区左边界。",
              fill=DIM, font=f12)
    if rows == 0:
        draw.text((20, header_h + 20), "（无）", fill=DIM, font=f16)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return
    # 先把事件按时间排序
    events = sorted(events, key=lambda e: e.t)
    # 逐行画到同一张图
    body = Image.new("RGB", (img.width, rows * ROW_H), BG)
    for i, ev in enumerate(events):
        m = models.get(ev.seat)
        _event_row(ev, m, times, kind_key, i, body)
    img.paste(body, (0, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="把 opp_events 的判定按类别整理成长图")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    events, diag = OE.run_events(d)
    out = Path(args.out) if args.out else REPO / "out" / f"review_{d.name}"
    if not out.is_absolute():
        out = REPO / out

    draw_ev = [e for e in events if e.kind == "draw"]
    disc = [e for e in events if e.kind == "discard"]
    tedashi = [e for e in disc if e.tsumogiri is False]
    tsumogiri = [e for e in disc if e.tsumogiri is True]
    unknown = [e for e in disc if e.tsumogiri is None]
    melds = [e for e in events if e.kind == "meld"]

    make_sheet(draw_ev, diag, "draw", out / "draw.png",
               f"摸牌事件（{len(draw_ev)} 条；其中未归属 {diag.get('unresolved_draws', 0)} 条）")
    make_sheet(tedashi, diag, "tedashi", out / "tedashi.png",
               f"判定为手切的打牌（{len(tedashi)} 条）")
    make_sheet(tsumogiri, diag, "tsumogiri", out / "tsumogiri.png",
               f"判定为摸切的打牌（{len(tsumogiri)} 条）")
    area_vals = []
    for s in OE.SEATS:
        v = OE.load_series(d, f"meld_{s}")
        if v is not None and len(v):
            area_vals.append(int(np.max(v)))
    area_note = ("；本录像 meld_<seat> 全为 0（采集时被帧预算跳过），"
                 "吃碰 +3 / 杠 +4 无法从本录像核实" if not any(area_vals) else
                 f"；副露区最大牌数 {area_vals}")
    make_sheet(melds, diag, "meld", out / "meld.png",
               f"副露事件（{len(melds)} 条；本图只显示手牌区{area_note}）")
    if unknown:
        make_sheet(unknown, diag, "unknown", out / "unknown.png",
                   f"打牌但摸切/手切未知（{len(unknown)} 条）")
    for p in sorted(out.glob("*.png")):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
