"""scripts/probe_opp.py —— 第①步（补）：三家暗牌的动作时序录制器

为什么单独一个工具
------------------
自家的手牌是明牌，13 个槽位逐格比内容就能判摸切/手切（见 hand_geom.py）。
但对家/上家/下家是**牌背**，13 张长得一模一样，内容比对没有任何信息量。

暗牌唯一能用的线索是结构。现在的判读链（opp_events.py）是：

    余数签名变化 → 摸牌事件；看哪家手牌区多了 1 张（独立摸牌或连块 +1 格）
    牌河张数 +1  → 打牌事件；看打牌动画中手牌远端有没有缩 1 格
    手牌区稳定内缩（无摸牌、非打牌复原）→ 副露；吃碰后下一打强制手切

因此本工具必须把三家手牌区**逐帧**录下来（默认每帧都采，`--hand-skip 0`）。
以前只在余数/牌河变化帧采一次，动画中间的“独立摸牌出现 / 并块 / 远端缩一格”
全丢失，离线再判就必然错。判读放在 opp_events.py，用 scripts/opp_wall.py 跑。

和 probe_anim.py 的关系
-----------------------
probe_anim 录「屏幕底部整条」（自家），本工具录三家牌背带。
两者都只负责录，不做判断——判断要能单独重跑。

用法
----
    python scripts/probe_opp.py --seconds 150 --delay 15

输出
----
    probe/opp_<ts>/zones.npz    三家牌背带（半分辨率）+ 时间轴
    probe/opp_<ts>/frame0.png   开始时的整窗截图（标定用）
    probe/opp_<ts>/summary.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for extra in (Path(__file__).resolve().parent, REPO):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from majsoul_eye.capture import winfind  # noqa: E402
from probe_anim import Grabber  # noqa: E402  复用同一个 DIB 复用式采集器
from majsoul_eye.state.opp_motion import (QuadRow, wall_signature, WALL_BOX,
                                          thickness, groups_of)  # noqa: E402
from majsoul_eye.vision import extract as extract_mod  # noqa: E402
from majsoul_eye.vision import detect, layout  # noqa: E402

winfind.enable_dpi_awareness()

#: 三家手牌区：**四边形**（layout.py 里的 TOP/LEFT/RIGHT_HAND_AREA），
#: 采集时直接按四边形重采样成"标准横排"，见 opp_motion.QuadRow。
#:
#: 老做法（矩形裁剪 ZONES）有两个治不好的问题，所以换掉了：
#:   1. 上下家是斜的平行四边形 + 透视，牌距一路从 17px 变到 23px，
#:      "连块长了一格"在不同位置对应的像素数不一样；
#:   2. 矩形框一定会带脏：上家的框圈到左上角那块 UI 白块，
#:      下家的框圈到副露的牌。
#: 四边形是用户 2026-12-13 在截图上用红线圈出来的（scripts/calibration/quad_from_lines.py 量的），
#: 紧贴牌列、两端多留 1.5 个牌距把摸牌位包进来。
HAND_SEATS = ("top", "left", "right")

#: 三家牌河的计数区（归一化 x,y,w,h）。牌河里的牌是**米白**（r−b≈30），
#: 数它的像素数就能得到"这一家已经打了几张"的单调近似 —— 这是**打牌时刻的
#: 独立证据**（手牌那边判出"少一张"，牌河这边数出"+1 张"，两边对齐才算数）。
RIVER_ZONES = {
    "top":   (0.399, 0.100, 0.207, 0.180),
    "left":  (0.220, 0.244, 0.183, 0.305),
    "right": (0.585, 0.240, 0.188, 0.285),
}


def self_river_excl_mask(river_rect, win) -> np.ndarray:
    """在某个对手牌河矩形里，标出自家的牌河区域（要排除的像素）。

    对手的 RIVER_ZONES 是矩形，和中央自家牌河（layout.SELF_RIVER_AREA
    四边形）在角落有重叠；自家长牌/出牌动画经过那里时，会被当成上家/
    对家/下家的牌河变化。当前只检测三家对手，自家牌区一律不检测。
    """
    from PIL import Image as _Img, ImageDraw as _Dr
    from majsoul_eye.vision import layout

    l, t, w, h = river_rect
    m = _Img.new("L", (max(1, w), max(1, h)), 0)
    q = layout.SELF_RIVER_AREA.to_pixels(win.width, win.height)
    pts = []
    for i in (0, 2, 4, 6):
        pts.append((q[i] + win.left - l, q[i + 1] + win.top - t))
    _Dr.Draw(m).polygon(pts, fill=1)
    return np.asarray(m, dtype=bool)


def zone_px(x: float, y: float, w: float, h: float, win) -> tuple[int, int, int, int]:
    """归一化区 → 屏幕像素 (left, top, width, height)，并夹到窗口内。"""
    l = win.left + round(x * win.width)
    t = win.top + round(y * win.height)
    ww = round(min(w, 1.0 - x) * win.width)
    hh = round(min(h, 1.0 - y) * win.height)
    return (l, t, max(1, ww), max(1, hh))

#: 一条 clip 存多少帧。40fps × 120 帧 ≈ 3 秒，够覆盖一次「摸牌→并块→出牌」。
CHUNK = 120


def back_mask(bgra: np.ndarray) -> np.ndarray:
    """橙色牌背掩码 (h,w) bool。输入是 **BGRA**（B=0, G=1, R=2）。

    为什么必须用颜色而不是灰度：牌背是橙色 (245,170,60)，副露是米白 (245,235,215)。
    在绿通道里牌背 170、明牌 235，**两者都远高于桌布 55**，灰度阈值分不开，
    副露会被算进手牌连块，长度就全错了。
    颜色上一个 r-b=185、一个 r-b=30，一条 60 的线就切干净了。
    """
    b = bgra[:, :, 0].astype(np.int16)
    g = bgra[:, :, 1].astype(np.int16)
    r = bgra[:, :, 2].astype(np.int16)
    return (r > 200) & (g > 115) & (g < 210) & (b < 115) & ((r - b) > 60)


def current_hand_box(ext_row: np.ndarray, row: QuadRow,
                     frame_w: int, frame_h: int):
    """从当前帧的 pext 剖面找“手牌区”，映射回窗口坐标的 detect.Box。

    副露区 = 该座位标注过的最大副露区域 **减去** 当前手牌区。
    手牌区和副露区之间有一条明显间隔，所以先把当前手牌连块框出来，
    传给 extract_melds(hand_boxes=...) 把落进手牌区的橙色牌背/明牌块
    全部剔掉，剩下的才是副露牌。
    """
    p = np.asarray(ext_row, dtype=np.float32)
    if p.size == 0 or float(p.max()) <= 0:
        return None
    th = thickness(p)
    if th <= 0:
        return None
    gs = groups_of(p, th, max(2.0, 0.22 * th))
    if not gs:
        return None
    # 稳定帧里手牌连块是最靠右（u 最大、远端锚定）的一段
    a, b = max(gs, key=lambda g: g[1])
    if b - a < 4:                       # 太窄的碎片，退回最宽的一段
        a, b = max(gs, key=lambda g: g[1] - g[0])
    if b - a < 4:
        return None
    try:
        Hinv = np.linalg.inv(row.H)
    except Exception:
        return None
    pts = []
    for u in (float(a) - 1.0, float(b) + 1.0):
        for v in (0.0, float(row.h)):
            q = Hinv @ np.array([u, v, 1.0])
            if abs(q[2]) < 1e-9:
                continue
            pts.append((q[0] / q[2], q[1] / q[2]))
    if not pts:
        return None
    x0 = max(0, int(np.floor(min(x for x, _ in pts))) - 2)
    y0 = max(0, int(np.floor(min(y for _, y in pts))) - 2)
    x1 = min(frame_w, int(np.ceil(max(x for x, _ in pts))) + 2)
    y1 = min(frame_h, int(np.ceil(max(y for _, y in pts))) + 2)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return detect.Box(x0, y0, x1, y1)


def cream_mask(bgra: np.ndarray) -> np.ndarray:
    """米白明牌掩码（牌河里的牌、副露的亮牌）。用来给"打牌时刻"做独立计数。"""
    b = bgra[:, :, 0].astype(np.int16)
    g = bgra[:, :, 1].astype(np.int16)
    r = bgra[:, :, 2].astype(np.int16)
    return (r > 190) & (g > 180) & (b > 150) & ((r - b) < 70)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="三家暗牌时序录制")
    ap.add_argument("--seconds", type=float, default=150.0)
    ap.add_argument("--delay", type=float, default=15.0)
    ap.add_argument("--chunk", type=int, default=CHUNK, help="每条 clip 的帧数")
    ap.add_argument("--frames", type=int, default=0,
                    help="每 N 帧存一张 JPEG（0=不存）。核对某个 t 的画面时用："
                         "N=2 约为采集帧率的一半，150 秒 1080p 0.6 倍约 120MB")
    ap.add_argument("--frame-scale", type=float, default=0.6,
                    help="存帧的缩放比（默认 0.6，够看清牌就行）")
    ap.add_argument("--frame-quality", type=int, default=72, help="存帧的 JPEG 质量")
    ap.add_argument("--mask-strips", type=int, default=1,
                    help="存上下家的 2-D 手牌掩码条（0.5 倍，默认开）。"
                         "侧家斜排，1-D 投影会把出牌空格抹平（飞行牌/手部落在"
                         "别的 v 带里还会把 pext 填满），必须存 2-D 掩码离线按"
                         "每列最大连续竖段重新投影。0=关闭。")
    ap.add_argument("--full-grab", dest="full_grab", action="store_true", default=True,
                    help="整窗一次 BitBlt（默认开）：本机实测 1920×1080 一次 21.6ms，"
                         "而 3 手牌 + 3 牌河 + 余数框 7 次小 BitBlt 合计 49ms，"
                         "所以单次整窗抓取反而更快、帧率更高")
    ap.add_argument("--region-grab", dest="full_grab", action="store_false",
                    help="旧的 7 次小区抓取（更慢，只在整窗抓取异常时退回）")
    ap.add_argument("--hand-skip", type=int, default=0,
                    help="手牌区每 N 帧采一次（0=每帧都采，默认；摸切/手切判据要靠连续帧，"
                         "别把它调大）")
    ap.add_argument("--meld-hz", type=float, default=0.5,
                    help="副露模块的采样频率（Hz）。单次 3 家约 50~100ms；"
                         "实测 1Hz 会把平均帧率从约 31 压到 26，默认降到 0.5Hz，"
                         "副露时刻仍由手牌区收缩来定，这里只需要知道 +3/+4 张数")
    args = ap.parse_args()

    win = winfind.find_majsoul()
    if win is None:
        print("[x] 没找到雀魂窗口")
        return 2
    print(f"[ok] {win}")

    out = REPO / "probe" / time.strftime("opp_%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    fd = out / "frames"          # 存帧目录（--frames 0 时不用）

    grabber = Grabber(win)
    full = (win.left, win.top, win.width, win.height)
    rows = {s: QuadRow(s, win.width, win.height, scale=1.0) for s in HAND_SEATS}
    river_px = {k: zone_px(*v, win) for k, v in RIVER_ZONES.items()}
    river_excl = {k: self_river_excl_mask(v, win) for k, v in river_px.items()}
    # 整张窗口里的自家牌河四边形掩码：给 extract_river 的输入图也把这部分
    # 涂掉，避免自家长牌/出牌动画透过和对手牌河的重叠区被误检。
    try:
        from PIL import Image as _Im, ImageDraw as _Dr
        _m = _Im.new("L", (win.width, win.height), 0)
        _q = layout.SELF_RIVER_AREA.to_pixels(win.width, win.height)
        _Dr.Draw(_m).polygon([(_q[0], _q[1]), (_q[2], _q[3]),
                              (_q[4], _q[5]), (_q[6], _q[7])], fill=1)
        self_river_full = np.asarray(_m, dtype=bool)
    except Exception:
        self_river_full = np.zeros((win.height, win.width), dtype=bool)
    print("[ok] 手牌区（四边形校正）：" + "  ".join(
        f"{s}={rows[s].w}x{rows[s].h}@{rows[s].bbox}" for s in HAND_SEATS))
    print("[ok] 牌河区：" + "  ".join(f"{k}={v[2]}x{v[3]}@{v[:2]}" for k, v in river_px.items()))

    # 倒计时；之后才截整窗（否则截到的是挡在前面的窗口）
    for left in range(int(args.delay), 0, -1):
        print(f"  {left:2d} 秒后开始（现在切到雀魂）", end="\r", flush=True)
        time.sleep(1.0)
    print(" " * 60, end="\r")

    try:
        from PIL import ImageGrab

        ImageGrab.grab(bbox=win.bbox).save(out / "frame0.png")
        print("[ok] 已存整窗截图 frame0.png")
    except Exception as exc:
        print(f"! 整窗截图失败：{exc}")

    try:
        import winsound

        winsound.Beep(880, 120)
        time.sleep(0.09)
        winsound.Beep(1320, 120)
    except Exception:
        pass
    print(">> 录制中 ...")

    stamps: list[float] = []
    chunks: list[dict[str, np.ndarray]] = []
    chunks_ext: list[dict[str, np.ndarray]] = []
    chunks_meld: list[dict[str, np.ndarray]] = []
    chunks_gray: list[dict[str, np.ndarray]] = []
    chunks_white: list[dict[str, np.ndarray]] = []
    chunks_wall: list[np.ndarray] = []
    chunks_rivn: list[dict] = []
    chunks_mboxu: list[dict] = []
    chunks_mask: list[dict[str, np.ndarray]] = []
    cur: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 同一帧、同一条曲线的**每个 u 列的 v 跨度**（extent）。它比"像素计数"更接近
    #: "这张牌有多高"（计数会被掩码空洞/抗锯齿拉低），侧家要靠它把 τ 算准。
    cur_ext: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 副露牌数（低频采样后**按帧复制**）：来自项目自己的副露模块，
    #: 用来给"这家现在几副露"提供权威值 —— 手牌张数 = 13 - 3×副露数。
    cur_meld: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 灰度剖面（只存开头 24 帧）：量牌距用，见 gray_profile 的注释
    cur_gray: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 白边剖面：一张牌一条白带 → 数白带就是数牌
    cur_white: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 牌山余数那一行数字的二值签名（每帧 75 字节）
    cur_wall: list = []
    #: 牌河"数出来的张数"（extract_river 的结果，按帧填；没跑过就是上一次已知值）
    cur_rivn: dict[str, list] = {k: [] for k in HAND_SEATS}
    riv_prev_sig: dict[str, object] = {}
    riv_stable: dict[str, int] = {}
    riv_pending: dict[str, bool] = {}
    riv_count: dict[str, int] = {}
    riv_ev: dict[str, list] = {k: [] for k in HAND_SEATS}
    #: 2-D 掩码条（0.5 倍）：排查掩码到底看到了什么
    cur_mask: dict[str, list] = {k: [] for k in HAND_SEATS}
    last_meld: dict[str, int] = {k: 0 for k in HAND_SEATS}
    #: 副露模块只在**画面稳定**时采：连续多少帧手牌曲线没变
    prev_prof: dict[str, np.ndarray | None] = {k: None for k in HAND_SEATS}
    stable: dict[str, int] = {k: 0 for k in HAND_SEATS}
    #: 副露牌的包围盒（屏幕像素）。采牌行时按它把副露那一段 u 整段扣掉 ——
    #: 侧家的副露和手牌在同一行上，不扣的话"连块远端"会随副露重排跳 5~6 张牌。
    last_mbox: dict[str, tuple | None] = {k: None for k in HAND_SEATS}
    #: 副露包围盒换算成**牌行方向 u 的区间**（分析端要按它切掉副露那一段）
    last_mboxu: dict[str, tuple] = {k: (-1, -1) for k in HAND_SEATS}
    cur_mboxu: dict[str, list] = {k: [] for k in HAND_SEATS}
    meld_every = max(1, int(round(1.0 / max(0.5, args.meld_hz))))   # 仅作兜底
    meld_dt = 1.0 / max(0.2, args.meld_hz)
    next_meld_t = -1e9
    #: 牌河米白像素数（三座各一个 int32 序列）。这是**打牌时刻的独立证据**：
    #: 手牌那边判"少了一张"、牌河这边数"+1 张"，两边对得上才算数。
    #: 只存一个数，120 秒 5000 帧 × 3 座 = 60KB，几乎不占空间也不占时间。
    river_counts: dict[str, list[int]] = {k: [] for k in RIVER_ZONES}
    t_begin = time.perf_counter()
    t_end = t_begin + args.seconds
    next_report = t_begin + 10.0
    n_frames = 0
    #: 事件快照（牌河多一张 / 副露多一组的那一刻）的参数与状态。
    #: 这些快照是给"打的是什么牌、副露多出来的牌是什么"用的：离线在快照上跑
    #: extract_river / extract_melds 认牌面，成本只在事件发生的那一帧付一次。
    RIVER_STEP_PX = 150
    snaps_dir = out / "snaps"
    river_env: dict[str, int] = {}
    last_snap_env: dict[str, int] = {}
    snap_meld_seen: dict[str, int] = {}
    last_snap_n = -99
    snap_due = False
    #: 差分驱动的状态：上一帧的余数签名 / 牌河计数 / 手牌剖面缓存
    prev_wall_sig = None
    prev_riv: dict[str, int] = {}
    hand_cache: dict[str, tuple] = {}
    force_hands = False      # 副露变了也算“手牌变了”，下一帧强制重算

    #: **区域抓取**：整屏 BitBlt 要 21ms（1920×1080），但我们只看 3 个手牌区、
    #: 3 个牌河区、1 个余数框 —— 像素量只有整屏的 1/3 左右 → 抓屏降到 ~7ms。
    #: 把抓到的几个小矩形拼进一块**复用的整屏缓冲区**（不 zero，未抓到的区域保持
    #: 上一次的内容；所有 ROI 都在抓取范围内，它们读不到自己的区域以外）。
    #: 用 `--full-grab 1` 可以退回整屏抓取。
    hand_box = {}
    for s in HAND_SEATS:
        x0, y0, x1, y1 = rows[s].bbox
        hand_box[s] = (x0, y0, x1 - x0, y1 - y0)      # 窗口坐标
    #: 牌河区在窗口坐标里的矩形
    river_box = {k: (l - win.left, t - win.top, w, h)
                 for k, (l, t, w, h) in river_px.items()}
    wall_box_n = (WALL_BOX[0] - win.left, WALL_BOX[1] - win.top,
                  WALL_BOX[2] - WALL_BOX[0], WALL_BOX[3] - WALL_BOX[1])
    #: wall_signature 的 box 参数是 (x0,y0,x1,y1) 绝对坐标；region_buf 是窗口坐标
    wall_box_local = (WALL_BOX[0] - win.left, WALL_BOX[1] - win.top,
                      WALL_BOX[2] - win.left, WALL_BOX[3] - win.top)
    region_boxes = ([(k, hand_box[k]) for k in HAND_SEATS]
                    + [(k, river_box[k]) for k in river_box]
                    + [("wall", wall_box_n)])
    #: 每帧都要抓的"监视区"：余数框 + 3 个牌河（不抓手牌，省下 0.44Mpx）
    mon_boxes = ([(k, river_box[k]) for k in river_box] + [("wall", wall_box_n)])
    region_buf = np.zeros((win.height, win.width, 4), np.uint8)
    area = sum(w * h for _, (_, _, w, h) in region_boxes)
    print(f"[ok] 区域抓取：{len(region_boxes)} 块，共 {area / 1e6:.2f} Mpx"
          f"（整屏 {win.width * win.height / 1e6:.2f} Mpx）")

    try:
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()

            # ---- 1) 监视区：余数框 + 3 个牌河（每帧，~0.33Mpx） ----
            if args.full_grab:
                screen = grabber.grab_bgra(full)      # 整屏一次（BGRA 视图）
            else:
                for _k, (_x, _y, _w, _h) in mon_boxes:
                    sub = grabber.grab_bgra((win.left + _x, win.top + _y, _w, _h))
                    region_buf[_y:_y + _h, _x:_x + _w] = sub
                screen = region_buf

            wsig = wall_signature(screen, bgra=True, box=wall_box_local)
            cur_wall.append(wsig)

            riv_now: dict[str, int] = {}
            for k, (l, t, w, h) in river_px.items():
                ox, oy = l - win.left, t - win.top
                cm = (cream_mask(screen[oy:oy + h:2, ox:ox + w:2])
                      & ~river_excl[k][::2, ::2])
                cnt = int(cm.sum())
                riv_now[k] = cnt
                river_counts[k].append(cnt)
                # 牌河单调包络：多了一张 → 标记"要拍快照"（离线认这是什么牌）
                river_env[k] = max(river_env.get(k, 0), cnt)
                if (river_env[k] >= last_snap_env.get(k, 0) + RIVER_STEP_PX
                        and (n_frames - last_snap_n) > 3):
                    snap_due = True
                    last_snap_env[k] = river_env[k]
                    last_snap_n = n_frames

            # ---- 1b) 牌河差分 → 稳定 → extract_river 数张数（只在变化时） ----
            for k, (l, t, w, h) in river_px.items():
                ox, oy = l - win.left, t - win.top
                sub = screen[oy:oy + h, ox:ox + w].copy()
                # 自家牌河区和对手矩形重叠的部分不参与差分
                sub[river_excl[k]] = 0
                g = sub[::4, ::4, :3].mean(axis=2).astype(np.int16)
                prev_sig = riv_prev_sig.get(k)
                if prev_sig is not None and float(np.abs(g - prev_sig).mean()) > 3.0:
                    riv_stable[k] = 0
                    riv_pending[k] = True
                else:
                    riv_stable[k] = riv_stable.get(k, 0) + 1
                riv_prev_sig[k] = g
                if riv_pending.get(k) and riv_stable.get(k, 0) >= 2:
                    riv_pending[k] = False
                    try:
                        from PIL import Image as _Image
                        import shutil

                        # 自家牌河区域在给 extract_river 的图上涂黑；只检测
                        # 三家对手的牌河，自家牌区不参与判断。
                        arr_rgb = screen[..., 2::-1].copy()
                        arr_rgb[self_river_full] = 0
                        pil_now = _Image.fromarray(arr_rgb)
                        tmp_out = out / "_tmp_river"
                        ps = extract_mod.extract_river(pil_now, k, tmp_out)
                        n = len(ps)
                        if n > riv_count.get(k, 0):
                            tile_dir = out / "river_tiles" / k
                            tile_dir.mkdir(parents=True, exist_ok=True)
                            src = tmp_out / "rivers" / k / f"{n:02d}.png"
                            if src.exists():
                                shutil.copy(src, tile_dir / f"{n_frames:06d}_{n:02d}.png")
                            riv_ev[k].append((int(n_frames), int(n)))
                        riv_count[k] = n
                    except Exception as exc:
                        print(f"  ! 牌河识别失败：{exc}")
            for k in HAND_SEATS:
                cur_rivn[k].append(int(riv_count.get(k, 0)))

            # ---- 2) 手牌区：**每帧都采** ----
            # 摸切/手切要看“独立摸牌出现 → 并块 → 消失”或“消失 → 远端缩一格”
            # 这段动画的逐帧变化；只在余数/牌河变化帧采一次会把中间的动画全漏掉，
            # 离线再拿重复旧曲线做前后差分就必然误判。
            # `--hand-skip N` 仅用于临时省性能，默认 N=0 表示每帧都采。
            sync_hands = (n_frames < 2 or args.hand_skip <= 0
                          or (n_frames % (args.hand_skip + 1) == 0))
            if sync_hands:
                if not args.full_grab:
                    for k in HAND_SEATS:
                        hx, hy, hw, hh = hand_box[k]
                        sub = grabber.grab_bgra((win.left + hx, win.top + hy, hw, hh))
                        region_buf[hy:hy + hh, hx:hx + hw] = sub
                for k in HAND_SEATS:
                    prof, _th, ext = rows[k].profile_row(
                        screen, bgra=True, want_extent=True, exclude_box=None)
                    hand_cache[k] = (prof, ext)
                    if n_frames < 40:
                        cur_gray[k].append(rows[k].gray_profile(screen, bgra=True))
                        cur_white[k].append(rows[k].white_profile(screen, bgra=True))
                    # 上下家（斜排 + 透视）必须存 2D 掩码：1D pext 投影会被
                    # 不同 v 带的飞牌/手部填满，出牌后的空格就看不见了。
                    # 对家横排，1D pext 足够，不存它的掩码省空间/时间。
                    if args.mask_strips and k in ("left", "right"):
                        cur_mask[k].append(rows[k].mask_strip(screen, bgra=True,
                                                              scale=0.5))
                    if prev_prof[k] is not None and \
                            float(np.abs(prof.astype(np.int16) - prev_prof[k]).mean()) < 0.5:
                        stable[k] += 1
                    else:
                        stable[k] = 0
                    prev_prof[k] = prof.astype(np.int16)
            for k in HAND_SEATS:
                _p, _e = hand_cache.get(k, (None, None))
                if _p is not None:
                    cur[k].append(_p)
                    cur_ext[k].append(_e)
            prev_wall_sig = wsig
            prev_riv = riv_now

            #: 预算保护：超过 1/25 秒就跳过副露采样与存帧
            over = (time.perf_counter() - t0) > (1.0 / 25.0)

            # ---- 4) 副露区：按时间低频（1Hz），只在画面稳定时 ----
            # 注意：不能再用 `not over` 兜底跳过副露采样。逐帧采手牌后单帧耗时
            # 常 >1/25s，`over` 几乎永远为真 → meld_<seat> 整段都是 0，
            # 吃碰和杠（3 张 vs 4 张）就分不出来了（实测 1215 局全部为 0）。
            if t0 - t_begin >= next_meld_t and min(stable.values()) >= 6:
                next_meld_t = (t0 - t_begin) + meld_dt
                try:
                    from PIL import Image as _Image

                    full_now = grabber.grab_bgra(full) if not args.full_grab else screen
                    pil = _Image.fromarray(full_now[..., 2::-1])
                    for k in HAND_SEATS:
                        hb = None
                        cached = hand_cache.get(k)
                        if cached is not None and cached[1] is not None:
                            hb = current_hand_box(cached[1], rows[k],
                                                  win.width, win.height)
                        ps = extract_mod.extract_melds(
                            pil, k, None,
                            hand_boxes=[hb] if hb is not None else None,
                            save=False)
                        n = len(ps)
                        # 4 副露最多可以是 4 个杠 = 16 张，不是 12 张！
                        # 之前写 n <= 12 会把第 4 个杠（总数 16）整次丢掉，
                        # 表现为前 3 个杠认得出、第 4 个杠数量不更新。
                        if n <= 16:
                            if n != last_meld[k]:
                                force_hands = True
                            last_meld[k] = n
                            if ps:
                                bx0 = min(p.x for p in ps)
                                by0 = min(p.y for p in ps)
                                bx1 = max(p.x + p.w for p in ps)
                                by1 = max(p.y + p.h for p in ps)
                                last_mbox[k] = (bx0, by0, bx1, by1)
                                # 屏幕坐标 → 牌行方向 u 的区间（分析端按它切段）
                                us = []
                                for _cx, _cy in ((bx0, by0), (bx1, by0),
                                                 (bx0, by1), (bx1, by1)):
                                    _s = rows[k].H @ np.array([_cx, _cy, 1.0])
                                    if abs(_s[2]) > 1e-9:
                                        us.append(_s[0] / _s[2])
                                if us:
                                    last_mboxu[k] = (int(min(us)), int(max(us)))
                            else:
                                last_mbox[k] = None
                                last_mboxu[k] = (-1, -1)
                except Exception as exc:
                    print(f"  ! 副露采样失败：{exc}")
            for k in HAND_SEATS:
                cur_meld[k].append(last_meld[k])
                cur_mboxu[k].append(last_mboxu.get(k, (-1, -1)))
                if last_meld[k] > snap_meld_seen.get(k, 0):
                    snap_due = True
                    snap_meld_seen[k] = last_meld[k]

            # ---- 5) 事件快照：牌河多一张 / 副露多一组的那一帧 ----
            if snap_due:
                snap_due = False
                try:
                    from PIL import Image as _Image

                    fnow = grabber.grab_bgra(full) if not args.full_grab else screen
                    im = _Image.fromarray(fnow[..., 2::-1])
                    if args.frame_scale != 1.0:
                        im = im.resize((int(im.width * args.frame_scale),
                                        int(im.height * args.frame_scale)), _Image.BOX)
                    snaps_dir.mkdir(parents=True, exist_ok=True)
                    im.save(snaps_dir / f"s_{n_frames:06d}.jpg", quality=args.frame_quality)
                except Exception as exc:
                    print(f"  ! 快照失败：{exc}")

            # ---- 5b) 可选：每 N 帧存一张整窗截图，供核对时看原始画面 ----
            # 之前 --frames 参数只声明了、没有实现（fd 目录从未写入）。现在补上。
            # 建议核对用 `--frames 1 --frame-scale 0.6`，或至少 `--frames 2`。
            if args.frames and n_frames % args.frames == 0:
                try:
                    from PIL import Image as _Image

                    fnow = grabber.grab_bgra(full) if not args.full_grab else screen
                    im = _Image.fromarray(fnow[..., 2::-1])
                    if args.frame_scale != 1.0:
                        im = im.resize((int(im.width * args.frame_scale),
                                        int(im.height * args.frame_scale)), _Image.BOX)
                    fd.mkdir(parents=True, exist_ok=True)
                    im.save(fd / f"{n_frames:06d}.jpg", quality=args.frame_quality)
                except Exception as exc:
                    print(f"  ! 存帧失败：{exc}")

            stamps.append(t0 - t_begin)
            n_frames += 1
            if n_frames % args.chunk == 0:
                chunks.append({k: np.stack(v) for k, v in cur.items() if v})
                chunks_ext.append({k: np.stack(v) for k, v in cur_ext.items() if v})
                chunks_meld.append({k: np.array(v, dtype=np.int16) for k, v in cur_meld.items()})
                chunks_gray.append({k: np.stack(v) for k, v in cur_gray.items() if v})
                chunks_white.append({k: np.stack(v) for k, v in cur_white.items() if v})
                chunks_wall.append(np.stack(cur_wall))
                chunks_rivn.append({k: np.array(v, dtype=np.int16)
                                     for k, v in cur_rivn.items() if v})
                chunks_mboxu.append({k: np.array(v, dtype=np.int16)
                                      for k, v in cur_mboxu.items() if v})
                chunks_mask.append({k: np.stack(v) for k, v in cur_mask.items() if v})
                cur = {k: [] for k in HAND_SEATS}
                cur_ext = {k: [] for k in HAND_SEATS}
                cur_meld = {k: [] for k in HAND_SEATS}
                cur_gray = {k: [] for k in HAND_SEATS}
                cur_white = {k: [] for k in HAND_SEATS}
                cur_wall = []
                cur_rivn = {k: [] for k in HAND_SEATS}
                cur_mboxu = {k: [] for k in HAND_SEATS}
                cur_mask = {k: [] for k in HAND_SEATS}
                print(f"  {t0 - t_begin:5.1f}s  {n_frames/ (t0 - t_begin):4.1f}fps  "
                      f"chunk {len(chunks)} 存好")
            if t0 >= next_report:
                next_report = t0 + 10.0
                print(f"  {t0 - t_begin:5.1f}s  {n_frames / max(1e-6, t0 - t_begin):4.1f}fps")

    except KeyboardInterrupt:
        print("\n! 中断，收尾")

    if cur["top"]:
        chunks.append({k: np.stack(v) for k, v in cur.items() if v})
        chunks_ext.append({k: np.stack(v) for k, v in cur_ext.items() if v})
        chunks_meld.append({k: np.array(v, dtype=np.int16) for k, v in cur_meld.items() if v})
        chunks_gray.append({k: np.stack(v) for k, v in cur_gray.items() if v})
        chunks_white.append({k: np.stack(v) for k, v in cur_white.items() if v})
        chunks_wall.append(np.stack(cur_wall))
        chunks_rivn.append({k: np.array(v, dtype=np.int16)
                             for k, v in cur_rivn.items() if v})
        chunks_mboxu.append({k: np.array(v, dtype=np.int16)
                              for k, v in cur_mboxu.items() if v})
        chunks_mask.append({k: np.stack(v) for k, v in cur_mask.items() if v})
    grabber.close()

    try:
        import winsound

        for _ in range(2):
            winsound.Beep(660, 200)
            time.sleep(0.25)
        winsound.Beep(660, 380)
    except Exception:
        pass

    # 落盘：每 chunk 一个 npz，避免一次性堆成几百 MB
    span = max(1e-6, stamps[-1] - stamps[0]) if stamps else 1e-6
    for i, ch in enumerate(chunks):
        n = len(ch["top"])
        lo = i * args.chunk
        try:
            np.savez_compressed(
                out / f"zones_{i:03d}.npz",
                t=np.array(stamps[lo:lo + n]),
                **{f"prof_{k}": v for k, v in ch.items()},
                **{f"pext_{k}": chunks_ext[i][k] for k in ch if k in chunks_ext[i]},
                **{f"meld_{k}": chunks_meld[i][k] for k in ch if k in chunks_meld[i]},
                **{f"gprof_{k}": chunks_gray[i][k]
                   for k in ch if i < len(chunks_gray) and k in chunks_gray[i]},
                **{f"wprof_{k}": chunks_white[i][k]
                   for k in ch if i < len(chunks_white) and k in chunks_white[i]},
                **{f"mask_{k}": chunks_mask[i][k]
                   for k in ch if i < len(chunks_mask) and k in chunks_mask[i]},
                **{f"river_{k}": np.array(river_counts[k][lo:lo + n], dtype=np.int32)
                   for k in RIVER_ZONES},
                **{f"river_n_{k}": chunks_rivn[i][k] for k in chunks_rivn[i]},
                **{f"mboxu_{k}": chunks_mboxu[i][k]
                   for k in chunks_mboxu[i]},
                wall=(chunks_wall[i] if i < len(chunks_wall) and len(chunks_wall[i])
                      else np.zeros((0, 84), np.uint8)),
            )
        except Exception as exc:
            # 落盘失败不许把整段录像带走：能存多少存多少，报一次就行。
            # （踩过：chunk 边界上某个可选序列为空，np.stack 抛异常，
            #   150 秒的数据全没了。现在最坏情况只丢这一段。）
            print(f"  ! zones_{i:03d}.npz 落盘失败：{exc}（跳过这一段，继续）")
            try:
                np.savez_compressed(
                    out / f"zones_{i:03d}.npz",
                    t=np.array(stamps[lo:lo + n]),
                    **{f"prof_{k}": v for k, v in ch.items()},
                    **{f"river_{k}": np.array(river_counts[k][lo:lo + n], dtype=np.int32)
                       for k in RIVER_ZONES},
                )
                print(f"  → 已退化成只存 prof_/river_")
            except Exception as exc2:
                print(f"  !! 退化落盘也失败：{exc2}")

    # 采完立刻自检：一条正常的牌行，任何一列占用的像素数不该超过牌厚太多。
    # 超了说明四边形里混进了别的东西（宝牌面板、副露、玩家名牌），
    # 曲线会被污染成实心块、牌距全错——这种录像别拿去分析，先重画四边形。
    warns = []
    for s in HAND_SEATS:
        cl = chunks[-1][s] if chunks else None
        if cl is None or not len(cl):
            continue
        pmax = int(np.max(cl))
        h = rows[s].h
        if pmax > 1.6 * h:
            warns.append(f"  [!] {s}: 最大列占用 {pmax} > 1.6×牌厚 {h}"
                         f" —— 四边形里有别的东西，重画这个框")

    text = "\n".join([
        f"窗口      {win}",
        f"时长      {span:.1f}s   {n_frames} 帧 / {n_frames/span:.1f} fps",
        f"clips     {len(chunks)} 段 × {args.chunk} 帧",
        f"手牌区    " + "  ".join(f"{s}={rows[s].w}x{rows[s].h}" for s in HAND_SEATS),
        f"牌河区    " + "  ".join(f"{k}={v[2]}x{v[3]}" for k, v in river_px.items()),
        f"输出      {out}",
        "",
        "分析：python scripts\\opp_wall.py --dir " + str(out.relative_to(REPO)),
        *warns,
    ])
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
