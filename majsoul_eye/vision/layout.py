"""layout.py —— 归一化坐标与牌桌区域定义。

结构：
    Rect / normalize            —— 基础几何
    SELF_HAND_13 / SELF_DRAWN   —— 已实测标定
    其余区域                     —— 已按 1920×1080 实测标定

坐标约定：全部是 0..1 的比例，原点在画面左上角。
区域用 scripts/calibration/ 下的标定工具维护。
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

#: 归一化目标尺寸。所有下游代码只面向这一个规格。
CANONICAL = (1280, 720)


# --------------------------------------------------------------------------- #
# 基础类型
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Rect:
    """归一化矩形。x/y 是左上角，w/h 是宽高，全部 0..1。"""

    x: float
    y: float
    w: float
    h: float

    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """转成 (left, top, right, bottom) 像素坐标，直接喂给 Image.crop。

        关键：right 是 (x + w) * frame_w，不是 x * frame_w + w。
        w 本身就是比例，乘的必须是同一个 frame_w。
        """
        return (
            round(self.x * frame_w),
            round(self.y * frame_h),
            round((self.x + self.w) * frame_w),
            round((self.y + self.h) * frame_h),
        )

    def sub(self, rx: float, ry: float, rw: float, rh: float) -> "Rect":
        """在自身内部按自身的比例再切一块。

        hand.sub(0, 0, 1/13, 1) → 手牌 13 张里的第 1 张
        """
        return Rect(
            self.x + rx * self.w,
            self.y + ry * self.h,
            rw * self.w,
            rh * self.h,
        )

    def cell(self, col: int, row: int, cols: int, rows: int) -> "Rect":
        """把自身当成 cols×rows 的网格，取第 (col, row) 格。"""
        return self.sub(col / cols, row / rows, 1 / cols, 1 / rows)


def normalize(img: Image.Image) -> Image.Image:
    """任意尺寸的截图 → 1280×720 的 RGB 图。

    前提：输入是 16:9。非 16:9 的输入会被非等比拉伸 —— L06c 再处理。
    """
    return img.convert("RGB").resize(CANONICAL, Image.LANCZOS)


@dataclass(frozen=True)
class Quad:
    """归一化四边形，用于有透视的区域（牌河）。

    四个角按 **左上 → 左下 → 右下 → 右上** 的顺序，绕一圈。
    顺序写反了图会翻面，而且不报错 —— 所以一定要照这个顺序定义。
    """

    ul: tuple[float, float]
    ll: tuple[float, float]
    lr: tuple[float, float]
    ur: tuple[float, float]

    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, ...]:
        """展开成 8 个像素数，直接喂给 PIL 的 Image.QUAD。"""
        out: list[int] = []
        for px, py in (self.ul, self.ll, self.lr, self.ur):
            out.extend([round(px * frame_w), round(py * frame_h)])
        return tuple(out)

    def as_rect(self) -> "Rect":
        """退化成外接矩形（调试或粗略用途）。"""
        xs = [self.ul[0], self.ll[0], self.lr[0], self.ur[0]]
        ys = [self.ul[1], self.ll[1], self.lr[1], self.ur[1]]
        return Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def size_hint(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        """估算"拍平后不产生拉伸"的输出尺寸：对边长度取平均。

        拍平时如果输出尺寸和源四边形的真实尺寸差太多，牌会被拉伸变形，
        网格线也就对不上牌缝。用这个尺寸就 1:1，不变形。
        """
        import math

        p = self.to_pixels(frame_w, frame_h)
        ul, ll, lr, ur = (p[0], p[1]), (p[2], p[3]), (p[4], p[5]), (p[6], p[7])

        def d(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        w = (d(ul, ur) + d(ll, lr)) / 2
        h = (d(ul, ll) + d(ur, lr)) / 2
        return (max(1, round(w)), max(1, round(h)))


def rectify(img: Image.Image, quad: Quad, size: tuple[int, int]) -> Image.Image:
    """把四边形区域透视拍平成 size 大小的矩形。

    PIL 的 QUAD 变换语义是"把源四边形拉伸铺满输出"，所以拍平后
    原本的梯形网格会变成真正的等分矩形网格 —— 这正是我们要的。
    """
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    return rgb.transform(
        size,
        Image.QUAD,
        data=quad.to_pixels(*img.size),
        resample=Image.BICUBIC,
    )


# --------------------------------------------------------------------------- #
# 已量好的区域
# --------------------------------------------------------------------------- #
# 量自 1920×1080 的 Steam 客户端截图（实测），可直接用。

#: 13 张固定手牌。实测 (162,617)-(958,705)，pitch ≈ 61.3px。
#: 逐张切：SELF_HAND_13.cell(i, 0, 13, 1)
SELF_HAND_13 = Rect(0.1266, 0.8569, 0.6227, 0.1222)

#: 摸到的那一张，独立摆在右边。实测 (984,617)-(1039,705)。
#: ⚠️ 与 13 张之间有 26px 空隙 —— 绝不能用 14 等分去切。
#: 顺带：这块有牌 == 轮到我打牌了。
SELF_DRAWN = Rect(0.7688, 0.8569, 0.0453, 0.1222)


# --------------------------------------------------------------------------- #
# 区域定义 —— 来自 data/calibration/area/ 的四边形标注
# （scripts/calibration/read_areas.py 提取四角）
# --------------------------------------------------------------------------- #
# 为什么用 Quad 而不是 Rect：副露区是贴着牌画的斜框，用外接矩形会把框外的
# 玩家头像一起圈进来（实测上家头像被当成了一张牌）。
#
# 命名：SELF=自家  RIGHT=下家  TOP=对家  LEFT=上家

SELF_HAND_AREA = Quad(ul=(0.1198, 0.8370), ll=(0.1198, 0.9907), lr=(0.8266, 0.9907), ur=(0.8266, 0.8370))
SELF_MELD_AREA = Quad(ul=(0.2964, 0.8204), ll=(0.2964, 0.9815), lr=(0.9505, 0.9815), ur=(0.9505, 0.8204))
SELF_RIVER_AREA = Quad(ul=(0.3901, 0.4880), ll=(0.3901, 0.7657), lr=(0.6177, 0.7657), ur=(0.6177, 0.4880))
SELF_SCORE_AREA = Quad(ul=(0.4714, 0.4250), ll=(0.4714, 0.4648), lr=(0.5286, 0.4648), ur=(0.5286, 0.4250))

RIGHT_MELD_AREA = Quad(ul=(0.7562, 0.0315), ll=(0.8203, 0.5120), lr=(0.9042, 0.5046), ur=(0.8057, 0.0222))
RIGHT_RIVER_AREA = Quad(ul=(0.5859, 0.2417), ll=(0.5927, 0.5343), lr=(0.7708, 0.5231), ur=(0.7417, 0.2407))
RIGHT_SCORE_AREA = Quad(ul=(0.5312, 0.3574), ll=(0.5312, 0.4259), lr=(0.5563, 0.4259), ur=(0.5563, 0.3574))

TOP_MELD_AREA = Quad(ul=(0.2115, 0.0250), ll=(0.1990, 0.1111), lr=(0.6458, 0.1157), ur=(0.6427, 0.0241))
TOP_RIVER_AREA = Quad(ul=(0.4047, 0.1037), ll=(0.3995, 0.2796), lr=(0.6036, 0.2759), ur=(0.5948, 0.1065))
TOP_SCORE_AREA = Quad(ul=(0.4724, 0.3222), ll=(0.4724, 0.3620), lr=(0.5276, 0.3620), ur=(0.5276, 0.3222))

LEFT_MELD_AREA = Quad(ul=(0.1422, 0.1944), ll=(0.0292, 0.8907), lr=(0.1187, 0.9194), ur=(0.2219, 0.2000))
LEFT_RIVER_AREA = Quad(ul=(0.2516, 0.2463), ll=(0.2208, 0.5398), lr=(0.4031, 0.5472), ur=(0.4188, 0.2454))
LEFT_SCORE_AREA = Quad(ul=(0.4453, 0.3593), ll=(0.4453, 0.4324), lr=(0.4703, 0.4324), ur=(0.4703, 0.3593))

# --------------------------------------------------------------------------- #
# 三家**暗牌手牌区**（2026-12-13，用户在截图上用红线圈出，再用
# scripts/calibration/quad_from_lines.py 自动量出四角）
#
# 为什么要四边形：上下家是**斜着的平行四边形**，还带透视（越靠近观察者牌越大，
# 实测同一列牌距从 17px 变到 23px）。用矩形框裁一定带脏：
# 上家的框会圈到左上角那块 UI 白块，下家的会圈到副露的牌。
#
# 四个约定（三家一致，历史细节见 docs/archive/OPP_TSUMOGIRI.md §1）：
#   · 长边贴紧牌列，两端各留约 1.5 个牌距，把**摸牌位**包进来；
#   · 手牌只会**减少**（副露），锚定端固定 → 按"13 张 + 摸牌"的最大范围框，
#     缩小的手牌一定还在里面；
#   · **摸牌在 ul 那一端**（对家=屏幕左侧；上下家=牌列上端）；
#   · 顺序仍是 ul→ll→lr→ur 绕一圈（Quad 的硬约定）。
# --------------------------------------------------------------------------- #
TOP_HAND_AREA = Quad(ul=(0.3406, 0.0102), ll=(0.3385, 0.0972),
                     lr=(0.6984, 0.0944), ur=(0.7000, 0.0111))
LEFT_HAND_AREA = Quad(ul=(0.1823, 0.0556), ll=(0.0755, 0.6120),
                      lr=(0.1255, 0.6546), ur=(0.2203, 0.0685))
RIGHT_HAND_AREA = Quad(ul=(0.7958, 0.1574), ll=(0.9000, 0.7806),
                       lr=(0.9479, 0.7667), ur=(0.8344, 0.1611))

DORA_AREA = Quad(ul=(0.0109, 0.0472), ll=(0.0109, 0.1343), lr=(0.1573, 0.1343), ur=(0.1573, 0.0472))
ROUND_AREA = Quad(ul=(0.4708, 0.3574), ll=(0.4708, 0.4361), lr=(0.5318, 0.4361), ur=(0.5318, 0.3574))
SEAT_WIND_AREA = Quad(ul=(0.4151, 0.4491), ll=(0.4151, 0.5028), lr=(0.4469, 0.5028), ur=(0.4469, 0.4491))
HONBA_AREA = Quad(ul=(0.1250, 0.1315), ll=(0.1250, 0.1796), lr=(0.1474, 0.1796), ur=(0.1474, 0.1315))
RIICHI_STICK_AREA = Quad(ul=(0.0500, 0.1250), ll=(0.0500, 0.1824), lr=(0.0833, 0.1824), ur=(0.0833, 0.1250))


# --------------------------------------------------------------------------- #
# 旧的单区域 ROI（牌河整体用，保留给 detect 的快速测试）
# --------------------------------------------------------------------------- #
SELF_RIVER_ROI = Rect(0.3922, 0.4681, 0.2320, 0.2292)
TOP_RIVER_ROI = Rect(0.4063, 0.1319, 0.1930, 0.1806)
LEFT_RIVER_ROI = Rect(0.2630, 0.2361, 0.1536, 0.3037)
RIGHT_RIVER_ROI = Rect(0.5762, 0.2500, 0.1500, 0.2778)
DORA_ROI = Rect(0.7422, 0.0139, 0.1156, 0.1250)


# --------------------------------------------------------------------------- #
# 量取流程
# --------------------------------------------------------------------------- #
# 一次只量一个区域，别贪。
#
#   ① 存一张牌局截图（跑之前先把雀魂切到前台）
#        python -c "from PIL import ImageGrab; ImageGrab.grab(all_screens=False).save('out/shot.png')"
#
#   ② 点选测量（推荐，最省事）
#        python tools\pick.py --img out\shot.png
#      左键点"左上角"、"右下角"，终端会打印：
#        Rect(0.4031, 0.4597, 0.1875, 0.1514)    # 像素 (...)  WxH
#      复制粘进上面，取消注释。
#
#   ③ 或者用包围盒测量（牌面整齐的区域用这个更准）
#        python tools\probe.py --img out\shot.png --no-map --box X0 Y0 X1 Y1
#
#   ④ 画出来看准不准
#        python calibrate.py --img out\shot.png --grid
#      打开 out/calib.png 对着看。偏了就回去改数字，再跑 ④。通常 2~3 轮。
#
#   ⑤ 量四个牌河时改用四边形模式（L06c 才会用到结果，先量着）
#        python tools\pick.py --img out\shot.png --quad
#
# 三个提醒：
#   · 一次只调一个区域。同时改三个，画歪了不知道是谁的错。
#   · 相信测量，不要相信直觉。手牌中心在 x=561 而不是 640，那就是对的。
#   · 牌河要量"完整 6×3 区域"，不是"当前打出的那几张"。
