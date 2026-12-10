"""几何层：归一化坐标。

核心思想（本项目最重要的一条设计约束）
------------------------------------
**所有 ROI 都用 0..1 的归一化坐标定义，永远不要写死像素。**

原因：雀魂窗口大小随便拖，笔记本 1920x1080、外接 2560x1440、
用户开 125% 缩放——像素坐标全都不一样。但牌局 UI 的 **相对布局**
是不变的（手牌永远在下方居中的那 45% 宽区域里）。

写死像素 = 每换一个分辨率就要重调一套坐标，等于项目死一半。
归一化坐标 = 一套定义跑所有分辨率，这是能长期维护的唯一做法。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    """归一化矩形，原点左上，x/y/w/h 全部是 0..1 的比例。"""

    x: float
    y: float
    w: float
    h: float

    # -- 基础换算 --------------------------------------------------------- #
    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """转成 (left, top, right, bottom) 像素坐标，供 Image.crop 使用。"""
        left = round(self.x * frame_w)
        top = round(self.y * frame_h)
        right = round((self.x + self.w) * frame_w)
        bottom = round((self.y + self.h) * frame_h)
        return (left, top, right, bottom)

    def px_size(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        left, top, right, bottom = self.to_pixels(frame_w, frame_h)
        return (right - left, bottom - top)

    # -- 组合 ------------------------------------------------------------- #
    def sub(self, rx: float, ry: float, rw: float, rh: float) -> "Rect":
        """在自身内部按 **相对自身的比例** 再切一块。

        例：hand.sub(0, 0, 1 / 14, 1) 取手牌区域里的第 1 张牌。
        """
        return Rect(
            self.x + rx * self.w,
            self.y + ry * self.h,
            rw * self.w,
            rh * self.h,
        )

    def cell(self, col: int, row: int, cols: int, rows: int) -> "Rect":
        """把自身当成 cols×rows 的网格，取第 (col, row) 格。

        牌河、副露、手牌全是规则网格，这个方法能消掉大量重复代码。
        """
        return self.sub(col / cols, row / rows, 1 / cols, 1 / rows)

    def inflate(self, dx: float, dy: float) -> "Rect":
        """向四周扩一点（比例单位），用于给识别框留余量。"""
        return Rect(self.x - dx, self.y - dy, self.w + 2 * dx, self.h + 2 * dy)

    def __str__(self) -> str:
        return f"Rect({self.x:.4f}, {self.y:.4f}, {self.w:.4f}, {self.h:.4f})"


# --------------------------------------------------------------------------- #
# 雀魂牌局布局（相对整个游戏画面）
# --------------------------------------------------------------------------- #
# 【当前状态：待标定】
#
# 下面这组数值是照雀魂标准布局估的，**还没有用真实截图校准过**。
# 标定流程（大约 15 分钟，M0 阶段第一件要做的事）：
#
#   1. 打开雀魂，进任意一局（或牌谱回放）
#   2. python step1_live.py  然后按 S 存图 -> out/raw_*.png
#   3. 用画图/PowerShell 量出每个区域左上角和右下角的像素坐标
#   4. 除以画面宽高，填回下面的常量
#   5. 重跑 step1_live.py，看格子是否精确卡在牌上
#
# 注意：标完把这整段注释删掉，写清"已按 1920x1080 客户区标定，
# 日期 YYYY-MM-DD"。不要让后人（包括三个月后的你）再被估计值骗一次。
# --------------------------------------------------------------------------- #

#: 自家手牌区域：13 张固定牌 + 1 张摸牌，摸牌与其余牌之间有间隙
SELF_HAND = Rect(0.272, 0.853, 0.456, 0.127)

#: 手牌区按 15 等分算（13 张 + 间隙占位 + 摸牌）
SELF_HAND_13 = SELF_HAND.sub(0.0, 0.0, 13 / 15, 1.0)
SELF_DRAWN = SELF_HAND.sub(13 / 15, 0.0, 2 / 15, 1.0)

#: 四家牌河。每家最多 18 张：自家/上家是 6 列 × 3 行，
#: 左家/右家旋转 90°，是 3 列 × 6 行（用 cell(col, row, 3, 6)）。
SELF_RIVER = Rect(0.358, 0.638, 0.284, 0.152)
TOP_RIVER = Rect(0.358, 0.212, 0.284, 0.152)
RIGHT_RIVER = Rect(0.792, 0.392, 0.098, 0.288)
LEFT_RIVER = Rect(0.110, 0.392, 0.098, 0.288)

#: 四家副露（鸣牌后亮出的牌组），贴在各自一侧的外缘
SELF_MELD = Rect(0.737, 0.822, 0.233, 0.070)
TOP_MELD = Rect(0.642, 0.132, 0.229, 0.070)
RIGHT_MELD = Rect(0.896, 0.388, 0.096, 0.264)
LEFT_MELD = Rect(0.008, 0.388, 0.096, 0.264)

#: 宝牌指示牌（牌山上方，最多 5 张）
DORA_INDICATORS = Rect(0.400, 0.138, 0.200, 0.045)

#: 中央信息区：剩余张数 / 场风 / 局数 / 本场 / 供托
CENTER_INFO = Rect(0.445, 0.430, 0.110, 0.130)

#: 四家点数（各自名牌旁的数字）
SELF_SCORE = Rect(0.745, 0.930, 0.110, 0.045)
RIGHT_SCORE = Rect(0.855, 0.690, 0.130, 0.045)
TOP_SCORE = Rect(0.560, 0.045, 0.110, 0.040)
LEFT_SCORE = Rect(0.015, 0.690, 0.130, 0.045)


#: 牌面宽高比（雀魂的牌是竖长方形）
#: 只在"从网格反推单张牌尺寸"时用，正常走 cell() 不需要它。
TILE_ASPECT = 0.70
