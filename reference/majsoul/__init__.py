"""majsoul-eye：雀魂牌局视觉识别 + 本地 AI 决策建议。

模块划分（与 docs/ROADMAP.md 的里程碑一一对应）：

    win32      —— 最小 Win32 窗口查询，不依赖 pywin32
    capture    —— 采集层：把"屏幕的一块区域"变成 Frame
    geometry   —— 归一化坐标与 ROI 定义（换分辨率不用改代码）

当前处于 M0：只做采集，不做识别。
"""

__version__ = "0.1.0"
