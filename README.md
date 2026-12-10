# majsoul-eye

雀魂（Mahjong Soul）牌局视觉识别 + 本地 AI 实时决策建议。

用屏幕截图看牌局，自己重建局面，交给本地跑的 Mortal 类模型算，把建议画回屏幕上。
不注入进程、不读内存、不碰网络协议——**纯视觉**。

---

## 怎么学

**代码由你自己写。** 这个仓库里有两类东西：讲义和验收脚本（我写），
以及参考实现（写完再看）。

1. 打开 [lessons/README.md](lessons/README.md) 看课程契约和课表
2. 从 [lessons/L01_screenshot.md](lessons/L01_screenshot.md) 开始
3. 每课写完跑 `python tests/tNN_*.py`，全绿才往下走

---

## 目录结构

```
majsoul-eye/
├── screenshot.py      ← L01 你要写的（现在还不存在）
├── lessons/           讲义
│   ├── README.md      课程契约 + 课表
│   └── L01_screenshot.md
├── tests/             验收脚本（别改）
│   └── t01_screenshot.py
├── reference/         参考答案（写完再看！）
│   ├── majsoul/
│   │   ├── win32.py       Win32 窗口查询
│   │   ├── capture.py     Frame / Capture / FpsMeter
│   │   └── geometry.py    归一化坐标 + 雀魂布局常量
│   ├── step0_capture.py   完整环境验证
│   ├── step1_live.py      完整实时预览（L05 的参考答案）
│   └── screenshot_answer.py   L01 答案
├── docs/
│   ├── ROADMAP.md     12 周施工计划
│   └── CPP2PY.md      C++ 程序员学 Python 的最小路径
├── out/               你的截图输出（已被 git 忽略）
└── requirements.txt
```

`reference/step1_live.py` 现在就能跑，用来偷看"目标是长什么样"：

```powershell
cd reference
python step1_live.py --duration 10
```

（但它 import 的是 `majsoul` 包，所以要在 `reference/` 目录下跑。）

---

## 三条不可违反的设计约束

**1. 坐标永远归一化。**
所有 ROI 用 0..1 的比例，代码里不出现任何像素数字。
雀魂窗口会被拖动、分辨率会变、用户可能开 125% 缩放——写死像素的项目活不过一个月。

**2. 识别层不认识"牌局"，只认识"像素块"。**
`capture.py` 不知道什么是手牌，`geometry.py` 不知道什么是牌。
识别和局面重建是两件事，混在一起以后没法单独测。

**3. 每个模块都要能单独跑、单独验。**
`python -m majsoul.geometry` 能打印坐标，`step1_live.py` 能看采集，
M1 之后会有 `tools/check_tiles.py` 单独验牌面识别精度。
不能单独验证的模块 = 出了问题没法定位。

---

## 施工纪律（新手最容易违反的五条）

1. **每一步都要有一个能看见的结果。** 写两天没跑过的东西，第三天一定不知道哪错了。
2. **先写验证方法，再写功能。** "怎么知道它对了" 比 "怎么让它对" 更重要。
3. **一次只改一个变量。** 改了三处然后好了，你并不知道是哪处起的作用。
4. **把出错样本存下来。** 识别错的那一帧自动存到 `out/fail/`，攒够 200 张后你会感谢自己。
5. **用 git，每个里程碑打 tag。** `git tag m0-done`，回退成本从 3 小时变成 3 秒。

---

## 环境

- Python 3.13（本机 `D:\python\python.exe`）
- 已装：numpy 2.2.5 / pillow 11.2.1 / onnxruntime 1.31.1
- 待装：opencv-python（M1）、torch（M3）、PySide6（M4）
- 显卡：RTX 4070 Laptop 8GB（推理够用，微调模型也够）

装依赖：

```bash
python -m pip install -r requirements.txt
# 国内网络慢：加 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 已知限制

- **BitBlt 抓不到被遮挡的窗口。** 雀魂必须在前台可见。要后台抓帧得换 DXGI/WGC。
- **客户区必须 16:9。** 非 16:9 时归一化坐标会拉伸失真，`step0_capture.py` 会警告。
- **只支持四麻。** 三麻布局和规则都不同，后面单独处理。
