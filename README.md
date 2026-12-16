# majsoul-eye

雀魂（Mahjong Soul）牌局视觉识别项目：从屏幕/录像中重建可见牌局信息，最终为本地 Mortal 推理提供 mjai 事件流。

当前阶段不读取游戏内存、不注入进程，只做屏幕视觉识别。

## 当前已实现

- 窗口定位与截图：`majsoul_eye.capture`
- 局面区域切图：`majsoul_eye.vision.extract`
- 固定槽位牌河识别：`majsoul_eye.vision.river_grid`
  - 四家牌河 6×4 固定网格
  - 立直横置牌检测与转正
  - 37 类牌面 CNN（含赤五）
- 别家摸牌/打牌/摸切/手切/副露事件：`majsoul_eye.state.opp_events`
  - 跳过牌河动画误判
  - 跨座位像素候选去重
- 训练与验收脚本：`scripts/train_tile_cnn.py`、`tests/`

## 目录

```text
majsoul_eye/
├─ capture/       窗口、截图
├─ vision/        layout、detect、extract、tiles、tile_cls、river_grid
├─ state/         opp_motion、opp_events
├─ research/      尚未接入主链路的几何代码
└─ paths.py       共享路径

scripts/          活跃命令行工具
scripts/calibration/  ROI 标定辅助工具
assets/tiles/     37 张牌面素材
models/           训练好的权重（不进入 git）
tests/            当前回归测试
docs/             当前文档；历史方案在 docs/archive/
data/             本地视频、标定截图（不进入 git）
out/ probe/        本地采集/识别输出（不进入 git）
```

## 快速开始

### 1. 切一张当前画面

```powershell
python scripts\run.py
python scripts\run.py --img out\shot14.png
```

输出默认在 `out/extract/` 或项目根 `extract/`。

### 2. 识别四家牌河

```powershell
python scripts\river_grid.py --img out\shot14.png
```

默认输出到 `out/river_grid/<图像名>/`，包含：

- `canvas_<seat>.png`：拍平画布和槽位框
- `sheet_<seat>.png`：按弃牌顺序排好的核对图
- `summary.json`：占用率、top-k、置信度、`sideways`

不加载模型时回退模板匹配：

```powershell
python scripts\river_grid.py --img out\shot14.png --templates-only
```

### 3. 训练牌面 CNN

```powershell
python scripts\train_tile_cnn.py --samples 250 --epochs 15
```

权重默认保存到 `models/tile_cls.pt`。训练数据由 `assets/tiles/` 的牌面素材做几何/亮度/模糊增广生成。

### 4. 离线回放录像生成别家事件

```powershell
python scripts\probe_video.py --video "data\videos\雀魂麻將 2026-12-15 02-34-35 - Trim.mp4"
python scripts\opp_wall.py --dir probe\vid_1234b
python scripts\opp_review_sheets.py --dir probe\vid_1234b --out out\review_vid_1234b_cnn
```

## 测试

```powershell
python tests\test_opp_events.py
python tests\test_river_grid.py
python tests\test_tile_cnn.py
```

## 文档

- [牌河固定槽位与 CNN](docs/RIVER_GRID.md)
- [别家事件流](docs/OPP_EVENTS.md)
- [手牌动画实测](docs/ANIM.md)
- [历史方案](docs/archive/)

## 当前限制

- 别家事件流已经可用，但还没有完整接通自家事件、场况 OCR、立直/和牌/流局和 mjai 导出。
- 牌河 CNN 的真实局准确率还需要更多标注样本验证；低置信度槽位在核对图里标 `?`。
- 第四排槽位目前是从三排行距外推，极端长局需要用真实录像再校准。
- 模型推理当前依赖 PyTorch；后续可以导出 ONNX 去掉运行时依赖。

## 环境

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

项目使用 Python 3.13；Windows 上截图依赖 `ctypes`/GDI，其他系统需要替换采集层。
