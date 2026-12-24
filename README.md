# majsoul-eye

雀魂（Mahjong Soul）牌局视觉识别项目：从屏幕/录像中重建可见牌局信息，最终为本地 Mortal 推理提供 mjai 事件流。

当前阶段不读取游戏内存、不注入进程，只做屏幕视觉识别。

## 当前已实现

- 窗口定位与截图：`majsoul_eye.capture`
- 局面区域切图：`majsoul_eye.vision.extract`
- 自家手牌识别（暗手、独立摸牌、副露区）：`majsoul_eye.vision.own_hand`
- 场况读取（场风/局数/本场/供托/亲家/分数/宝牌指示牌）：`majsoul_eye.vision.field_reader`
- 固定槽位牌河识别：`majsoul_eye.vision.river_grid`
  - 四家牌河 6×4 固定网格
  - 立直横置牌检测与转正
  - 37 类牌面 CNN（含赤五）
- 四家新增弃牌的增量事件与牌名：`majsoul_eye.state.river_tracker`
- 自家摸牌/打牌与摸切/手切事件：`majsoul_eye.state.own_events`
- 自家/牌河/别家结构事件融合：`majsoul_eye.state.event_fusion`
- 流式融合与实时 Session：`majsoul_eye.state.streaming_fusion`、`live_session`
- 整帧事件源（自家 + 牌河，带槽位缓存）：`majsoul_eye.state.frame_stream`
- 别家结构曲线与流式摸切/手切判定：`majsoul_eye.state.opponent_stream`
- 统一帧运行时：`majsoul_eye.state.frame_runtime`
- 自动发牌帧检测与开局管理：`majsoul_eye.state.auto_round`
- 自家吃/碰/明杠与副露后强制手切：`majsoul_eye.state.call_stream`
- 立直横牌 → `reach/reach_accepted` 事件补全：`majsoul_eye.state.live_session`
- 整局验证报告与录像验证器：`majsoul_eye.reporting`、`scripts/validate_round.py`
- 相邻局头分数结算记录：`RoundReport.settlements`、`run_advisor.py --report`
- 单人荣和的分数/供托/立直推断：`reporting.infer_single_ron`
- 开局/换局/阻塞前最近帧采集：`majsoul_eye.frame_capture`
- 区域指纹缓存：牌河与自家手牌的逐帧视觉加速
  - 牌河签名阈值 0.5，避免遮挡帧把空槽读法缓存成稳定状态
  - 自家手牌签名阈值 0.6，布局残缺或低置信度时下一帧重新识别
  - 同一槽位清空后 2.5 秒内以同牌名恢复时按遮挡回弹处理，不重复发弃牌
- 开局判定：中央场况 OCR 的“余69”可在发牌完成时立即开局（不要求连续 0.35 秒干净帧）
- 真实素材适配：副露区按座位基准朝向分类、横置立直牌重分类、对家暗杠缺牌背兜底、
  吃碰杠后手牌基准重建范围限制、自家立直宣言牌与牌河独立 2 秒配对
- 和牌时识别牌桌上的大字“和”或“自摸”，流局等场景沿用暗手持续消失的判断。相邻局头自动生成分数结算。
- 报告：`committed_events` 记录真正提交给 Mortal 的事件（含暗杠、宝牌、立直展开事件），
  阻塞条目附带 `blocking_issues` 明细
- 真实对局前环境自检：`scripts/check_setup.py`
- 实时建议置顶 HUD：`majsoul_eye.ui`、`scripts/run_advisor.py`
- 局内日志置顶窗口：随 `run_advisor.py` 一起启动，实时显示开局/摸打/鸣牌/
  立直/宝牌/和牌/流局、Mortal 建议与暂停原因；`--no-log` 关闭
- 桌面启动入口：双击根目录 `启动雀魂眼.pyw`，无终端窗口；先跑
  `scripts/check_setup.py` 的全部环境自检（结果显示在日志窗口并写入
  `out/startup_check.log`，有 FAIL 弹窗并停止），再启动 HUD 与日志窗口
- 实时低延迟链路：
  - `MortalHost` 后台预热本地 Mortal 并在多局之间复用同一进程；OCR/牌面 CNN 在启动时预热
  - `StreamingFuser(eager=True)` 在事件配对完整时提前提交，不必固定等 2 秒稳定窗口
    （对家副露待解析、杠后宝牌读取窗口、未配对的鸣牌移除期间自动退回稳定窗口）
  - 别家弃牌摸切/手切判定：取证足够时提前给出（通常 0.25 秒左右），不再固定等满
    0.9 秒；遮挡导致证据不足时继续等到 1.7 秒再下结论，避免动画遮挡误报 tsumogiri 未知。
    上家弃牌后的吃碰建议和自家摸牌后的建议不再被这个窗口拖住
  - 自家手牌低置信度帧不参与状态确认；无法用一次摸牌/打牌解释的手牌跳变、
    处理之外的墙钟停顿超过 1.5 秒（线程被卡住/抓图挂起）时暂停本局，避免 Mortal 手牌与真实手牌错位
  - 牌河已见自家弃牌但手牌状态前后完全一致（4fps 漏掉极快摸切）时补出 tsumo+dahai；
    手牌区被动画遮挡、手牌事件晚到时，融合器给 `self_discard_missing_tsumogiri`
    额外宽限期，配对后事件时间取较早的牌河时刻
  - 开局快照拒绝低置信度/未知牌
  - 自家副露区横放牌（被鸣的那张）按裁切框宽高比旋转后分类，修掉横放 4m→C、
    赤 5s→5mr 这类错读；合并的吃/碰+打牌只要暗手少牌 + 牌河移除可唯一推断，
    副露区读数错一张也能继续解析
  - 非自家庄时干净发牌窗口很短，错过时在自家第一次行动前用场况 + 这一圈对手
    各一张弃牌 + 自家 13 张暗手补录开局（补录的对手摸牌为 `?`、摸切/手切按手切处理）
  - 中央风位亲家映射修正：左下自家、右下下家、右上对家、左上上家
- 对家副露区快照与吃碰明杠基础解析：`majsoul_eye.vision.meld_reader`、`call_stream.resolve_opponent_call`
  - 实时快照传入当前手牌稳定范围，剔除落进副露区的手牌白边/牌背
  - 暗杠只剩两张明牌也能读出（不再因 `<3` 丢弃）；吃碰允许一张未知或横置被叫牌
    读错，只在唯一解释时接受，存在歧义仍阻塞
- 对家吃/碰/明暗杠/加杠延迟解析接入运行时：`FrameRuntime` + `OpponentStreamTracker`
- 多张宝牌指示牌读取与新增跟踪：`majsoul_eye.vision.dora_reader`、`state.dora_tracker`
- 别家摸牌/打牌/摸切/手切/副露事件：`majsoul_eye.state.opp_events`
  - 跳过牌河动画误判
  - 跨座位像素候选去重
- 内部事件协议与 mjai 导出：`majsoul_eye.protocol`
- 本地 Mortal 子进程客户端与回放：`majsoul_eye.mortal`
- 训练与验收脚本：`scripts/train_tile_cnn.py`、`tests/`

## 目录

```text
majsoul_eye/
├─ capture/       窗口、截图
├─ vision/        layout、detect、extract、tiles、tile_cls、river_grid
│                  own_hand、classifier、field_reader
├─ state/         opp_motion、opp_events、river_tracker
├─ protocol/      events（内部事件与 RoundHeader）、mjai（导出与校验）
├─ mortal/        Mortal 子进程客户端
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

### 0. 双击启动（推荐，无终端）

双击项目根目录的 `启动雀魂眼.pyw`：它会自动换用
`.venv\Scripts\pythonw.exe`，以 `--self-check` 运行 `run_advisor.py`，
先自检环境再打开建议 HUD 与局内日志窗口。检查项与
`python scripts\check_setup.py` 相同；没有找到雀魂窗口仅 WARN，不阻止
启动。控制台等价写法：`python scripts\run_advisor.py --self-check`。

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

### 5. 识别自家手牌

```powershell
python scripts\own_hand.py --img out\shot12.png
```

输出 13 张暗手、独立摸牌，并把带识别标签的核对图写到
`out/own_hand/shot12.png`。

### 5.5 读取场况

```powershell
python scripts\field_reader.py --img out\shot14.png --json
```

实现和人工兜底说明见 [FIELD_READER.md](docs/FIELD_READER.md)。

### 5.6 整帧视觉监视

```powershell
python scripts\live_watch.py --video data\videos\模切手切.mp4 --seconds 9 --fps 4
```

打印自家摸打事件与四家新增弃牌牌名；实时窗口模式下省略 `--video`。
`--read-field` 可在首帧读取场况。别家结构事件尚未接入，所以该监视器暂不
直接调用 Mortal。

### 5.7 真实整局录像验证

```powershell
python scripts\validate_round.py --video data\videos\实战对局.mp4 `
  --start-seconds 102 --max-seconds 225 --fps 4 `
  --capture-frames 0 --out out\real_report_102_225.json
```

当前真实素材上的已验证片段（时间为 imageio 帧号/FPS）：

- 102–225 秒：E2 局完整从发牌到荒牌流局；自家在 197.64 秒得到立直建议，
  横置宣言牌为红 5p，之后立直成立并流局；共 19 条建议、无阻塞。
- 426–485 秒：右家 466.75 秒横置 3s 立直，随后荣和左家；结算推断
  `actor 1 ← actor 3`、立直者 `[1]`。
- 480–521 秒：左家 507.63 秒暗杠西风，0.005 秒后翻出宝牌 4p；
  随后左家再吃 5m，全部进入 `committed_events`，无阻塞。
- 225–315 秒自摸局和 311–424 秒长局也验证过连续建议与结算；主线回归以
  102–225、426–485、480–521 秒和全量测试为准。

补充：中心场况读取器现在同时输出 `remaining` 余牌数；`CleanStartDetector`
在干净帧上若读到余牌 69，可跳过 0.35 秒稳定等待直接开局。场况缺字段时按
0.25 秒重试，能抓住只有 0.5 秒的“余69”窗口。

### 6. 导出 mjai 与接入 Mortal

```powershell
python scripts\mjai_export.py --session tests\fixtures\golden_round.json --out out\mjai\golden_round.jsonl
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl --local-mortal --player 0
```

不带 `--mortal` 时只校验协议。项目已支持隔离的本地 Mortal 运行时：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_mortal.ps1
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl --local-mortal --player 0
```

细节和事件约定见 [MJAI.md](docs/MJAI.md)。

## 实战建议

悬浮窗按权重列出最多三项 Mortal 建议。每行用相同的大字号显示动作和权重，权重靠右对齐。权重由全部合法动作的 Q 值换算，表示模型的相对偏好，不能当作和牌率。候选多于三项时，显示的权重之和可能小于 100%。

吃碰会列出手牌和目标牌，例如“用 2m 3m 吃 1m”“用 3s 3s 碰 3s”。立直会预演宣言后要打的牌，例如“立直打 4p”。有机会副露但选择放弃时显示“跳过 3s”。普通的无操作回执不会触发提示。

## 实战诊断

发现立直漏报、摸切与手切判反等情况时，直接点悬浮窗右上角的 **保存报错**。
普通启动和诊断启动都可使用，无需等到程序自动报错。按钮显示“已保存”后，
局内日志会给出完整路径。默认保留点击前最近 40 帧，4 帧/秒时约 10 秒。
保存过程在后台进行，不暂停对局，也不修改已经提交的识别结果。

每次点击单独保存到 `majsoul-diag/out_<时间戳>/manual_<时间戳>/`。
`summary.txt` 记录近期事件和判断依据，`failure.json` 包含逐帧牌河、横置位置、
手牌、摸切判断、实际提交事件及悬浮窗内容，旁边是对应的游戏截图。
普通模式仅在点击后写入这组诊断文件。诊断模式额外保留跟踪器和缓存状态。
截图可能包含昵称，只保存在本机。可通过 `MAJSOUL_DIAG_RING_FRAMES` 调整帧数。

双击 [majsoul-diag/run_diag.bat](majsoul-diag/run_diag.bat) 启动带诊断的建议窗口。
每次运行在 `majsoul-diag/out_<时间戳>/` 下保存一份记录。

- `frames.jsonl` 按帧记录手牌、缓存、牌河槽位和识别事件。`river_slots` 每项依次为槽位号、牌名、置信度，`sideways_slots` 单独列出各家判为横置的槽位号。
- `failure_*/summary.txt` 和 `failure_*/failure.json` 记录阻塞原因，旁边的截图用于核对阻塞前的画面。采集停顿时只能保存停顿前已采到的帧。
- 正常退出后，`out/advisor_report.json` 中的 `committed_events` 可核对实际提交顺序，`consumed` 记录吃碰杠用掉的牌。默认启动诊断时还会把本次报告复制到对应的诊断目录，避免下一次运行覆盖它。显式指定 `--report` 时仅写入指定位置。

截图可能包含玩家昵称。诊断输出默认不进入版本库。

## 测试

```powershell
$env:PYTHONIOENCODING='utf-8'
Get-ChildItem tests -Filter 'test_*.py' | Sort-Object Name | ForEach-Object {
    & .\.venv\Scripts\python.exe $_.FullName
}
```

实战问题回归在 `tests/test_diag_regressions.py`，可独立运行，无需对局截图。
单个测试也可以直接运行，例如：

```powershell
.\.venv\Scripts\python.exe tests\test_auto_round.py
```

## 文档

- [牌河固定槽位与 CNN](docs/RIVER_GRID.md)
- [别家事件流](docs/OPP_EVENTS.md)
- [内部事件、mjai 与 Mortal](docs/MJAI.md)
- [场况读取](docs/FIELD_READER.md)
- [实时建议 HUD](docs/HUD.md)
- [历史方案](docs/archive/)

## 当前限制

- 真实整局整帧录像已验证到 Mortal 建议：开局、自家/对家吃碰明杠、暗杠、
  宝牌、立直、荣和、荒牌流局、结算与自动换局均有实测片段；HUD 已接入。
- 立直宣言牌被鸣/被荣而导致立直不成立时，目前仍会按横置牌补 `reach_accepted`，
  尚未接入撤回或抑制逻辑；当前已验证的是立直成立后的流局与荣和。
- 和牌宣告按现有录像的字形匹配。不同皮肤或漏帧可能导致漏检，届时仍会根据暗手持续消失结束本局。
  分数结算依靠相邻局头推断，尚未读取结算页上的役种。
- 中途全屏设置菜单等遮挡会结束本局，之后要等到下一局开局（干净发牌或
  自家第一次行动前的补录）重新开始。
- 实时建议的轮次内延迟在录像 4fps 回放下约 0.25–0.5 秒（别家弃牌的摸切/手切
  判定在证据足够时提前给出，遮挡时仍按 0.9 秒窗口兜底）；首次启动需要预热
  OCR/牌面 CNN 和本地 Mortal（数秒，只发生一次），之后每局复用已预热的进程。
  遇到对家副露解析、杠后宝牌读取等需要等待的帧，仍会回退到 2 秒稳定窗口。
- 只在自家第一次行动前补录开局；中途接管（已经打过牌）或已经有鸣牌的牌局
  仍要等到下一局干净发牌。补录的对手摸牌牌名和摸切/手切是未知的，按 `?` 和
  手切写入，报告中 source 为 `late_start`。
- 牌河 CNN 的真实局准确率还需要更多标注样本验证；低置信度槽位在核对图里标 `?`。
- 第四排槽位目前是从三排行距外推，极端长局需要用真实录像再校准。
- 模型推理当前依赖 PyTorch；后续可以导出 ONNX 去掉运行时依赖。

## 环境

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

主项目使用 Python 3.13；Windows 上截图依赖 `ctypes`/GDI，其他系统需要替换采集层。
本地 Mortal 使用 `.vendor/python312` 隔离运行时，由 `scripts\setup_mortal.ps1`
安装，主项目环境不需要安装 Mortal 的原生扩展。
