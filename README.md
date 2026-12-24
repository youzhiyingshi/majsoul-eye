# 雀魂眼 · majsoul-eye

Windows 桌面端的雀魂四人麻将画面识别工具。程序通过屏幕截图跟踪摸打、副露、立直和宝牌变化，将识别出的事件交给本地 Mortal，并在悬浮窗中显示最多三项建议及各自权重。程序不读取游戏内存，也不会自动操作游戏。

## 使用前必看

**请使用原版蓝色桌布、黄色牌背和默认牌面。雀魂必须在前台，整个牌桌都要清晰可见。**

| 项目 | 要求 |
| --- | --- |
| 客户端 | 推荐 Windows Steam 版雀魂。浏览器版不在窗口识别的支持范围内 |
| 游戏画面 | 程序检测到的雀魂窗口必须为 **1920 × 1080**。以启动自检显示的尺寸为准 |
| 桌布 | **原版蓝色桌布**，请关闭桌布皮肤 |
| 牌背 | **黄色牌背**，其他颜色会影响对手手牌跟踪及摸切、手切判定 |
| 牌面 | **默认牌面**，请关闭自定义牌面和替换素材 |
| 前台与遮挡 | 不要最小化、切到后台或让窗口超出屏幕。收起聊天、弹窗、录屏控件和诊断控制台，避免遮挡牌河、手牌及中央分数区 |
| 启动时机 | 在发牌前启动，等自检和预热完成。中途启动可能需要等到下一局 |

本工具适合个人研究和牌谱复盘。请遵守游戏平台和赛事规则，仅在允许使用辅助工具的场景中使用。识别可能出错，建议和权重仅供参考。

## 首次安装

准备 Windows x64、带有 Tkinter 的 64 位 Python 3.12 和 Git。下载或克隆完整项目，在项目根目录打开 PowerShell，依次执行以下命令。

### 1. 安装识别环境

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果默认下载源过慢，可以改用以下镜像安装相同的依赖。两种安装方式任选一种即可。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

项目已固定使用 `rapidocr-onnxruntime==1.2.3`。从旧版升级时，请先关闭程序，在原项目目录重新执行上面的 `pip install -r requirements.txt` 命令。无需删除虚拟环境或重新训练已有的牌面模型。

### 2. 使用随附的牌面模型

**无需自行训练。** 从 GitHub 克隆或下载并解压完整项目后，程序会自动加载 `models/tile_cls.pt`（约 1 MB），用于识别 37 种牌面。确认文件存在后，直接继续第 3 步安装 Mortal。

旧版用户如果曾自行训练同名模型，请先将原文件移到项目外备份，再更新代码，以免 Git 因文件冲突中止更新。缺少随附模型时，请重新下载完整项目。

<details>
<summary>开发者可选：训练另一份模型</summary>

```powershell
.\.venv\Scripts\python.exe scripts\train_tile_cnn.py --samples 250 --epochs 15 --out models/tile_cls_local.pt
```

该命令将训练结果另存为 `models/tile_cls_local.pt`，保留默认模型。

</details>

### 3. 安装本地 Mortal 并自检

安装脚本需要联网，会下载独立的 Python 运行环境、CPU 版 PyTorch、[Mortal 适配器](https://github.com/shinkuan/Akagi-MjaiBot-Mortal) 和 [S42 权重](https://huggingface.co/haor/Mortal-S42)，保存在 `.vendor/`。请先查看脚本并确认接受其第三方下载来源。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_mortal.ps1
.\.venv\Scripts\python.exe scripts\check_setup.py
```

打开雀魂后再自检，方便核对窗口尺寸。出现 `FAIL` 时先处理失败项。未找到窗口或尺寸不符可能只显示 `WARN`，但会影响实际采集。

请确认自检中有以下两项。OCR 自检会在内存中生成测试分数，分别运行整图和单行识别。无需下载任何私人截图，也无需准备 `out/shot12.png`。

```text
[PASS] 牌面 CNN 模型可加载
[PASS] RapidOCR 1.2.3 场况整图和单行数字实测通过
```

如果出现 `text_detector` 属性错误或 OCR 自检失败，桌面启动器会停止启动。请在项目根目录执行以下命令，然后重新打开程序。

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps rapidocr-onnxruntime==1.2.3
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_setup.py
```

自检通过后，从四人牌谱的东一局发牌前开始正常播放。日志应显示开局、庄家和四家分数。若仍在等待，请在发牌完成时点击“保存报错”，并保留启动日志。OCR 自检只验证本机推理功能，窗口遮挡、画面尺寸和牌面设置仍会影响实际识别。

## 日常使用

1. 按上表设置雀魂，双击根目录的 **启动雀魂眼.pyw**。
2. 等待自检完成，将雀魂切回前台，确保牌桌没有遮挡。悬浮窗和日志窗口可移到不挡牌的位置。
3. 从新一局发牌开始观察。日志会显示摸打、吃碰杠、立直和暂停原因。悬浮窗列出候选动作及权重，立直建议包含弃牌，吃碰建议包含使用的牌。放弃副露显示为“跳过”。

截图在独立线程运行，主屏优先使用 DXcam，跨屏、副屏或 DXcam 未返回新画面时尝试 MSS，最后回退到 Pillow。升级后请重新安装 requirements.txt 中的依赖。默认目标为每秒 4 至 6 帧，发现高置信度摸牌时会临时加快下一次截图。需要固定为每秒 4 帧时，可用以下命令代替双击启动。

```powershell
.\.venv\Scripts\python.exe scripts\run_advisor.py --self-check --fps 4
```

根目录的 `run.bat` 用于画面切图调试。日常运行请使用上面的桌面入口。

## 排查问题

| 现象 | 建议操作 |
| --- | --- |
| 一直等待开局 | 核对窗口尺寸、桌布、牌背和牌面，保持前台并等到下一次完整发牌 |
| 牌谱快进后暂停 | 跳巡或切换视角可能丢失摸打顺序。回到一局发牌前，按正常速度播放 |
| 采集停顿或弃牌无法配对 | 关闭遮挡牌桌的窗口，减少高负载后台任务。事件不完整时程序会暂停本局，等待下一局 |
| 立直、摸切或副露识别错误但没有报错 | 尽快点击悬浮窗的 **保存报错**，备注座位、牌名及实际动作 |
| 启动失败 | 查看 `out/startup_check.log` 或在 PowerShell 中重新运行自检命令 |

要自动记录异常，双击 `majsoul-diag/run_diag.bat` 启动诊断版，避免与普通版同时运行。最小化诊断控制台并保持雀魂在前台。诊断记录保存在 `majsoul-diag/out_*/`。

开局识别按四人场总计 100000 点校验，包含供托。只有一家分数未读全时，程序会结合其他三家分数、供托和缺失位置的数字画面复核。零分需要可见的零字轮廓。若出现 `visible_tile_overflow`，表示程序在提交前发现同种牌超过四张（含赤牌），本局会暂停并在诊断版保存现场。

**分享诊断文件前请检查截图和日志。** 其中可能包含昵称、对局信息或其他窗口内容。请只提供必要片段并先打码。

### 排查提示延迟和换局问题

诊断版悬浮窗底部会显示采集和处理帧率、主进程 CPU 和内存、各区域识别耗时及最近一次建议延迟。普通版不启用性能监控。

遇到提示慢时，等建议出现后点击 **保存报错**。如果换局后一直没有提示，在下一局发牌结束时再保存一次。双击悬浮窗正常退出后，到对应的 `majsoul-diag/out_*/` 目录查看以下文件。

| 文件 | 内容 |
|---|---|
| `performance_summary.json` | 各项耗时的均值、中位数、P95 和最大值，以及记录丢失数 |
| `performance.jsonl` | 逐帧记录、事件等待原因、每次 Mortal 通信耗时和界面更新时间 |
| `failure_*/failure.json` | 会话异常暂停时自动保存一次，包含原因、待确认弃牌和近期记录。同目录有可用截图和 `summary.txt` |
| `manual_*/failure.json` | 手动保存的画面及其对应的性能数据，保存在每条记录的 `performance` 字段 |

只排查速度时可以先分享前两个文件，无需发送截图。具体计时口径见[性能监控说明](docs/HUD.md#诊断版性能监控)。

## 开发与文档

- `majsoul_eye/` 包含屏幕采集、视觉识别、事件处理、Mortal 通信和界面。
- `scripts/` 包含启动、自检、模型训练、标定和录像验证工具。
- `assets/` 包含牌面素材与和牌提示模板。部分 `tests/` 测试依赖本地录像或已安装的 Mortal。
- [悬浮窗与运行参数](docs/HUD.md) · [场况识别](docs/FIELD_READER.md) · [牌河识别](docs/RIVER_GRID.md) · [对手动作](docs/OPP_EVENTS.md) · [MJAI 与 Mortal](docs/MJAI.md)

开发时请将个人截图、录像、诊断记录、虚拟环境和额外训练的权重留在本地。第三方工具、模型和游戏素材的使用与分发请遵循各自的授权条件。
