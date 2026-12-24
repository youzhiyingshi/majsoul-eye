# 内部事件、mjai 与本地 Mortal

这一层负责把视觉识别结果变成 Mortal 能消费的事件流。当前完成了协议、
导出器和 Mortal 子进程客户端，视觉端已经能产出自家手牌、四家新增弃牌
牌名；场况读取、稳定前缀融合和事件级实时 Session 已接通。真实整局整屏
录像已跑通到 Mortal 建议，并覆盖对家吃碰明杠/暗杠、宝牌、立直、荣和、
荒牌流局与结算换局。

## 真实录像验证（2026-12-17）

素材：`data/videos/实战对局.mp4`（1920×1080，27.91fps；以下时间均为
imageio 帧时间）。使用 `scripts/validate_round.py --fps 4`：

- 102–225 秒：E2 局从发牌自动开局；自家在 197.64 秒得到 `reach` 建议，
  横置宣言牌为红 5p，之后立直成立并荒牌流局；共 19 条建议、无阻塞。
- 426–485 秒：E4 局，右家 466.75 秒横置 3s 立直，随后荣和左家；
  结算推断为 `actor 1 ← actor 3`、立直者 `[1]`，无阻塞。
- 480–521 秒：E4 局，左家 507.632 秒暗杠西风，507.637 秒翻出新宝牌 4p；
  随后左家再吃 5m。`committed_events` 中可见 `ankan`、`dora`、`chi`，
  无阻塞。
- 当前全量 33 组 `tests/test_*.py` 全部通过，`compileall` 通过。

“立直失败”在已验证素材中表现为立直成立后流局未和；立直宣言牌被鸣或被荣
而导致立直不成立的反证情况仍未接入（见文末限制）。

## 座位约定

座位固定，不随局数、自风或亲家变化：

| actor | 视角位置 | 座位名 |
|---:|---|---|
| 0 | 屏幕下方 | `self` |
| 1 | 屏幕右侧（自己的下一家） | `right` |
| 2 | 屏幕上方 | `top` |
| 3 | 屏幕左侧（自己的上一家） | `left` |

这与 Mortal 以自己为 player 0 时的 actor id 一致。亲家写进
`start_kyoku.oya`，每局换庄不改变 actor。

## 内部事件

`majsoul_eye.protocol.events` 定义 `RoundHeader`、`Event`：

```json
{
  "round": {
    "bakaze": "E",
    "kyoku": 1,
    "honba": 0,
    "kyotaku": 0,
    "oya": 0,
    "scores": [25000, 25000, 25000, 25000],
    "dora_marker": "9m",
    "tehais": [
      ["1m", "..."],
      ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
      ["..."],
      ["..."]
    ]
  },
  "events": [
    {"kind": "tsumo", "actor": 0, "pai": "6s"},
    {"kind": "dahai", "actor": 0, "pai": "F", "tsumogiri": false}
  ]
}
```

- 动作类型直接使用 mjai 名称：`tsumo`、`dahai`、`chi`、`pon`、
  `daiminkan`、`ankan`、`kakan`、`reach`、`reach_accepted`、`dora`、
  `hora`、`ryukyoku`、`end_kyoku`、`end_game`。
- 旧的 `draw` / `discard` 会自动归一化成 `tsumo` / `dahai`。
- 对家暗手和对家摸到的牌使用 `?`；打出的牌必须是真实牌名。
- 自家起手、自家摸牌必须是真实牌名。条件不满足时导出器直接报错，
  不用猜测值填进 Mortal。
- 副露可以根据时间线上最近一次弃牌自动补 `target`；没有可参考的弃牌
  或吃牌来源不是上家时直接报错。明杠/暗杠/加杠的类型和 `consumed`
  由视觉端给出，协议层不猜。

## 导出与校验

```powershell
python scripts\mjai_export.py --session tests\fixtures\golden_round.json --out out\mjai\golden_round.jsonl
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl
```

第二条命令不带 `--mortal` 时只做协议校验并打印事件类型统计。

## 接本地 Mortal

Mortal 以 stdin/stdout JSON Lines 交互。命令形式为：

```text
<mortal 可执行文件> <player_id> [附加参数...]
```

以自家为观察视角时 `player_id` 是 `0`：

```powershell
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl `
  --mortal C:\tools\mortal.exe --player 0 --actions-out out\mjai\actions.jsonl
```

Docker/WSL 或带权重参数的启动方式，用一个小包装脚本固定命令，再把这个
包装脚本路径传给 `--mortal`。

### 本机隔离运行时

项目已经在 `.vendor/` 下准备好了可复现的本地路径（该目录不进入 git）：

- `.vendor/python312`：隔离的 Python 3.12 嵌入式运行时；
- `.vendor/mortal-akagi`：Mortal 模型定义、预编译 `libriichi` 和 torch 推理代码；
- `.vendor/mortal-s42.pth`：Mortal-S42 权重，本地启动器默认优先使用它。

重新安装或换机器时运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_mortal.ps1
```

脚本默认下载 Python 3.12、torch CPU、预编译扩展和 Mortal-S42；只需要验证
管线时用 `-SkipS42`，启动器会退回随适配仓库附带的轻量测试权重。

直接用项目内启动器回放：

```powershell
python scripts\mortal_replay.py --mjai out\mjai\golden_round.jsonl `
  --local-mortal --player 0
```

`mortal_local.cmd` 会调用 `scripts/mortal_local_bot.py`，按官方 `mortal.py`
的单行事件协议工作。指定其他兼容权重：

```powershell
$env:MAJSOUL_EYE_MORTAL_WEIGHT = "D:\weights\mortal.pth"
python scripts\mortal_replay.py --mjai out\mjai\non_tenpai.jsonl `
  --local-mortal --player 0
```

本机实测：S42 模型冷启动约 3.4 秒，常驻进程第二次决策约 0.15 秒（CPU，
40 层 ResNet）；不带 S42 时使用随附的 42 张量测试权重，只适合验证链路。
模型的 `start_game`、行动批次、`reach` 两步交互和隐藏牌 `?` 都沿用
libriichi 的 mjai 语义。

`majsoul_eye.mortal.MortalProcess` 还支持常驻用法：

```python
from majsoul_eye.mortal import MortalProcess

with MortalProcess([r"C:\tools\mortal.exe", "0"]) as mortal:
    mortal.send_many(start_and_history)       # 截至当前可行动点
    action = mortal.ask([{"type": "tsumo", "actor": 0, "pai": "6s"}])
    # action: {"type": "dahai", "pai": "6m", "actor": 0, ...}
```

`ask()` 只发送一批到可行动点的事件并读一个响应；整份日志用
`run_batch()` 或回放脚本。

## 自家手牌

```powershell
python scripts\own_hand.py --img out\shot12.png --json
```

输出 13 张暗手、独立摸牌和副露区的识别结果，并写出带框的核对图
`out/own_hand/<图像名>.png`。直接调用：

```python
from PIL import Image
from majsoul_eye.vision import own_hand

obs = own_hand.read_own_hand(Image.open("out/shot12.png").convert("RGB"))
obs.hand_tiles   # 13 张暗手
obs.drawn.label  # 独立摸牌；None 表示当前没有摸牌位
obs.low_confidence
```

分类器默认加载 `models/tile_cls.pt`，没有模型时回退模板匹配。低于 0.55
的牌在核对图里标成 `?`。长稳用法是传入一个预先加载好的
`classifier`，避免每帧重新读权重。

## 四家弃牌增量事件

`majsoul_eye.state.river_tracker.RiverTracker` 接收每帧
`river_grid.read_river_grid()` 的结果，按槽位稳定性去抖，产出
`kind="dahai"` 的 `Event`，带真实牌名、座位和置信度。

- 起始画面连续稳定若干帧只建立基线，不把已有牌河当新事件。
- 槽位被鸣走只更新占用，不撤销历史事件。
- 单帧遮挡/掉牌不会产生事件。
- 一次稳定多出多个槽位时不拆成多条打牌，记入 `resyncs` 并更新基线。
- 同一槽位牌名更正只记入 `corrections`，不重复出弃牌事件。

```python
from majsoul_eye.state.river_tracker import RiverTracker

tracker = RiverTracker(min_stable_frames=2)
while capturing:
    grids = river_grid.read_river_grid(frame, classifier=clf)
    events = tracker.update(grids, t=now, frame=idx)
```

这一步的 `Event.tsumogiri` 为空，需要后续和手牌动作/结构事件融合后补上。

## 自家摸打事件

`majsoul_eye.state.own_events.OwnHandTracker` 从逐帧 `OwnHandObservation`
推导 `tsumo` / `dahai`：

- 没有摸牌位 → 出现独立摸牌：`tsumo`。
- 摸牌位消失且暗手少一张：暗手集合没变是摸切，暗手少了另一张牌是手切。
- 暗手一次少两张以上：记为副露候选，不伪造打牌事件。

稳定状态同时要求连续帧数（默认 2）和最短时间（默认 0.25s）。雀魂打牌动画
中间会出现 12 张的过渡画面；只用 2 帧去抖会把它提交成真实状态。录制回放时
可以按帧率调整 `min_stable_frames`，但时间阈值要覆盖当前动画时长（这份
录像上 0.30s 足够）。

```powershell
python scripts\self_video_events.py --video data\videos\模切手切.mp4
```

在这段 12 秒录像上，结果应为：

```text
t=5.67  tsumo  7m
t=6.66  dahai  4p  tsumogiri=False
```

也就是摸到 7m 后手切 4p，动画过渡帧没有造成误事件。

直接接入：

```python
from majsoul_eye.state.own_events import OwnHandTracker

own = OwnHandTracker()
events = own.update(obs, t=now, frame=idx)
```

## 多路事件融合

`majsoul_eye.state.event_fusion.fuse_events()` 把三路证据合成一条内部事件流：

- `own_events`：`OwnHandTracker` 的 `tsumo/dahai`，自带摸切/手切；
- `river_events`：`RiverTracker` 的四家 `dahai`，自带真实牌名；
- `opp_events`：现有 `opp_events.run_events()` 的别家 `draw/discard/meld`。

处理规则：

- 自家弃牌以手牌跟踪为主，和 self 牌河按时间一对一配对去重；牌名不一致时
  采用手牌结果、降置信度并记阻塞问题。自家配对使用独立
  `self_tolerance`（`StreamingFuser` 生产默认 2.0 秒），以容纳立直横牌的
  延迟；对手仍使用原来的 1 秒容差。
- 别家弃牌使用结构事件的 actor 与 `tsumogiri`，使用牌河事件的 `pai`。
- 别家摸牌统一写 `?`。
- 缺牌名、缺摸切判定、只有张数没有组成的副露都记入 `issues`；其中
  `blocking=True` 的问题表示该段事件流尚未达到完整送入 Mortal 的状态。

```python
from majsoul_eye.state.event_fusion import fuse_events

result = fuse_events(own_events, river_events, opp_events, tolerance=1.0)
for issue in result.blocking_issues:
    print(issue.kind, issue.message)
```

融合只做配对和字段合并，不补造信息。测试 `tests/test_event_fusion.py`
覆盖去重、牌名冲突、缺牌名、副露阻塞、一对一配对以及融合结果导出合法 mjai。

## 流式融合与实时 Session

`StreamingFuser` 保留当前对局的三路事件缓冲，以当前时钟 `now` 提交
稳定前缀：只输出时间不晚于 `now - 2*tolerance` 的事件。这样每个事件在
`±tolerance` 内的候选配对事件都已经到达，配对结果固定，不会把暂时缺牌名
的结构事件提前送给 Mortal。重复调用 `advance()` 不会重复输出；收尾用
`flush()`。`hold_sec` 仍按 `2*tolerance` 计算，`self_tolerance` 只放宽自家
手牌/牌河配对，不改变建议延迟预算。

`LiveSession` 把这个稳定前缀建成完整 mjai 序列，只把新增部分逐条送入常驻
Mortal 进程，并收集非 `none` 的自家建议：

```python
from majsoul_eye.protocol import load_session
from majsoul_eye.state.live_session import LiveSession

header, _ = load_session("tests/fixtures/non_tenpai_round.json")
with LiveSession.start_local(header) as session:
    session.add_own(own_events)
    session.add_river(river_events)
    session.add_opp(opp_raw_events)
    update = session.advance(now=current_time)
    if update.blocked:
        print("暂停建议：", update.blocking_issues)
    elif update.advice:
        print("Mortal 建议：", update.advice["type"], update.advice.get("pai"))
```

阻塞问题（缺牌名、缺摸切、无法确认的副露等）一旦进入稳定窗口，Session
暂停后续送入，不用不完整状态污染 Mortal。整帧事件源已由 `FrameRuntime`
接入到 Session：`FrameStream` 提供自家手牌/牌河，`OpponentStreamTracker`
提供别家结构，`call_stream` 与 `meld_reader` 解析吃碰明杠/暗杠/加杠，
`DoraTracker` 跟踪杠后宝牌。

本地 `mortal_local_bot.py` 增加了可选的 `--ack-all` 模式：对每条输入事件
返回一条应答，不可行动事件为 `{"type":"none"}`。`LiveSession.start_local`
会自动带上这个参数，使 send/read 一一对应。官方 Mortal 二进制没有这个模式，
所以实时 Session 目前绑定项目内启动器；整段回放仍使用标准 mjai 行协议。
实测 `tests/test_live_session.py` 用真实 S42 跑完 9 条事件，返回 2 条动作，
末条建议为 `dahai W`。

## 整帧事件源

`majsoul_eye.state.frame_stream.FrameStream` 把一张 1920×1080 画面变成
`FrameSignals`：

```python
from majsoul_eye.state.frame_stream import FrameStream

stream = FrameStream()
sig = stream.process(frame_img, t=now, frame=idx)
sig.own_events     # 自家 tsumo / dahai（含摸切判定）
sig.river_events   # 四家新增 dahai 和牌名
sig.own            # 自家手牌识别原始结果
sig.grids          # 四家牌河槽位
```

牌河读取支持上一帧缓存：画面未变的槽位不重复跑 CNN，只对新增/变化槽位
分类。`shot14` 上首帧约 0.47 秒，同一帧后续约 0.18 秒；稳定后的实测
吞吐约 3–5 帧/秒。它仍然是完整帧识别，还不是按区域变化触发的最高性能
方案。

录像/实时窗口监视器：

```powershell
python scripts\live_watch.py --video data\videos\模切手切.mp4 --seconds 9 --fps 4
python scripts\live_watch.py --seconds 60 --fps 4 --read-field
```

`live_watch.py` 打印自家摸打事件和四家新增弃牌；`--read-field` 在首帧读取
场况。它暂不调用 Mortal，因为别家结构事件还没有接入实时输入，流会在第一个
别家弃牌处因缺摸切判定而阻塞。

## 别家结构的流式输入

`majsoul_eye.state.opponent_stream` 负责把别家暗牌结构接到实时链路：

- `OpponentCurveReader`：整帧 RGB → 对家 `pext` 曲线、上下家 2D 掩码
  最长竖段曲线，标尺与 `probe_opp`/`probe_video` 一致；
- `OpponentStreamTracker.update(curves, t, frame)`：逐帧累积曲线并完成初始
  标定；
- `schedule_discard(seat, t, frame)`：牌河事件给出某个别家新增弃牌后，
  在 `t+0.9s` 用手牌结构窗口判断摸切/手切（实测一侧手牌动画/遮挡可
  持续到约 0.75 秒，0.45 秒窗会误判为未知）；
- 手牌区稳定缩到比初始宽度小 1.4 格以上并持续 0.65 秒 → 输出 `meld`
  阻塞事件，让 Session 暂停，避免带着错误手牌区继续判；
- 副露前每次别家打牌之前，按回合规则补一个 `draw` 事件（牌名 `?`），
  只用于维持与 Mortal 的动作顺序，不声称观测到了摸到的牌。

已有 `probe/vid_1234b` 回放验证：

```text
三家都在 6 帧内完成初始标定
副露前 5 次别家打牌的结构判定与现有 opp_events 全部一致
首次副露分别在 +0.51s / +0.58s / +0.62s 被检测并转为阻塞事件
副露后不再输出不可靠的摸切/手切
```

当前边界：手牌区初始化使用最新的 `init_frames` 帧，并要求这一窗口内都是
完整、稳定的手牌宽度；发牌动画中把“只有 8 张牌宽”的中位数当基准的问题
已经修复。中途接管和已经副露的起手仍需后续补强。

## 统一运行时 FrameRuntime

`majsoul_eye.state.frame_runtime.FrameRuntime` 把三条输入接进 `LiveSession`：

```python
from majsoul_eye.state.frame_runtime import FrameRuntime

runtime = FrameRuntime.start_local(header)          # 启动本地 S42 Mortal
update = runtime.process(frame_img, t=now, frame=idx)
if update.session.advice:
    print(update.session.advice["type"], update.session.advice.get("pai"))
runtime.close()
```

每帧会完成：

1. `FrameStream` 产出自家摸打和牌河新增弃牌；
2. 用牌河弃牌时刻调度别家结构分类；
3. 提取三家暗牌曲线并更新 `OpponentStreamTracker`；
4. 把原生自家副露候选、别家 `meld` 阻塞、结构摸切/手切、推断摸牌
   全部交给 `LiveSession`；
5. 以帧时间推进 `advance(t)`，返回当前建议。

`RiverTracker` 和 `OwnHandTracker` 的事件时间已经改为“候选状态首次出现的
时间”，即抖动开始前的那一帧，不再使用稳定确认时的当前时间。这样牌河事件
和别家手牌动画窗口的坐标一致，实时融合的延时也更容易校准。

已有真实整局录像完成从 `start_kyoku` 起手到 Mortal 建议的闭环回放：`FrameRuntime`
在真实素材中自动读场况、送建议，并跑过暗杠、立直、荣和、荒牌流局与结算。

## 自动开局

`majsoul_eye.state.auto_round` 提供从干净发牌帧自动开局的入口：

```python
from majsoul_eye.state.auto_round import AutoRoundRuntime

manager = AutoRoundRuntime.start_local()
update = manager.process(frame_img, t=now, frame=idx)
if update.advice:
    print(update.advice["type"], update.advice.get("pai"))
```

`CleanStartDetector` 同时检查三个视觉条件：

- 自家暗手 13 张且没有副露；
- 四家牌河都为空；
- 这个状态持续 `stable_sec`（默认 0.35 秒）。

满足后调用 `FieldReader` 读场况；某个字段（例如压缩视频里的场风）识别不
到时，在 `field_retry_sec` 间隔后重试，并用后续帧补全空字段。字段齐全后
才构造 `RoundHeader`并启动 `FrameRuntime`。同一个发牌手牌只启动一次。

另外，`FieldReader` 会把中央余牌数解析到 `FieldObservation.remaining`。当截到
`remaining == 69`（四人局发牌刚完成、尚未打第一张）、上述手牌/牌河条件和
场况字段都满足时，`CleanStartDetector` 直接开局，不再等 `stable_sec`。
真实录像 107.6 秒的干净窗口只有约 0.25 秒；`field_retry_sec` 默认已降为
0.25 秒，使缺失的本场/宝牌字段能在同一窗口内补读。

庄家开局可能已经带第 14 张（存在独立摸牌位）。此时先用“无摸牌的 13 张”
通过 `OwnHandTracker.prime()` 建立基线，再把同一个发牌帧交给正常识别，
随后会产出 `tsumo`；否则 `start_kyoku` 后庄家的第一打会缺少一次摸牌事件。

Session 一旦进入阻塞状态（例如检测到副露），`AutoRoundRuntime` 会关闭本次
Session 并重新等待下一局的干净发牌帧。

运行过程中如果先进入了打牌阶段（出现过非干净帧），之后又连续满足干净发牌
条件，并且 `FieldReader` 读到的 `(场风, 局数, 本场, 供托, 亲家, 分数, 宝牌
指示牌)` 与当前 `RoundHeader` 不同，`AutoRoundRuntime` 会关闭旧 Session，
用新局头立即创建并启动新的 Session。这样不需要识别“和牌/流局结束动画”，
也能在下一局发牌时自动重启。

若下一局所有场况字段恰好都与上一局相同，自动换局不会触发，此时仍可调用
`manager.end_round()`。真实录像中结算展示会让暗手张数异常，`AutoRoundRuntime`
也会提前关闭旧 Session；该路径已在 102–225、426–485 等片段验证。

## 自家吃/碰/明杠

`majsoul_eye.state.call_stream.resolve_self_call()` 把两类视觉事实配对：

- `OwnHandTracker.call_candidates`：没有摸牌位时，自家暗手一次少 >=2 张，
  并记录少掉的牌；
- `RiverTracker.removals`：牌河某个槽位被清空，以及该位置原来的牌。

识别规则：

- 暗手少 2 张，且少掉的 2 张与被鸣牌同牌名（赤五按基础牌名）→ 碰；
- 暗手少 2 张，与被鸣牌能组成顺子，且牌河来自上家（left / actor 3）→ 吃；
- 暗手少 3 张且与被鸣牌都同牌名 → 明杠；
- 同一个牌河移除记录只允许配对一次。

`FrameRuntime` 会把成功解析的 `chi/pon/daiminkan` 当作内部 `Event` 送入
`LiveSession`；解析失败的候选仍走 `meld` 阻塞。副露之后自家没有独立摸牌位
的那次弃牌，由 `OwnHandTracker` 作为强制手切输出（`tsumogiri=false`）。

真实录像已验证自家/对家的吃碰明杠、对家暗杠（牌背缺失时可用两张已知
同牌加“上游没有对应牌河移除”兜底）、加杠和杠后宝牌。

自家暗杠/加杠候选：`OwnHandTracker` 在“前一个稳定状态有摸牌位”的自家回合中
比较副露区，副露区稳定多 4 张记为 `ankan` 候选，多 1 张且之前已有三张同牌名
明牌记为 `kakan` 候选。候选保存 `pai/consumed/ok`；`ok=False` 的候选会加入
`meld_candidates` 让 `FrameRuntime` 阻塞 Session，避免在信息不一致时继续
给建议。

牌名清晰的候选会直接产生 `ankan` / `kakan` 事件；若同一稳定状态已经出现
岭上摸牌位，还会随后产生 `tsumo`（时间戳在杠事件之后 10ms）。牌名未知或
牌组不一致的候选仍走 `meld_candidates` 阻塞。无前置摸牌位的 4 张新增仍走
吃/碰/明杠解析路径，不会被误判成暗杠。

杠后 `dora` 事件由 `FrameRuntime` 补在杠事件之后、岭上摸牌之前（杠事件
时间戳 +5ms，岭上摸牌 +10ms）；已用真实本地 Mortal 验证过“摸牌 → 暗杠 →
dora → 岭上摸牌 → 打牌”序列能被接受。真实对局中若摸牌状态帧太短未被提交，
候选可能延迟或漏检，仍需补录素材验证。

## 对家副露快照与解析（基础组件）

`majsoul_eye.vision.meld_reader` 可以读取某一家当前副露区的明牌快照：

```python
from majsoul_eye.vision.meld_reader import read_meld_snapshot

snap = read_meld_snapshot(frame_img, "top")
snap.total          # 副露区牌块总数（含未知/牌背）
snap.known_counts   # 高置信度牌名的 Counter
```

分类置信度低于 0.55 的牌记为未知；`MeldSnapshot.added_since(prev)` 返回
新增牌名计数与总牌块增量。

`resolve_opponent_call(actor_seat, prev, curr, removal)` 把牌河移除记录与
副露区前后快照配对：

- 新增 3 块且全部为被鸣牌的牌名 → 碰；
- 新增 3 块组成顺子、被鸣牌来自上家 → 吃；
- 新增 4 块中至少 3 块同牌名且被鸣牌同名 → 明杠（容忍 1 块未知）；
- 新增 1 块和无牌河移除的暗杠/加杠仍返回 None，继续由上层阻塞。

`FrameRuntime` 现在会把对家的 `meld` 提示先放进挂起队列，而不是立即阻塞：

- 每 0.2 秒左右重读该家副露区快照；
- 在提示时间 `hint.t` 附近查找未被使用的牌河移除记录；
- 牌河配对的解析器自动接受 `chi` / `pon` / `daiminkan`；副露区新增 4 块且
  至少 2 块是牌背时，改由 `resolve_opponent_self_kan()` 解析对家暗杠；
- 对家每次弃牌时读取一次其副露区快照；若只新增 1 块且此前已有三张同牌名
  明牌（或唯一可反推的三张刻子），解析为对家加杠；
  没有已知三张同牌名刻子的座位会直接跳过这次快照读取，避免无谓地做副露区
  切图和分类；
- 默认截止时间为 `2 * tolerance - 0.15` 秒（`tolerance=1.0` 时为 1.85 秒），
  超时后把原始 `meld` 提示交给 `LiveSession` 阻塞；
- 解析成功后通过 `LiveSession.add_direct()` 送入 `chi`/`pon`/`daiminkan` 事件，并调用
  `OpponentStreamTracker.on_call_resolved(seat, kind)`。

`on_call_resolved` 分两种恢复方式：

- 吃/碰：该家进入“等待副露后弃牌”状态，第一张弃牌直接判强制手切、且不补
  推断摸牌；弃牌稳定后用更短的手牌连续块重设 `region_lo/base_width`；
- 明杠：等待手牌缩到“少约三张”的新基准后重设，再按正常的“岭上摸牌 + 打牌”
  处理后续弃牌，摸切/手切仍由曲线判定。
- 暗杠：等待手牌缩到“少约四张”的新基准后重设，同样按正常的“岭上摸牌 + 打牌”
  处理后续弃牌。
- 加杠：手牌只少约 1 张，等待新基准后重设；因为加杠轮需要“摸牌 → 加杠 →
  岭上摸牌 → 打牌”，`FrameRuntime` 会补发两次牌名未知的 `draw`，并让结构
  跟踪器抑制该轮重复的摸牌推断。
在 `meld` 提示已发出、副露画面还在重试读取的窗口里，该家已经出现的弃牌
也会保留在队列中，解析成功后按强制手切补处理，避免延迟解析丢掉副露后的
第一张弃牌。

这条链路既有合成快照、虚拟曲线和假 Session 测试，也有真实整帧录像验证：
上家/左家/右家的吃牌、左家暗杠和暗杠后再次吃牌都已解析。副露读取按座位
基准朝向分类，基准置信度不足 0.70 时才尝试其他旋转，避免错误角度的
高置信度盖过正确牌名；对家鸣牌提示最多回看 4.0 秒前的上游牌河移除
（实测提示可迟到 2 秒以上）。暗杠后基准重建限制掉牌约 2.0–4.5 格
（加杠 0.5–2.5 格），拒绝被“杠”字或手部动画遮住一半手牌的 5 格假基准。
加杠目前主要由合成快照和虚拟曲线验证。

## 立直事件

牌河识别本来就能识别横置的立直宣言牌。现在内部 `Event` 增加非 mjai 字段
`sideways`，`RiverTracker` 会把它传给融合结果。`LiveSession` 在把新增事件
送去 Mortal 之前调用 `expand_riichi_events()`：

```text
横置的 dahai
  ↓
reach → dahai → reach_accepted
```

- `reach` 时间取宣言牌之前 5ms，`reach_accepted` 取之后 5ms；
- 同一家 2 秒内已有 `reach` 时不重复插入；
- 普通竖置弃牌不产生立直事件；
- 只有横置牌证据时，只把这些事件标为 `inferred_riichi`，说明是根据牌面
  朝向推断出的顺序补全。

真实录像已验证立直宣言成立后的序列：102–225 秒自家立直后荒牌流局；
426–485 秒右家立直后荣和，结算推断立直者 `[1]`。但立直宣言牌被鸣或被荣、
导致立直不成立时，如何抑制或撤回已经补出的 `reach_accepted` 仍未实现。

## 多张宝牌指示牌（杠后宝牌的基础）

`majsoul_eye.vision.dora_reader` 读取宝牌区所有已经翻开的指示牌，按从左
到右排序；低置信度的牌返回 `None`。`majsoul_eye.state.dora_tracker` 只在
“新列表是旧列表的延长且数量增加”时输出新增指示牌，低置信度、数量减少或
列表跳变都不产生假事件。

真实帧验证：

- `out/shot12.png`：读出 2 张，`5p, 1s`；
- `out/shot14.png`：读出 5 张，`5m, 2m, 5s, 1p, 1s`。

`FrameRuntime` 已经接入 `DoraTracker`：用 `session.header.dora_marker` 建初始
基准；每次解析出 `daiminkan` / `ankan` / `kakan` 事件后开启约 2 秒的读取窗口，
把新增指示牌作为 `Event(kind="dora", dora_marker=...)` 送入 Session。

当前会自动开启这个窗口的有自家明杠、自家暗杠/加杠（牌名有效的候选）、对家
明杠、对家暗杠和对家加杠。`dora` 事件时间戳取对应杠事件时间 +5ms，用来保证
它排在杠事件之后、岭上摸牌之前。真实录像已验证：左家 507.632 秒暗杠后，
507.637 秒翻出新的宝牌 4p，事件已进入 `committed_events`。

## 整局验证器

补录从干净发牌开始的 1080p 整屏录像后，用一条命令跑整帧 → 事件 → Mortal：

```powershell
python scripts\validate_round.py --video data\videos\round_clean.mp4 --fps 4 --out out\round_report.json
```

脚本用 `AutoRoundRuntime.start_local()` 等待干净发牌帧、自动读场况、启动
本地 Mortal，并记录：

- 每个 Session 的局头和起止时间；
- 视觉事件与别家结构提示；
- Mortal 返回的每条建议和 shanten；
- 阻塞原因；
- 是否因检测到下一局干净发牌而切换 Session。

输出 JSON（`RoundReport`）便于后续对照真实牌谱和统计准确率。`--fps` 控制
处理频率，`--max-seconds` 可先验证录像开头。真实录像已有从干净发牌开始的
完整验证片段（如 102–225、426–485、480–521 秒）；没有“余69”和干净窗口的
区间会保持等待，不会误开局。

验证器默认保留最近 24 帧（4fps 时约 6 秒），并在以下时刻把这段画面以 JPEG 写到
`out/round_captures/`：

- 首次干净开局（`first_start`）；
- 检测到下一局并切换 Session（`new_round`）；
- Session 阻塞（`blocked`）。

每个目录包含 `meta.json`，记录原因、时间、帧号和各帧顺序。用
`--capture-frames 0` 可关闭，或 `--capture-dir` 改目录。这样在补录素材上
运行一次后，可以直接拿到上一局结束前夕的画面，用于后续和牌/流局与结算
识别。

相邻两局的开局 `RoundHeader` 出现时，报告会额外记录一条 `settlements`：

- 前后局风、局数、本场、供托、亲家、四家分数；
- 四家分数变化 `deltas` 与总变化；
- 本场/供托变化。

这是从开局场况直接得到的“输赢分数结算”；和牌/流局本身及其原因仍需从
结束画面识别。实时入口 `run_advisor.py` 退出时也会把同样的报告写到
`out/advisor_report.json`（可用 `--report` 修改路径）。

在没有结束画面素材时，`infer_single_ron()` 会尝试对**单人荣和**做保守推断：

- 用相邻局头分数差，加回本局检测到的横置立直牌各 1000 点；
- 要求结果为“一正一负、另外两家为 0”，新局供托为 0；
- 要求赢家收益与放铳者损失之和等于“旧供托 + 本局立直棒数”。

满足条件时，结算记录中的 `outcome_hint` 给出 `winner` / `loser`（actor 编号），
HUD 会显示“疑似荣和：下家 荣和 自家（推断）”。不满足条件（自摸、流局、
双响/三响、立直识别缺失等）就不产生赢家推断；它仍依赖分数与供托 OCR 正确，
因此只作为带“疑似”标记的辅助信息，不替代结束画面识别。

报告还记录每帧处理耗时 `timings_ms`，并在 `timing` 中给出均值、P50、P95
和最大值；`validate_round.py` 与 `run_advisor.py` 都会写入这组统计，用于
在补录素材和真实对局中检查实时延迟预算。

### 视觉帧耗时优化

`FrameStream` 现在有两层区域指纹缓存：

- 牌河：按座位比较 24×24 灰度指纹（平均像素差 ≤0.5 时复用上一帧槽位）；
- 自家：比较手牌 + 副露区域的 64×12 灰度指纹（平均像素差 ≤0.6 时复用
  上一次 `OwnHandObservation`）；
- 牌河槽位短暂清空后 2.5 秒内以同一牌名恢复，视为遮挡回弹，不重复发
  弃牌事件；现场牌河槽位正常回填（不同牌名或更晚的同一牌名）不受影响。

即使复用，缓存的观测仍逐帧交给 `OwnHandTracker` / `RiverTracker`，所以
`min_stable_frames` 的稳定计数不会丢失；只有透视变换、槽位扫描和分类会
被跳过。

在现有 `模切手切.mp4` 上取 12 秒、4fps 采样（49 帧，无活跃 Session）：

- 优化前采样均值约 270ms；
- 优化后均值 54.97ms，P50 10.17ms，P95 295.14ms，最大 380.32ms。

这是无 Session 的视觉帧测量；完整对局还会叠加别家曲线、副露快照和 Mortal
推理，真实素材到达后仍需用 `validate_round.py` 重测。

实时显示建议用 `scripts/run_advisor.py`，它把 `AutoRoundRuntime` 的输出
接到 Windows 置顶 HUD；HUD 通过 `WDA_EXCLUDEFROMCAPTURE` 排除在屏幕截图
之外。说明见 [HUD.md](HUD.md)。

## 还没接上的部分

- 立直宣言牌被鸣/被荣导致立直不成立时，抑制或撤回 `reach_accepted`。
- 和牌/流局画面的显式结果分类（自摸/荣和/流局、双响/三响、役种、宝牌）；
  当前结束会话靠暗手张数异常，结算靠下一局局头推断。
- 已副露起手、中途接管，以及全屏设置菜单遮挡后的恢复；当前遮挡会结束
  本局会话。
- 实时耗时长尾与更多真实对局的低置信度牌/副露阈值校准。

协议层有 `tests/test_mjai_protocol.py`、`tests/test_mortal_client.py` 等
回归；真实整局链路由 `scripts/validate_round.py` 验证。
