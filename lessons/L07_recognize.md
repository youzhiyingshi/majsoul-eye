# L07 · 认出牌面

**预计 4~6 小时，分两段。交付物：`tiles.py`。**

前六课为止，你手上已经有了：

```
一张截图  →  winfind 找到窗口  →  截图
          →  手牌：13 格 Rect + 摸牌格
          →  牌河：ROI + detect 找块 → list[Box]
```

但**你还不知道那是个什么牌**。这一课就是把像素变成 `"1m" "5p" "東"`。

---

## 0. 把「切」和「认」分开验证

这是本课最重要的一条纪律。

```
切（geometry）：一张牌一块图，尺寸对、内容完整
认（classification）：这块图是哪张牌
```

**两件事必须分开验。** 如果混在一起，"认错了"你分不清是切歪了还是模板不对 —— 于是你开始瞎调模板，而真正的问题在切图。

所以 L07 分两段：

| | 做什么 | 验收方式 |
|---|---|---|
| **L07a** | 切图，存成文件 | **肉眼**看每张图是不是完整的一张牌 |
| **L07b** | 认牌 | 和标准答案比对，算准确率 |

---

## 1. 你要交的东西

`tiles.py`，导出这些：

```python
PATCH_SIZE = (48, 64)      # 所有牌统一缩放到这个尺寸

class Template:
    label: str             # "1m" / "5pr" / "E"
    image: Image.Image     # PATCH_SIZE 大小的 RGB 图

def make_patch(img, box) -> Image.Image:
    """从截图里裁一块，缩放成 PATCH_SIZE 的 RGB 图。"""

def load_templates(dir) -> list[Template]:
    """从目录读模板。文件名就是标签，比如 1m.png / 5pr.png / E.png"""

def classify(patch, templates, topk=3) -> list[tuple[str, float]]:
    """返回最像的 topk 个 (标签, 分数)，分数越高越像。"""

def read_hand(img) -> list[str]:
    """读自家手牌 13 张 + 摸牌，返回 14 个标签（没摸牌时 13 个）。"""

def read_river(img, roi) -> list[list[str]]:
    """读一条牌河，按行返回。"""
```

---

## 2. L07a · 切图（先做这个，30 行）

### 手牌：用格切

手牌是方方正正的，用 L06 定好的 Rect：

```python
for i in range(13):
    cell = layout.SELF_HAND_13.cell(i, 0, 13, 1)     # 第 i 张
    box = cell.to_pixels(*img.size)
    patch = make_patch(img, box)
```

第 14 张（摸牌）在 `layout.SELF_DRAWN`，单独一格。

### 牌河：用找块

```python
rows, boxes = detect.find_river(img, layout.SELF_RIVER_ROI)
for box in boxes:
    patch = make_patch(img, box)
```

`find_river` 已经给你分好行了，行内从左到右。

### `make_patch` 有两个关键点

```python
def make_patch(img, box) -> Image.Image:
    patch = img.crop(box)                        # box 是 (x0,y0,x1,y1)
    return patch.convert("RGB").resize(PATCH_SIZE, Image.LANCZOS)
```

**① 必须 `convert("RGB")`，不能用灰度。**

理由见第 4 节的"赤 5"。

**② 必须统一尺寸，但不要拉伸变形。**

牌是竖长方形，`PATCH_SIZE = (48, 64)` 也是 3:4，比例接近，变形很小。如果你选的尺寸比例差太多（比如 48×48），牌会被压扁，模板匹配的分数会整体下降。

### 验收（这一步只能靠眼睛）

写完存图：

```python
OUT = Path(__file__).parent / "out" / "patches"
OUT.mkdir(parents=True, exist_ok=True)
for i, patch in enumerate(patches):
    patch.save(OUT / f"hand_{i:02d}.png")
```

然后**打开 `out/patches/` 一张张看**：

| 看到什么 | 说明 |
|---|---|
| 每张都是完整的一张牌，四周有一点边 | ✅ 对了 |
| 有半张牌 / 两张牌挤在一张里 | ❌ 格子没对齐，回去调 `SELF_HAND_13` |
| 牌被切掉了下沿 | ❌ `h` 太小，格子没包住侧壁 |
| 每张图都是一样的空白 | ❌ 坐标算错了（检查 `to_pixels` 的宽高参数顺序） |

**这一步不做完，不要开始做识别。** 切歪了去调模板，等于在错的地基上盖楼。

---

## 3. L07b · 认牌

### 命名规范：用 mjai 的

因为最终要喂给 Mortal，标签就用 mjai 的格式：

| 类别 | 标签 |
|---|---|
| 万子 | `1m` … `9m` |
| 筒子 | `1p` … `9p` |
| 索子 | `1s` … `9s` |
| 字牌 | `E` `S` `W` `N` `P` `F` `C`（東西南北白發中） |
| **赤 5** | `5mr` `5pr` `5sr` |

一共 **37 类**（34 + 3 张赤 5）。

### 模板库怎么来

**最省事的办法：从你自己的截图里裁。**

1. 跑一遍 L07a，把切出来的 `hand_*.png` 都存下来
2. 挑出每类牌各一张，重命名成 `1m.png`、`5pr.png`……
3. 放进 `templates/` 目录

凑齐 37 类要打几局。**但这是必须的一次性成本** —— 有了模板库，后面所有识别都免费。

> 只凑到一半也能开工。先把万子 9 张做出来跑通，剩下的慢慢补。缺的类别会在匹配时判成"最像的那个",你看到准确率低就知道缺模板。

### 匹配算法：先做最简的

**归一化互相关（NCC）**，或者更简单的：逐像素差的和。

```python
def score(patch_a, patch_b) -> float:
    """两个同尺寸 RGB 图有多像，0~1，越大越像。"""
    # 把两张图变成 numpy 数组，算差的平方和，再归一化
```

`classify` 就是"和 37 个模板各算一次分数，取最高的"。

**为什么先不做 CNN**：37 类、每类几十个样本，模板匹配的准确率能到 95%+，而且**零训练时间、零数据标注工具**。等你真的被 95% 卡住了再上 CNN，那时你也有数据了。

### 三个必须知道的坑

**① 赤 5 绝对不能灰度化**

```
普通 5索 = 全绿
赤 5索   = 中间一根是红的
```

转成灰度后，红和绿可能亮度接近 → **两张图在灰度空间里几乎一样** → 永远区分不出来。

这就是 `make_patch` 必须返回 RGB 的原因。

**② 牌河里的牌比手牌小一半**

手牌约 61×88，牌河约 35×50。都 resize 到 48×64 之后，**牌河的牌是被放大的**，会有插值模糊。

对策：模板库里**同时放"手牌裁的"和"牌河裁的"两套**。或者干脆分开两套模板。

**③ 立直横置的牌是 90° 的**

`Box.aspect > 1.1` 就是横置牌。识别前先旋转回来：

```python
if box.aspect > 1.1:
    patch = patch.rotate(90, expand=True)
```

否则你会把它认成一张完全不同的牌，而且分数还挺高。

---

## 4. 验收

我把 `out/shot_blue.png` 的手牌肉眼读了一遍，写成标准答案：

```json
// tests/ground_truth.json
"hand_13": ["1m","1m","2m","3m","4m","1p","2p","3p","1s","2s","3s","5s","5s"],
"drawn": "6m"
```

**你先对着截图核一遍**，我读错了就改 JSON（这很正常，人手读牌也会错）。

然后：

```powershell
# 只验切图
python tests\t07_tiles.py --stage a

# 验识别
python tests\t07_tiles.py
```

`--stage a` 检查：patch 尺寸对不对、数量对不对、是不是 RGB。

完整模式检查：`read_hand()` 的结果和标准答案的逐张一致率。**14 张全对才算过。**

---

## 5. 自测题

**Q1** 为什么 `make_patch` 不能 `convert("L")` 转灰度？

**Q2** 手牌 61×88 裁出来，resize 到 48×64。纵向缩放比和横向缩放比分别是多少？差得多吗？

**Q3** 模板库里只有 `5s.png` 没有 `5sr.png`，一张赤 5索 会被认成什么？分数会是多少？

**Q4** 为什么 L07a 必须先用眼睛验，不能直接靠识别准确率判断？

<details>
<summary>答案</summary>

**A1** 赤 5 和普通 5 的区别**只有颜色**（红 vs 绿）。灰度化会把这个区别抹掉，两类永远分不开。

**A2** 横向 48/61 = 0.787，纵向 64/88 = 0.727。差 8%，牌会略微横向压扁一点。可接受，但如果比例差超过 20%（比如用 48×48），牌就明显变形，模板分数整体下降。

**A3** 会被认成 `5s`（普通 5 索），而且**分数很高**（因为形状完全一样）。
这就是为什么"高分"不等于"认对了" —— 缺少类别时，程序不会告诉你"我不认识"，它只会给你最像的那个。

**A4** 因为识别准确率是"切"和"认"两件事的乘积。
切歪了 → 准确率低 → 你去调模板 → 越调越差。
而切图对不对，**你的眼睛比任何指标都可靠**：一张图是不是完整的牌，一眼就知道。

</details>

---

## 6. 完成后

```powershell
git add -A
git commit -m "L07: 切图 + 模板匹配认牌"
git tag L07-done
```

---

## 7. 再往后是什么

L07 做完，你就有了 `list[str]` 级别的手牌和牌河。接下来：

| 课程 | 内容 |
|---|---|
| L08 | 场况：局数、本场、宝牌、点数（OCR 或数字模板） |
| L09 | 局面重建：帧间 diff → 事件流（`tsumo` / `dahai` / `pon`） |
| L10 | mjai 桥接 + Mortal 推理 |
| L11 | Overlay 显示建议 |
| L12 | 时序优化、稳定性、打包 |

**L07 是整个项目的转折点** —— 从这一课之后，你手里有了"语义数据"（这是张什么牌），不再只是像素。
