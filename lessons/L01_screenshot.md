# L01 · 把屏幕变成一张图

**预计 1 小时。交付物：`majsoul-eye/screenshot.py`，两个函数。**

这一课看起来简单，但藏着整个项目最重要的一条隐性知识：**坐标系对齐**。
后面所有识别错位、框画歪、牌认错，根源往往在 L01 这一层的坐标约定。

---

## 你要交的东西

`majsoul-eye/screenshot.py`，内容大致是这样：

```python
def grab():                            # 抓全屏
    ...

def grab_rect(box):                    # box = (left, top, right, bottom)
    ...
```

内部随便你怎么写。验收脚本 `tests/t01_screenshot.py` 会 import 你的文件，
检查 8 件事。全 PASS 就算过。

---

## 一、四个概念

### 1. 一张图在内存里就是一块连续的 uint8 数组

```
形状 (H, W, 3)     H=高度，W=宽度，3 = R/G/B 三个通道
类型 uint8         每个值 0-255
内存排布           行优先，每行 W*3 字节
```

**你在 C++ 里操作 `cv::Mat` 的一切直觉都适用。** 唯一要改的习惯：

> numpy / PIL 的索引顺序是 `img[y, x]`，**先行后列**。
> 而 OpenCV 的 `cv::Rect(x, y, w, h)` 是 **先列后行**。

这两个约定混用是图像代码第一大 bug 来源。记法：**numpy 跟着矩阵走，OpenCV 跟着图形学走。**

### 2. `PIL.Image.Image` 是一个"包着那块内存的把手"

你不需要自己管内存。`Image` 对象上有三个属性你现在就得知道：

```python
img.size     # (width, height)  ← 注意是 (宽, 高)，和 numpy 的 shape 相反！
img.mode     # "RGB" / "RGBA" / "L"(灰度) / "P"(调色板)
img.convert("RGB")   # 强制转成 RGB，返回新图
```

`img.size` 是 `(W, H)`，`numpy.asarray(img).shape` 是 `(H, W, 3)`。
**同一张图，两个库报的尺寸顺序是反的。** 这是第二号坑。

### 3. `ImageGrab.grab()` 干什么

先别查文档，用 Python 自己的内省：

```python
from PIL import ImageGrab
help(ImageGrab.grab)
```

你会看到两个参数：`bbox` 和 `all_screens`。语义自己读，读不懂再来问。
**这一课你要养成的第一个习惯：遇到不认识的函数，先 `help()`，别搜网页。**

### 4. 坐标约定 `(left, top, right, bottom)`

这是本课唯一的"考点"。

```
box = (100, 200, 400, 450)

  left=100  top=200  right=400  bottom=450

  宽度 = right - left  = 300      ← 不是 400！
  高度 = bottom - top  = 150      ← 不是 450！
```

屏幕坐标系：**原点在左上角，y 轴向下**。

为什么强调这个：因为另一种写法 `(x, y, w, h)` 也很常见（OpenCV 就是），
两者只差一个字的解释，但错了之后框会整体偏移，而且**不报错**，只是画歪。
你会花两小时找 bug，最后发现是这里。

---

## 二、开工，五步

### Step 1 · 确认 pillow 在

```powershell
cd E:\.Agent\插件\majsoul-eye
python -c "import PIL; print(PIL.__version__)"
```

装了（本机有 11.2.1）就直接下一步。**不要装 pyautogui / pyscreenshot / mss**——
这一课只用 pillow，依赖越少越好，以后想换后端我们再单独做。

### Step 2 · 写 `grab()`

在 `majsoul-eye/screenshot.py` 里写：

```python
def grab():
    # 你的代码
    ...
```

返回什么？想清楚三件事：
- 返回类型是什么？（提示：`ImageGrab.grab()` 的返回值）
- 模式要什么？（`help(Image.Image.convert)`）
- `all_screens` 传什么？（提示：我们只用主屏）

写完立刻验证，别接着往下写：

```powershell
python -c "import screenshot; img = screenshot.grab(); print(img.size, img.mode)"
```

### Step 3 · 存下来，亲眼看

```powershell
python -c "import screenshot; screenshot.grab().save('out/l01_first.png')"
```

打开 `out/l01_first.png`。**看到你的桌面 = 通了。**

这一步别跳。后面所有调试都靠"存图看一眼"，现在就要建立这个反射。

### Step 4 · 写 `grab_rect(box)`

同样的思路，只是多传一个 `bbox`。

自测（三条都要对）：

```python
import screenshot
img = screenshot.grab_rect((0, 0, 100, 100))
print(img.size)          # 应该是 (100, 100)

img2 = screenshot.grab_rect((100, 200, 400, 450))
print(img2.size)         # 应该是 (300, 250)
```

第二个如果打印出 `(400, 450)`，说明你把 box 当成 `(x, y, w, h)` 理解了，回头改。

### Step 5 · 跑验收

```powershell
python tests/t01_screenshot.py
```

全 PASS → 贴给我做 code review → 进 L02。
有 FAIL → 看报错，按下面的坑排查，还不行再来问我。

---

## 三、C++ 程序员必学的三个内省手段

这三条能让你的学习速度翻倍，比看教程快 10 倍：

```python
help(ImageGrab.grab)        # 完整文档 + 参数 + 返回
dir(img)                    # 这个对象有哪些方法（相当于看头文件）
img.__doc__                 # 类文档
```

`dir()` 尤其有用 —— 相当于 C++ 里跳到头文件看类定义，但不用离开终端。

**还有一个**：Python 没有编译期检查，所以"猜 API 名字"的成本极低。
不确定是 `.size` 还是 `.shape`？直接 `dir()` 看。

---

## 四、三个坑

### 坑 1 · `(l, t, r, b)` 还是 `(x, y, w, h)`

见上文。症状：框整体偏移/尺寸不对，且不报错。

### 坑 2 · 忘了 `.convert("RGB")`

`ImageGrab.grab()` 在某些情况下返回 `RGBA` 或 `P` 模式。
后面接 numpy / OpenCV 时会因为通道数不对而出现莫名其妙的错误
（比如 `img.shape` 是 `(1080, 1920, 4)`）。

统一在 `grab()` 里就 `convert("RGB")`，一劳永逸。

### 坑 3 · 尺寸是 1920x1080，但窗口坐标只有 1536x864

你可能已经发现了：`grab()` 出来的图是 **1920×1080**，
但 `GetSystemMetrics(0)` 报的是 **1536**。

这不是 bug，是你机器开了 **125% 缩放**。截图 API 给你物理像素，
窗口 API 给你逻辑像素。两者差 1.25 倍。

**这就是 L02 一整课的主题。** 现在你只需要知道：这个不一致是真实存在的，
后面算坐标时必须处理，先别自己瞎调。

---

## 五、自测题

先自己想，再看答案。

**Q1** `ImageGrab.grab(bbox=(0, 0, 100, 100))` 返回的图，`size` 是多少？
如果返回 `(101, 101)` 说明什么？

**Q2** `img.size` 和 `numpy.asarray(img).shape` 分别是什么顺序？为什么会不一样？

**Q3** 为什么 `grab_rect((100, 200, 400, 450)).size` 应该是 `(300, 250)` 而不是 `(400, 450)`？

<details>
<summary>答案</summary>

**A1** `(100, 100)`。若得到 `(101, 101)`，说明这个 API 用的是"闭区间"
（包含右下角那个像素），而 PIL 用的是**半开区间** `[left, right)`。
这是 C++ `std::vector` 迭代器和 Python 切片共有的约定，你应该很熟。

**A2** `img.size` 是 `(W, H)`；`asarray(img).shape` 是 `(H, W, 3)`。
原因：`size` 沿用的是"图形学/显示"惯例（宽在前，因为屏幕是按行扫描的），
`shape` 沿用的是"矩阵/张量"惯例（行在前）。
两者都对，只是服务的领域不同。

**A3** 因为 box 的语义是"两个角点"，不是"原点 + 尺寸"。
`(100, 200, 400, 450)` = 从 (100,200) 到 (400,450) 的矩形，宽度自然是 300。

</details>

---

## 六、扩展任务（可选，30 分钟）

做完验收还有余力的话，加上这两个小函数——它们是后面"亮度归一化"的基础：

```python
def mean_brightness(img) -> float:
    """返回整张图的平均亮度，0-255。"""
    ...

def brightest_pixel(img) -> tuple[int, int]:
    """返回最亮的那个像素的 (x, y)。"""
    ...
```

要求：**用 numpy 的向量化写法，不许出现 for 循环。**
提示：亮度可以近似成三通道的均值；`np.argmax`。

写完自己验：`mean_brightness` 应该是一个 30-120 之间的数
（桌面截图一般不会全黑也不会全白）。

---

## 七、卡住了怎么问我

发这三样：

```
1. 报错全文（复制粘贴，别截图，别摘要）
2. 你试过什么
3. 你猜是什么原因
```

第 3 条最重要。哪怕猜错，我也能知道你卡在哪个理解上，一句话就能拨正。
不发第 3 条，我只能从头猜你的问题在哪。
