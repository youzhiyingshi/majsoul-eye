# C++ 程序员学 Python：只学这个项目需要的部分

**结论**：你需要 **3 天**，不是 3 周。
网上的 Python 教程有 70% 是为了"从零开始学编程"的人写的（缩进、变量、循环），
对你全是浪费。你只需要补 **7 个思维差**。

---

## 一、七个思维差（按重要性排序）

### 1. 变量是标签，不是盒子

```cpp
// C++
Foo a = Foo();       // 有一块内存
Foo b = a;           // 拷贝整个对象
void f(Foo x);       // 又是一次拷贝
```

```python
# Python
a = Foo()            # 有一个对象，a 是它的标签
b = a                # b 指向同一个对象（不拷贝！）
def f(x): ...        # 传的是引用
```

**后果**：改 `b` 会影响 `a`。这是 Python 新手第一大 bug 来源。
**C++ 类比**：所有东西都像 `std::shared_ptr<T>`，但你不用管引用计数。

### 2. 类型注解只是注释，运行时不检查

```python
def crop(self, bbox: tuple[int, int, int, int]) -> Frame: ...
```

这个 `tuple[int, int, int, int]` **不执行任何检查**。传个 `list` 也能跑。
它的价值：(a) IDE 补全 (b) 给你自己看。
**C++ 类比**：像没开 `-Wall` 的 `// TODO: 检查类型`。

真想检查就用 `mypy`，但**这个项目不需要**，别浪费时间。

### 3. 没有头文件，没有编译，没有链接

```cpp
// C++
#include "majsoul/capture.h"      // 声明
// capture.cpp                       实现
// g++ -c ... && g++ ... -o app      编译链接
```

```python
# Python
from majsoul.capture import Capture   # 这一行同时干完了上面全部三件事
```

**代价**：错误从"编译期"推迟到"运行期"。写错一个属性名，可能跑到那行才崩。
**对策**：小步运行，别一次写 300 行再跑。

### 4. 对象用 dataclass，别手写构造函数

```cpp
class Rect {
public:
    Rect(double x, double y, double w, double h) : x_(x), y_(y), w_(w), h_(h) {}
    double x_, y_, w_, h_;
};
```

```python
from dataclasses import dataclass

@dataclass(frozen=True)   # frozen=True 相当于所有成员 const
class Rect:
    x: float
    y: float
    w: float
    h: float
```

构造函数、`__repr__`、`__eq__` 全部自动生成。
`frozen=True` 还能当 `std::unordered_map` 的 key 用。

### 5. 容器：list / dict 覆盖 90% 场景

| C++ | Python |
|---|---|
| `std::vector<T>` | `list[T]` |
| `std::unordered_map<K,V>` | `dict[K,V]` |
| `std::set<T>` | `set[T]` |
| `std::pair<A,B>` / `std::tuple` | `tuple[A,B]`（不可变） |
| `std::optional<T>` | `T \| None` |
| `std::array<T,N>` | `tuple[T, ...]` |

**关键差异**：`list` 就是 `vector`，`append` 摊还 O(1)，随机访问 O(1)，不用管容量。
`dict` 是哈希表，保持插入顺序（C++ 的 `unordered_map` 不保证）。

### 6. 循环用推导式，别用下标

```cpp
// C++
std::vector<int> out;
for (size_t i = 0; i < v.size(); ++i)
    if (v[i] > 0) out.push_back(v[i] * 2);
```

```python
# Python
out = [x * 2 for x in v if x > 0]
```

```python
# 带索引时用 enumerate，别用 range(len(...))
for i, x in enumerate(v):
    print(i, x)
```

**性能真相**：Python 的 `for` 循环比 C++ 慢约 50 倍。
但**这个项目的热点不在 Python 循环里**——OpenCV / numpy / PyTorch 的循环都在 C++ 里跑。
你的 Python 只负责"调度"，一帧几十次调用，可以忽略。

### 7. 资源管理用 with

```cpp
// C++
{
    std::ofstream f("a.txt");
    f << "x";
}   // 析构自动关闭
```

```python
# Python
with open("a.txt", "w") as f:
    f.write("x")     # 出了 with 块自动关闭，异常也一样
```

这就是 RAII 的 Python 版（`__enter__` / `__exit__`）。你在 `capture.py` 里暂时用不到，
但读别人代码会天天见。

---

## 二、这个项目需要的 Python 子集（按出现频率）

| 语法 | 用在哪 | 学习成本 |
|---|---|---|
| `@dataclass` | 所有数据结构 | 10 分钟 |
| f-string `f"{x:.2f}"` | 打印 / 日志 | 5 分钟 |
| 列表推导 `[f(x) for x in xs if p(x)]` | 数据转换 | 10 分钟 |
| `dict.get(k, default)` | 配置、查表 | 5 分钟 |
| `pathlib.Path` | 文件路径（别用字符串拼） | 10 分钟 |
| `try/except` | 抓帧失败、文件读不到 | 5 分钟 |
| `@property` | 只读派生属性（`Frame.width`） | 5 分钟 |
| `*args` / `**kwargs` | 可选参数 | 10 分钟 |
| `enumerate` / `zip` | 遍历 | 5 分钟 |
| `typing` 注解 | 可读性 | 边写边学 |

**合计约 1 天。**

### 这个项目**暂时不需要**的

- 装饰器（除了 `@dataclass` / `@property`）
- 元类、描述符、`__slots__`
- `async` / `await`（实时循环用普通的 `while` + `after()` 就够）
- 多线程 / 多进程（M11 性能不够了再说，通常不用）
- 单元测试框架（先用 `assert` 和脚本）
- 任何"设计模式"教程

---

## 三、numpy：你真正的老朋友

numpy 的 `ndarray` 你完全可以按 `cv::Mat` 理解：

```
ndarray.shape   -> mat.size()          # (H, W, 3)
ndarray.dtype   -> mat.type()          # uint8
a[0:100, 0:50]  -> mat(cv::Rect(0,0,50,100))   # 视图，不拷贝
a.mean()        -> cv::mean(a)
```

**唯一要注意的**：numpy 的切片是 **(行, 列)** 即 **(y, x)**，和 OpenCV 的 `(x, y)` 相反。
第一次写图像代码时栽在这上面是传统艺能。

向量化操作的思维就是你在 C++ 里手写 SIMD：

```python
# 慢：Python 循环
total = 0
for row in img:
    for px in row:
        total += px[0]

# 快：numpy 一次性算完（底层是 C++ + SIMD）
total = img[:, :, 0].sum()
```

**规则**：numpy 里出现 `for` 循环，99% 说明你写错了。

---

## 四、为什么这个项目选 Python 而不是 C++

你是 C++ 强手，所以这个问题必须认真回答，不然你会一直想推翻它。

### 理由 1：模型训练只有 Python 有生态

Mortal 是 PyTorch 项目。你想"自己训练一个像 Mortal 的模型"，就必须用 PyTorch。
PyTorch 有 C++ 接口（libtorch），但：

- 训练脚本的社区示例 99% 是 Python
- 调试、可视化、数据加载全部是 Python 生态
- 用 libtorch 训模型 = 每改一个超参编译 2 分钟，且报错信息看不懂

**折中方案**：训练用 Python，推理可以导出 ONNX 用 C++ 跑。这是业界标准做法，
你以后想用 C++ 重写推理层，随时可以。

### 理由 2：OpenCV 的 Python 版就是 C++ 版

`cv2.matchTemplate()` 底层调的是同一个 `cv::matchTemplate()` C++ 实现。
Python 只是薄绑定（pybind11）。**你的 C++ 知识 100% 迁移，一行没浪费。**

### 理由 3：瓶颈不在运行时

前面算过延迟预算：一帧总共 20-40ms，其中 Python 解释器开销 **< 2ms**，
其余全在 OpenCV / numpy / PyTorch 的 C++ 后端里。

要提速，正确做法是"换更快的算法/后端"（BitBlt→DXGI，模板匹配→CNN），
不是"把调度代码从 Python 改写成 C++"。

### 理由 4：第一项目的头号杀手是工具链，不是性能

C++ 做这个项目要先过：CMake、vcpkg/Conan、OpenCV 源码或预编译包（500MB+）、
ONNX Runtime 链接、DLL 路径、MSVC 版本匹配……任何一步卡住都可能是 2 天。

Python：`pip install opencv-python`，30 秒。

**第一个项目应该把复杂度花在业务上，不是花在构建系统上。**

### 理由 5：你的 C++ 优势照样发挥

这个项目真正难的部分，恰好是你的强项：

- 状态机设计（W7 局面重建）
- 数据结构（W7 board / diff / guard 三件套）
- 算法（W8 规则引擎、W11 时序优化）
- 调试方法论（二分定位、最小复现）

**这些和语言无关。** 语言只是打字工具，3 天能换。

---

## 五、三天学习计划

| Day | 上午 | 下午 | 验收 |
|---|---|---|---|
| 1 | 读 `majsoul/capture.py` 和 `geometry.py`（约 300 行），逐行搞懂 | 改 `geometry.py` 的某个坐标，跑 `step1_live.py` 看框动了 | 能独立改一处代码并看到结果 |
| 2 | 写 20 行小脚本：读一张图、裁一块、存出来 | 用 numpy 算一张图的平均颜色、最亮的像素位置 | 不查资料写出 3 个 numpy 表达式 |
| 3 | 读 `step1_live.py` 的 tkinter 部分 | 给预览窗口加一个功能（比如按 F 打印当前帧的尺寸） | 能自己加功能 |

第 4 天开始就能进 W2 干活了。

---

## 六、给你的两条方法论

**1. 不要"学完 Python 再做项目"，要"做项目中遇到不会的再学"。**
你已经有编程能力，缺的只是语法。遇到 `for k, v in d.items()` 不会就查，
查完记住，下次就会。学完再做 = 永远开始不了。

**2. 每写 20 行就跑一次。**
Python 没有编译期检查，错误全靠运行时暴露。
一次写 300 行再跑，你会面对 8 个错误同时出现且互相掩盖。
一次写 20 行跑一次，每次最多 1 个错误，且你知道刚改了什么。
