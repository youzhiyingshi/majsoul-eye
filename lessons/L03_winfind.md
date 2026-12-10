# L03 · 找到雀魂的窗口

**预计 3 小时。交付物：`winfind.py`。这是全项目第一个"有难度"的文件。**

这一课你会第一次自己调用 Win32 API。对 C++ 出身的你，**API 全认识，难点只在 ctypes 这层皮**。

---

## 0. 开工前：先把 Steam 版跑起来

L03 的验收需要游戏**正在运行且窗口可见**。

```powershell
# 启动 Steam 版
Start-Process "steam://rungameid/1329410"
```

（或者在 Steam 库里点"雀魂"→ 开始游戏。）

启动后确认任务管理器里出现 **`Jantama_MahjongSoul.exe`**。

### 窗口模式很重要

游戏设置里如果有画面模式选项，选 **窗口化** 或 **无边框全屏**，**不要选"独占全屏"**。

原因：`ImageGrab`（BitBlt）抓的是 DWM 合成器的输出。独占全屏时游戏绕过 DWM 直接接管显示输出，BitBlt 会抓到**纯黑图**。

这不是 bug，是架构限制。后面 W11 换 DXGI 才能解决，现在先用窗口模式。

---

## 一、你要交的东西

`majsoul-eye/winfind.py`，导出这些：

```python
@dataclass(frozen=True)
class Window:
    hwnd: int
    title: str
    class_name: str
    process: str          # 可执行文件名，比如 "Jantama_MahjongSoul.exe"
    left: int             # 客户区左上角在屏幕上的坐标（物理像素）
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def bbox(self) -> tuple[int, int, int, int]: ...   # 直接喂给 ImageGrab


def list_windows(min_width: int = 200, min_height: int = 200) -> list[Window]:
    """枚举所有可见、有标题、够大的顶层窗口。"""


def find_majsoul() -> Window | None:
    """优先按进程名找 Steam 版，找不到再按标题含"雀魂"兜底。"""


def enable_dpi_awareness() -> None:
    """声明 DPI 感知。必须在 import 时或任何窗口操作前调用。"""
```

**另外：模块被 import 时就要自动声明 DPI 感知**（在文件顶层直接调用一次）。理由见第四节。

---

## 二、先侦察，别一次写完

这是本课最重要的方法论。**不要一上来写 120 行。**

### 侦察脚本（20 分钟，20 行）

第一版 `winfind.py` **只做一件事**：列出所有窗口的标题和类名。

```python
import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32")
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def main():
    rows = []

    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                rows.append((hwnd, buf.value))
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    for hwnd, title in rows:
        print(hwnd, title)


if __name__ == "__main__":
    main()
```

跑一下。你应该在输出里看到一行是雀魂。

**这一步的产出是知识，不是代码：**

- 雀魂窗口的**标题**是什么？（可能是 `雀魂`、`MahjongSoul`、`雀魂 - Unity`……）
- 它的 `hwnd` 是多少？
- 有没有**多个**窗口带"雀魂"字样？（Unity 有时会创建一个隐藏的辅助窗口）

带着这些答案再去写完整版，你会一次成型。

---

## 三、五个 Win32 概念

### 1. HWND 是什么

**一个不透明的整数值，代表系统里的一个窗口对象。**

C++ 类比：像文件描述符 `int fd`，或者 `HANDLE`。你不需要知道它是什么，只需要原样传给其他 API。

**Python 里的坑**：64 位系统上 HWND 是指针宽度（8 字节）。用 `ctypes.c_int` 会**截断**成 4 字节，传回去就找不到窗口。

正确做法：用 `wintypes.HWND`，它已经按平台定义好了。

### 2. EnumWindows 是"推"模型，不是"拉"模型

```cpp
// C++ 用法你肯定见过
BOOL CALLBACK EnumProc(HWND hwnd, LPARAM lParam) {
    // 处理一个窗口
    return TRUE;    // 返回 TRUE 继续枚举，FALSE 停止
}
EnumWindows(EnumProc, 0);
```

**它不返回数组**，它把你的函数指针交给系统，系统挨个调用。

C++ 传函数指针很自然。Python 里要显式包一层：

```python
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
```

这一行就是在告诉 ctypes：**"我要一个函数，参数是 (BOOL, HWND, LPARAM) 调用约定，返回值 BOOL"**。

C++ 类比：`typedef BOOL (CALLBACK *WNDENUMPROC)(HWND, LPARAM);`

### 3. 字符串要用 W 版 API

| A 版（ANSI） | W 版（宽字符） |
|---|---|
| `GetWindowTextA` | `GetWindowTextW` |
| 系统内码（中文系统是 GBK） | UTF-16 |

**一律用 W 版。** 用 A 版在中文系统上抓日文/繁中标题会变乱码。

配套的缓冲区：`ctypes.create_unicode_buffer(n)`。

### 4. GetClientRect 的返回值很反直觉

```python
rect = wintypes.RECT()
user32.GetClientRect(hwnd, ctypes.byref(rect))
# rect.left 恒为 0
# rect.top  恒为 0
# rect.right  = 宽度
# rect.bottom = 高度
```

**`left` 和 `top` 永远是 0**，因为客户区坐标是相对于窗口自己的。所以"宽度"是 `rect.right - rect.left` = `rect.right`。

很多人在这一步写 `width = rect.right - rect.left`，结果对；但写 `left = rect.left` 当屏幕坐标用就全错了。

### 5. ClientToScreen：客户区坐标 → 屏幕坐标

```
GetClientRect 给你：          (0, 0, W, H)        ← 相对于窗口
你要的是：                     (X, Y, X+W, Y+H)    ← 相对于屏幕

中间差一个 offset = 客户区左上角在屏幕上的位置
```

这个 offset 要用 `ClientToScreen` 拿：

```python
origin = wintypes.POINT(0, 0)
user32.ClientToScreen(hwnd, ctypes.byref(origin))
# 现在 origin.x / origin.y 就是客户区左上角的屏幕坐标
```

**`ctypes.byref(obj)`** = C++ 里的 `&obj`。**POINT 是值语义的结构体，必须传地址让 API 写回来。**

> 这一步忘了，你的截图会抓到屏幕左上角那一块（因为你以为客户区在 (0,0)）。

---

## 四、DPI 感知：L02 的知识在这里落地

`winfind.py` 的模块顶层要调用：

```python
enable_dpi_awareness()
```

**为什么必须在 import 时就调：**

L02 讲过，`SetProcessDpiAwareness` 必须在**创建任何 GUI 资源之前**调用。而 Python 的 `import` 时机不受你控制 —— `capture.py` import `winfind` 的时候，可能已经有别的模块创建过窗口了。

**晚一步的后果**：`GetClientRect` 返回逻辑像素（1536 世界），但 `ImageGrab` 返回物理像素（1920 世界）。两边差 1.25 倍，你截出来的图**永久偏移 25%**，而且不报错。

这就是为什么我在 `Window` 里标注了「物理像素」—— 声明感知之后，这些 API 才给你真实值。

### 一个必须知道的副作用

`SetProcessDpiAwareness` 一旦调用，**整个进程**都变成"我懂 DPI"。包括你用 tkinter 画的那个预览窗口（L05）—— 它会变小、字变糊，因为 tkinter 不会自动缩放。

**这是方案 C 的代价，我们接受它。** 到 L05 你会在预览窗口里手动乘一个缩放系数解决。

---

## 五、OpenProcess 拿进程名

`EnumWindows` 只给你 HWND，不给进程名。要绕两步：

```python
# ① HWND → PID
pid = wintypes.DWORD(0)
user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

# ② PID → 进程名
h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
size = wintypes.DWORD(1024)
buf = ctypes.create_unicode_buffer(size.value)
kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size))
kernel32.CloseHandle(h)          # ← 别忘了
```

### 三个要点

**① 权限用 `PROCESS_QUERY_LIMITED_INFORMATION`（0x1000）**

不要用 `PROCESS_ALL_ACCESS`。后者需要管理员权限，遇到系统进程直接失败。前者只需要"查询基本信息"的权限，普通用户就能用。

**C++ 类比**：这是最小权限原则，和你写 `open(path, O_RDONLY)` 而不是 `O_RDWR` 是一样的道理。

**② `size` 是双向参数**

传入时是"我的缓冲区多大"，返回时是"实际写了多少"。所以必须 `ctypes.byref(size)` 传地址 —— 传值的话 API 写不回结果。

**③ `CloseHandle` 必须调用**

`OpenProcess` 返回的是内核对象句柄。不关就是句柄泄漏。枚举 100 个窗口漏 100 个，跑久了会崩。

**正确姿势是 `try/finally`** —— 等价于 C++ 的 RAII，`finally` 里的代码无论如何都会执行：

```python
h = kernel32.OpenProcess(...)
if not h:
    return ""
try:
    ...
finally:
    kernel32.CloseHandle(h)
```

### 返回的是完整路径

`QueryFullProcessImageNameW` 返回 `D:\Steam\steamapps\common\MahjongSoul\Jantama_MahjongSoul.exe`。

取文件名：`path.rsplit("\\", 1)[-1]`。

（用 `pathlib` 更干净：`Path(path).name`。你 L01 那笔"相对路径"的账，L06 一起还。）

---

## 六、常见坑

| 坑 | 症状 | 原因 |
|---|---|---|
| 回调对象被 GC | 进程崩溃（AccessViolation） | 回调对象没有保持引用。**同步调用 EnumWindows 时临时对象是安全的**，但如果你把回调存起来异步用就会崩 |
| 用 `c_int` 存 HWND | 找不到窗口 | 64 位截断 |
| 用 A 版 API | 标题乱码 | 中文系统内码是 GBK |
| 忘了 ClientToScreen | 截图抓到屏幕左上角 | 客户区坐标是相对的 |
| 忘了 CloseHandle | 跑久了崩 | 句柄泄漏 |
| 忘了声明 DPI | 坐标差 1.25 倍 | DPI 虚拟化 |
| 把所有可见窗口都算进去 | 找到一堆 0×0 的小窗口 | 要按尺寸过滤（工具窗口、托盘图标也是窗口） |

最后一个坑值得展开：**Windows 里"窗口"的概念非常宽泛**。任务栏、开始菜单、输入法候选框、每个托盘图标，都是窗口。所以 `list_windows` 必须过滤：

- `IsWindowVisible` 为真
- 标题非空
- 客户区宽高 ≥ 某个阈值（比如 200×200）

---

## 七、验收

```powershell
python tests\t03_winfind.py
```

**游戏必须开着。**

验收会检查 9 项，其中最关键的三项：

1. **导入 `winfind` 后，逻辑尺寸 == 物理尺寸**（证明你真的声明了 DPI 感知）
2. **找到的窗口进程名是 `Jantama_MahjongSoul.exe`**
3. **按算出来的 bbox 截图，图不是纯色**（证明 ClientToScreen 算对了，且游戏不是独占全屏）

第 3 项失败时，看它打印的提示 —— 会区分"纯黑"和"其他"两种原因。

---

## 八、自测题

**Q1** `GetClientRect` 返回 `(0, 0, 1600, 900)`。这个窗口的客户区左上角在屏幕上的坐标是多少？

**Q2** 你在 125% 缩放的机器上**没有**声明 DPI 感知。`ImageGrab` 给你 1920×1080 的图，`GetClientRect` 给你 `(0,0,1600,900)`（窗口是全屏的）。你按 `(0,0,1600,900)` 去裁剪，会裁到画面的哪一部分？

**Q3** 为什么 `EnumWindows` 的回调必须返回 `True` 或 `False`，而不是 `void`？

**Q4** `QueryFullProcessImageNameW` 的 `size` 参数为什么要 `byref`？

<details>
<summary>答案</summary>

**A1** 不知道 —— `GetClientRect` 不提供这个信息，它只给你尺寸。
必须再调 `ClientToScreen(hwnd, &origin)` 才能拿到屏幕坐标。**这是本课最容易漏的一步。**

**A2** 会裁到画面的**左上角 1600×900 区域**，也就是全图的 **83%**。
而且裁出来的牌会比实际小 1.25 倍 —— 因为你的坐标系是逻辑的，图是物理的。
**这个错误不会报任何异常**，你只会看到"识别结果莫名其妙全是错的"。

**A3** 因为它既是"是否继续枚举"的控制信号，也是 EnumWindows 的返回值来源。
返回 `FALSE` 会让 `EnumWindows` 提前停止并把 `FALSE` 返回给调用者 —— 这是一种"提前退出 + 报告失败"的合并设计。
C++ 里很多枚举 API 都是这个套路（`EnumChildWindows`、`EnumFontFamilies`）。

**A4** 因为它是**出参**：API 需要把"实际写入的字符数"写回到你的变量里。
传值的话，ctypes 只把当前值复制给 API，API 改的是副本，你的变量永远是 1024。
**任何需要 API 写回结果的参数，都必须传地址。**

</details>

---

## 九、完成后

```powershell
git add -A
git commit -m "L03: 窗口查找"
git tag L03-done
```

然后进 **L04 · 封装采集器**，把 `screenshot.py` 和 `winfind.py` 合成一个有状态的 `Capture` 类 —— 那一课会把你 L01 欠的"相对路径"账一起还掉。
