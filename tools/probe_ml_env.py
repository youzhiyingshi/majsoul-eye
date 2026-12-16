import importlib
import subprocess
import sys

for m in ("numpy", "PIL", "onnxruntime", "torch", "torchvision", "cv2", "ultralytics"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod, '__version__', '?')}")
    except Exception:
        print(f"  {m:14s} 未安装")

print("\n--- pip 联网探测（限时 20 秒）---")
try:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "--dest",
         str(__import__("tempfile").gettempdir()) + r"\pipprobe", "six", "--timeout", "8"],
        capture_output=True, text=True, timeout=20)
    tail = (r.stdout or "") + (r.stderr or "")
    print("\n".join(tail.strip().splitlines()[-4:]))
    print("返回码:", r.returncode)
except subprocess.TimeoutExpired:
    print("超时 —— 20 秒内连不上 PyPI")
