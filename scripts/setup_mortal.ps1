# 在项目 .vendor/ 下准备隔离的 Python 3.12 + Mortal 推理运行时。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\setup_mortal.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_mortal.ps1 -Force
#
# 这个脚本不修改系统 Python，也不写入全局 PATH。下载源优先国内镜像。

param(
    [switch]$Force,
    [switch]$SkipS42,
    [string]$PythonVersion = "3.12.10",
    [string]$TorchVersion = "2.5.1"
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Vendor = Join-Path $Repo ".vendor"
$PyDir = Join-Path $Vendor "python312"
$PyExe = Join-Path $PyDir "python.exe"
$MortalDir = Join-Path $Vendor "mortal-akagi"
$PipIndex = "https://mirrors.aliyun.com/pypi/simple/"

New-Item -ItemType Directory -Force -Path $Vendor | Out-Null

if ($Force -or -not (Test-Path $PyExe)) {
    Write-Host "[1/6] 下载 Python $PythonVersion 嵌入式运行时..."
    $zip = Join-Path $Vendor "python312-embed.zip"
    $url = "https://registry.npmmirror.com/-/binary/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -TimeoutSec 300
    New-Item -ItemType Directory -Force -Path $PyDir | Out-Null
    Expand-Archive -Path $zip -DestinationPath $PyDir -Force
    Remove-Item $zip -Force
    $pth = Join-Path $PyDir "python312._pth"
    (Get-Content $pth) -replace '^#import site', 'import site' | Set-Content $pth
}
& $PyExe --version

$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_NO_CACHE_DIR = "1"
$env:PIP_INDEX_URL = $PipIndex
$env:PIP_TRUSTED_HOST = "mirrors.aliyun.com"

if ($Force -or -not (Test-Path (Join-Path $PyDir "Lib\site-packages\pip"))) {
    Write-Host "[2/6] 安装 pip..."
    $getPip = Join-Path $PyDir "get-pip.py"
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -UseBasicParsing -TimeoutSec 180
    & $PyExe $getPip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "pip 安装失败" }
}

Write-Host "[3/6] 安装基础依赖..."
& $PyExe -m pip install --no-warn-script-location --progress-bar off `
    "numpy==1.26.4" "requests>=2.28" filelock typing-extensions sympy networkx jinja2 fsspec
if ($LASTEXITCODE -ne 0) { throw "基础依赖安装失败" }

$torchOk = $false
if (-not $Force -and (Test-Path (Join-Path $PyDir "Lib\site-packages\torch\__init__.py"))) {
    & $PyExe -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"
    $torchOk = ($LASTEXITCODE -eq 0)
}
if (-not $torchOk) {
    Write-Host "[4/6] 安装 torch $TorchVersion CPU..."
    $torchUrl = "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-$TorchVersion%2Bcpu-cp312-cp312-win_amd64.whl"
    & $PyExe -m pip install --no-deps --force-reinstall --progress-bar off $torchUrl
    if ($LASTEXITCODE -ne 0) { throw "torch 安装失败" }
    & $PyExe -c "import torch; print('torch', torch.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "torch 导入失败" }
}

if ($Force -or -not (Test-Path (Join-Path $MortalDir "model.py"))) {
    Write-Host "[5/6] 获取 Mortal Python 适配与预编译 libriichi..."
    if (Test-Path $MortalDir) { Remove-Item -Recurse -Force $MortalDir }
    git clone --depth 1 https://github.com/shinkuan/Akagi-MjaiBot-Mortal.git $MortalDir
    if ($LASTEXITCODE -ne 0) { throw "Mortal 适配仓库获取失败" }
}

$S42Path = Join-Path $Vendor "mortal-s42.pth"
if (-not $SkipS42 -and ($Force -or -not (Test-Path $S42Path))) {
    Write-Host "[5.5/6] 下载 Mortal-S42 权重（约 42 MB）..."
    $s42Url = "https://hf-mirror.com/haor/Mortal-S42/resolve/main/weights/s42-inference.pth"
    curl.exe -L --fail --silent --show-error -o $S42Path $s42Url
    if ($LASTEXITCODE -ne 0) { throw "Mortal-S42 权重下载失败" }
}

Write-Host "[6/6] 加载模型定义与预编译扩展..."
$env:MAJSOUL_EYE_MORTAL_VENDOR = $MortalDir
"" | & $PyExe (Join-Path $PSScriptRoot "mortal_local_bot.py") 0
$loadCode = $LASTEXITCODE
Remove-Item Env:MAJSOUL_EYE_MORTAL_VENDOR -ErrorAction SilentlyContinue
$LASTEXITCODE = $loadCode
if ($LASTEXITCODE -ne 0) { throw "libriichi 或模型环境导入失败" }

Write-Host ""
Write-Host "完成。"
Write-Host "  Mortal 启动器： scripts\mortal_local.cmd <player_id>"
if (Test-Path $S42Path) {
    Write-Host "  当前优先权重： $S42Path"
} else {
    Write-Host "  当前权重：     $MortalDir\mortal.pth（安装测试用轻量权重）"
}
Write-Host "  替换权重时请保持 Mortal 兼容格式；模型细节见 docs\MJAI.md。"
