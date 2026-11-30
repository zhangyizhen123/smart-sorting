# 智能分拣项目：Windows 一键配置开发环境（队友接手用）
#
# 用法（在仓库根目录）：
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1            # CPU 开发环境 + 自检
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Train     # 另建 GPU 训练环境（需 NVIDIA 显卡）
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -SkipChecks
# 或者直接双击根目录的「一键配置环境.cmd」。
#
# 做的事：
#   1. 找 Python（优先 3.14，其次 3.13），建 .venv-vision，按 vision/requirements-handoff.txt 锁定版本安装；
#      PyTorch 官方源连不上时，自动改用 PyPI 上同版本的 torch（CPU 版）。
#   2. 检查 git、gcc、arm-none-eabi-gcc、ssh 是否可用，缺了就打印安装方法（不自动装系统软件）。
#   3. 跑 scripts\run_checks.ps1（Python 单元测试、STM32 主机测试、任务表一致性检查）。
# 不会：读写密钥、改系统设置、连 MaixCAM 或 STM32、启动训练。

param(
    [switch]$Train,
    [switch]$SkipChecks
)

$ErrorActionPreference = 'Continue'   # 原生命令写 stderr 时不在 PowerShell 5.1 里误抛异常，靠 $LASTEXITCODE 判断
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Say($msg) { Write-Host "[setup] $msg" -ForegroundColor Cyan }
function Warn($msg) { Write-Host "[setup] $msg" -ForegroundColor Yellow }
function Has($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# ---------- 1. Python ----------
$pyCmd = $null
foreach ($v in @('3.14', '3.13')) {
    if (Has 'py') {
        try { & py "-$v" -c "import sys" 2>$null | Out-Null } catch { }
        if ($LASTEXITCODE -eq 0) { $pyCmd = @('py', "-$v"); break }
    }
}
if (-not $pyCmd -and (Has 'python')) {
    $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
    if ($ver -in @('3.13', '3.14')) { $pyCmd = @('python') }
}
if (-not $pyCmd) {
    Warn '没找到 Python 3.14 或 3.13。请先安装（任选其一）：'
    Warn '  winget install -e --id Python.Python.3.13'
    Warn '  或从 https://www.python.org/downloads/windows/ 下载 64 位安装包，勾选 "Add python.exe to PATH" 和 "py launcher"'
    exit 1
}
Say ("使用 Python：" + ($pyCmd -join ' '))

function New-Venv($dir, $reqFile, $torchFallbackIndex) {
    $py = Join-Path $Root "$dir\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        Say "新建虚拟环境 $dir"
        if ($pyCmd.Length -gt 1) { & $pyCmd[0] $pyCmd[1] -m venv $dir | Out-Host } else { & $pyCmd[0] -m venv $dir | Out-Host }
        if ($LASTEXITCODE -ne 0) { throw "建 $dir 失败" }
    } else {
        Say "$dir 已存在，只补装依赖（不重建）"
    }
    & $py -m pip install --upgrade pip -q | Out-Host
    Say "按 $reqFile 安装锁定依赖（第一次约 5–15 分钟）"
    & $py -m pip install -r $reqFile | Out-Host
    if ($LASTEXITCODE -ne 0) {
        if (-not $torchFallbackIndex) { throw "安装 $reqFile 失败" }
        Warn 'PyTorch 官方源安装失败，改用 PyPI 上同版本的 torch 重试（CPU 版，功能与测试结果一致）'
        $tmp = Join-Path $env:TEMP 'smart_sorting_req_pypi.txt'
        (Get-Content $reqFile -Encoding UTF8) |
            Where-Object { $_ -notmatch 'download\.pytorch\.org' } |
            ForEach-Object { $_ -replace '\+cpu', '' } |
            Set-Content $tmp -Encoding UTF8
        & $py -m pip install -r $tmp | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "安装依赖失败，请把上面的报错发给 Claude" }
    }
    & $py -m pip check | Out-Host
    return $py
}

$venvPy = New-Venv '.venv-vision' 'vision\requirements-handoff.txt' $true
& $venvPy -c "import torch, ultralytics, cv2; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| opencv', cv2.__version__)"

if ($Train) {
    # GPU 训练环境：torch cu132 只在 PyTorch 官方源有，失败时不回退（PyPI 上没有对应 CUDA 版）。
    $trainPy = New-Venv '.venv-train' 'vision\requirements-gpu-cu132.txt' $false
    & $trainPy -c "import torch; print('CUDA 可用:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
}

# ---------- 2. 其他工具 ----------
$tools = @(
    @{ n = 'git';               need = '必需';   hint = 'winget install -e --id Git.Git' },
    @{ n = 'gcc';               need = '改固件/跑 STM32 主机测试时需要'; hint = 'winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT  （装完重开终端；也可用 MSYS2 的 mingw-w64-ucrt-x86_64-gcc）' },
    @{ n = 'arm-none-eabi-gcc'; need = '要自己编译 STM32 hex 时才需要'; hint = 'winget install -e --id Arm.GnuArmEmbeddedToolchain  （或 https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads ）；烧录用 STM32CubeProgrammer 或 FlyMcu' },
    @{ n = 'ssh';               need = '连 MaixCAM / 训练机时需要'; hint = 'Windows 10/11 自带 OpenSSH 客户端；没有就在「设置 → 系统 → 可选功能」里添加 OpenSSH 客户端' }
)
foreach ($t in $tools) {
    if (Has $t.n) { Say ("{0,-18} 已安装" -f $t.n) }
    else { Warn ("{0,-18} 未安装（{1}）：{2}" -f $t.n, $t.need, $t.hint) }
}

$sshCfg = Join-Path $env:USERPROFILE '.ssh\config'
if (-not ((Test-Path $sshCfg) -and (Select-String -Path $sshCfg -Pattern '^\s*Host\s+.*\bmaixcam\b' -Quiet))) {
    Warn '还没有 ssh 别名 maixcam。需要连 MaixCAM 时，按 docs\环境搭建.md 第 4 节把模板加进 ~\.ssh\config。'
}

# ---------- 3. 自检 ----------
if (-not $SkipChecks) {
    & (Join-Path $PSScriptRoot 'run_checks.ps1')
    exit $LASTEXITCODE
}
Say '完成。之后可随时运行 scripts\run_checks.ps1 自检。'
