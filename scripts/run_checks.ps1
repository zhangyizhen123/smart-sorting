# 智能分拣项目：交付前自检（Windows）
#   powershell -ExecutionPolicy Bypass -File scripts\run_checks.ps1
# 依次跑：Python 单元测试、STM32 主机测试（三组协议/控制/流 + f103_remote 纯逻辑）、任务表一致性检查。
# gcc 不在 PATH 时跳过 C 测试并标为「未跑」，不算通过。

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = Join-Path $Root '.venv-vision\Scripts\python.exe'
if (-not (Test-Path $py)) { Write-Host '没有 .venv-vision，请先运行 scripts\setup_env.ps1' -ForegroundColor Red; exit 1 }

$results = [ordered]@{}
function Run($name, [scriptblock]$block) {
    Write-Host "`n==== $name ====" -ForegroundColor Cyan
    & $block
    $results[$name] = if ($LASTEXITCODE -eq 0) { '通过' } else { '失败' }
}

Run 'Python 单元测试' { & $py -m unittest discover -s vision/tests -p 'test_*.py' }

if (Get-Command gcc -ErrorAction SilentlyContinue) {
    $out = Join-Path $env:TEMP 'smart_sorting_ctest'
    New-Item -ItemType Directory -Force $out | Out-Null
    $cflags = @('-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic')
    Run 'STM32 protocol' { gcc @cflags -Ifirmware/stm32 firmware/stm32/test_sorting_protocol.c -o "$out\p.exe"; if ($LASTEXITCODE -eq 0) { & "$out\p.exe" } }
    Run 'STM32 controller' { gcc @cflags -Ifirmware/stm32 firmware/stm32/sorting_controller.c firmware/stm32/test_sorting_controller.c -o "$out\c.exe"; if ($LASTEXITCODE -eq 0) { & "$out\c.exe" } }
    Run 'STM32 stream' { gcc @cflags -Ifirmware/stm32 firmware/stm32/sorting_stream.c firmware/stm32/sorting_controller.c firmware/stm32/test_sorting_stream.c -o "$out\s.exe"; if ($LASTEXITCODE -eq 0) { & "$out\s.exe" } }
    Run 'f103_remote 逻辑' { gcc @cflags -Ifirmware/f103_remote firmware/f103_remote/f103_logic.c firmware/f103_remote/test_f103_logic.c -o "$out\f.exe"; if ($LASTEXITCODE -eq 0) { & "$out\f.exe" } }
} else {
    $results['STM32 主机测试'] = '未跑（没装 gcc）'
}

Run '任务表一致性' { & $py scripts/update_task_tracker.py check }

Write-Host "`n==== 汇总 ====" -ForegroundColor Cyan
$bad = $false
foreach ($k in $results.Keys) {
    $v = $results[$k]
    $color = if ($v -eq '通过') { 'Green' } elseif ($v -like '未跑*') { 'Yellow' } else { 'Red' }
    if ($v -eq '失败') { $bad = $true }
    Write-Host ("{0,-20} {1}" -f $k, $v) -ForegroundColor $color
}
if ($bad) { exit 1 } else { exit 0 }
