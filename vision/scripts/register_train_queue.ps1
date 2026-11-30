# Register the scheduled task that runs train_queue.py tick on the borrowed GPU laptop (D-38).
#
# Run once, in the training account, from the repository root:
#   powershell -ExecutionPolicy Bypass -File vision\scripts\register_train_queue.ps1
#
# The task runs every 5 minutes and at logon. It is allowed to start on battery on purpose: the tick itself
# is what notices the laptop was unplugged and stops the training job. S4U lets it run while the account is
# not logged on interactively (for example when only reached over SSH) without storing a password.
param(
    [string]$Python = (Join-Path $PSScriptRoot "..\..\.venv-gpu\Scripts\python.exe"),
    [string]$TaskName = "SmartSortingTrainQueue",
    [int]$EveryMinutes = 5
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$python = (Resolve-Path $Python).Path
$script = Join-Path $root "vision\scripts\train_queue.py"

$action = New-ScheduledTaskAction -Execute $python -Argument "`"$script`" tick" -WorkingDirectory $root
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes)
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($repeat, $logon) -Settings $settings `
    -Principal $principal -Force | Out-Null
Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State
