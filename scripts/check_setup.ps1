<#
.SYNOPSIS
    Verifies setup, lists devices, and optionally pings Gemini 4 Hydrogen (Medium).
#>
[CmdletBinding()]
param(
    [ValidateSet("", "adb", "window")]
    [string]$Backend = "",
    [string]$Serial = "",
    [string]$Connect = "",
    [string]$WindowTitle = "",
    [switch]$PingModel,
    [switch]$CaptureTest
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    $BotExe = Join-Path $RepoRoot ".venv\Scripts\pvzh-bot.exe"
    if (-not (Test-Path $BotExe)) {
        throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
    }

    $SharedArgs = @()
    if ($Backend) { $SharedArgs += @("--backend", $Backend) }
    if ($Serial) { $SharedArgs += @("--serial", $Serial) }
    if ($Connect) { $SharedArgs += @("--connect", $Connect) }
    if ($WindowTitle) { $SharedArgs += @("--window-title", $WindowTitle) }

    $DoctorArgs = @("doctor") + $SharedArgs
    if ($PingModel) { $DoctorArgs += "--ping-model" }
    & $BotExe @DoctorArgs
    $DoctorExit = $LASTEXITCODE

    Write-Host ""
    $DevicesArgs = @("devices")
    if ($WindowTitle) { $DevicesArgs += @("--window-title", $WindowTitle) }
    & $BotExe @DevicesArgs

    if ($CaptureTest) {
        Write-Host ""
        $CaptureArgs = @("capture", "--out", "runs\calibration_capture.png") + $SharedArgs
        & $BotExe @CaptureArgs
    }

    exit $DoctorExit
} finally {
    Pop-Location
}
