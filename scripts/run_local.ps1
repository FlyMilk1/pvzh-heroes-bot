<#
.SYNOPSIS
    Launches the local CV + RapidOCR + Expectimax PvZ Heroes ranked bot (no GEMINI_API_KEY required).
.EXAMPLE
    .\scripts\run_local.ps1
    .\scripts\run_local.ps1 -Side plants -Deck PMC
#>
[CmdletBinding()]
param(
    [string]$Config = "config\bot.yaml",
    [ValidateSet("plants", "zombies", "auto")]
    [string]$Side = "plants",
    [string]$Deck = "",
    [int]$MaxSteps = 0,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    $BotExe = Join-Path $RepoRoot ".venv\Scripts\pvzh-bot.exe"
    if (-not (Test-Path $BotExe)) {
        throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
    }

    $ArgsList = @("local", "--config", $Config, "--side", $Side)
    if ($Deck) { $ArgsList += @("--deck", $Deck) }
    if ($MaxSteps -gt 0) { $ArgsList += @("--max-steps", $MaxSteps.ToString()) }
    if ($DryRun) { $ArgsList += "--dry-run" }

    Write-Host "Starting Local CV + RapidOCR + Expectimax PvZ Heroes Bot..." -ForegroundColor Green
    & $BotExe @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
