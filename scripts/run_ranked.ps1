<#
.SYNOPSIS
    Launches the Plants vs. Zombies Heroes ranked bot powered by Gemini 4 Hydrogen (Medium).
.EXAMPLE
    .\scripts\run_ranked.ps1
    .\scripts\run_ranked.ps1 -MaxMatches 5 -Side plants
    .\scripts\run_ranked.ps1 -Connect 127.0.0.1:5555
    .\scripts\run_ranked.ps1 -Backend window -WindowTitle "Plants vs. Zombies"
#>
[CmdletBinding()]
param(
    [string]$Config = "config\bot.yaml",
    [ValidateSet("", "adb", "window")]
    [string]$Backend = "",
    [string]$Serial = "",
    [string]$Connect = "",
    [string]$WindowTitle = "",
    [ValidateSet("", "auto", "plants", "zombies")]
    [string]$Side = "",
    [string]$Deck = "",
    [int]$MaxMatches = -1,
    [ValidateSet("", "low", "medium", "high", "xhigh")]
    [string]$ThinkingLevel = "",
    [switch]$DryRun,
    [switch]$Gemini,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    $BotExe = Join-Path $RepoRoot ".venv\Scripts\pvzh-bot.exe"
    if (-not (Test-Path $BotExe)) {
        throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
    }

    $ArgsList = @("run", "--config", $Config)
    if ($Backend) { $ArgsList += @("--backend", $Backend) }
    if ($Serial) { $ArgsList += @("--serial", $Serial) }
    if ($Connect) { $ArgsList += @("--connect", $Connect) }
    if ($WindowTitle) { $ArgsList += @("--window-title", $WindowTitle) }
    if ($Side) { $ArgsList += @("--side", $Side) }
    if ($Deck) { $ArgsList += @("--deck", $Deck) }
    if ($MaxMatches -ge 0) { $ArgsList += @("--max-matches", $MaxMatches.ToString()) }
    if ($ThinkingLevel) { $ArgsList += @("--thinking-level", $ThinkingLevel) }
    if ($DryRun) { $ArgsList += "--dry-run" }
    if ($Gemini) { $ArgsList += "--gemini" }
    if ($ExtraArgs) { $ArgsList += $ExtraArgs }

    Write-Host "Starting PvZ Heroes Ranked Bot (Local CV + Solver default; pass -Gemini for API mode)..." -ForegroundColor Cyan
    & $BotExe @ArgsList
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
