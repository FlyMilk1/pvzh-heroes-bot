<#
.SYNOPSIS
    Sets up the local Python virtual environment and installs pvzh-heroes-bot.
.DESCRIPTION
    Idempotent Windows PowerShell setup script. Uses `uv` when available, otherwise falls back
    to standard `python -m venv`. Creates `.env` from `.env.example` if missing.
#>
[CmdletBinding()]
param(
    [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    $VenvDir = Join-Path $RepoRoot ".venv"
    $VenvPython = Join-Path $VenvDir "Scripts\python.exe"
    $VenvBot = Join-Path $VenvDir "Scripts\pvzh-bot.exe"

    $UvCmd = Get-Command uv -ErrorAction SilentlyContinue

    if (-not (Test-Path $VenvPython)) {
        Write-Host "Creating virtual environment at $VenvDir..." -ForegroundColor Cyan
        if ($UvCmd) {
            & $UvCmd.Source venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create virtual environment."
        }
    } else {
        Write-Host "Using existing virtual environment at $VenvDir." -ForegroundColor DarkGray
    }

    Write-Host "Installing pvzh-heroes-bot and dependencies..." -ForegroundColor Cyan
    if ($UvCmd) {
        & $UvCmd.Source pip install --python $VenvPython -e ".[dev]"
    } else {
        & $VenvPython -m pip install --upgrade pip
        & $VenvPython -m pip install -e ".[dev]"
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed."
    }

    $EnvFile = Join-Path $RepoRoot ".env"
    $EnvExample = Join-Path $RepoRoot ".env.example"
    if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
        Copy-Item $EnvExample $EnvFile
        Write-Host "Created .env from .env.example. Open .env and set your GEMINI_API_KEY." -ForegroundColor Yellow
    }

    if (-not $SkipDoctor) {
        Write-Host "`nRunning environment check (pvzh-bot doctor)..." -ForegroundColor Cyan
        & $VenvBot doctor
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Setup finished, but doctor flagged missing configuration (e.g., GEMINI_API_KEY in .env)." -ForegroundColor Yellow
        }
    }

    Write-Host "`nSetup complete. Next steps:" -ForegroundColor Green
    Write-Host "  1. Set GEMINI_API_KEY in .env"
    Write-Host "  2. Connect your Android device/emulator (or open PvZ Heroes window)"
    Write-Host "  3. Test safely: .\scripts\run_dry_run.ps1"
    Write-Host "  4. Play ranked: .\scripts\run_ranked.ps1"
} finally {
    Pop-Location
}
