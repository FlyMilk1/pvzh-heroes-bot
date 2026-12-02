<#
.SYNOPSIS
    Runs the bot in safe dry-run mode (analyzes screenshots and logs planned actions without clicking).
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RunnerScript = Join-Path $PSScriptRoot "run_ranked.ps1"
& $RunnerScript -DryRun @ExtraArgs
exit $LASTEXITCODE
