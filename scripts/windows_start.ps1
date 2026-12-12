#requires -Version 5.1
<#
.SYNOPSIS
  Start an already-installed XIONA instance on Windows (repeat launches).
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_start.ps1
#>
[CmdletBinding()]
param(
  [string]$ProjectRoot = $(if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } else { (Get-Location).Path }),
  [string]$BindHost = '127.0.0.1',
  [int]$Port = 8420
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ProjectRoot
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

$xiona = Join-Path $ProjectRoot '.venv\Scripts\xiona.exe'
$webIndex = Join-Path $ProjectRoot 'apps\web\dist\index.html'
if (-not (Test-Path -LiteralPath $xiona -PathType Leaf)) {
  throw "XIONA is not installed in .venv yet ($xiona missing). Run scripts\windows_quickstart.ps1 first."
}
if (-not (Test-Path -LiteralPath $webIndex -PathType Leaf)) {
  throw "Web UI is not built yet ($webIndex missing). Run scripts\windows_quickstart.ps1 first."
}

$url = "http://${BindHost}:$Port/"
Write-Host "Starting XIONA at $url  (Ctrl+C to stop)" -ForegroundColor Green
& $xiona serve --host $BindHost --port $Port
if ($LASTEXITCODE -ne 0) { throw "xiona serve exited with code $LASTEXITCODE" }
