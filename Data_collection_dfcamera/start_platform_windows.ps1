param(
  [string]$VenvPath = ".venv",
  [string]$HostAddress = "127.0.0.1",
  [int]$Port = 5000,
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$PyExe = Join-Path $ProjectRoot (Join-Path $VenvPath "Scripts\python.exe")
if (-not (Test-Path $PyExe)) {
  throw "Virtual environment not found. Run .\install_windows.ps1 first."
}

Write-Host "Starting CamHeartBeat: http://${HostAddress}:$Port"
if (-not $NoBrowser) {
  Start-Job -ScriptBlock {
    param($Url)
    Start-Sleep -Seconds 2
    Start-Process $Url
  } -ArgumentList "http://${HostAddress}:$Port" | Out-Null
}
& $PyExe run_platform.py --host $HostAddress --port $Port
