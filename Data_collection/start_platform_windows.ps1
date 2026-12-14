param(
  [string]$VenvPath = ".venv",
  [string]$HostAddress = "127.0.0.1",
  [int]$Port = 5000,
  [string]$Device = "",
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if ($PSVersionTable.PSEdition -eq "Desktop") {
  $env:PSModulePath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\Modules;$env:PSModulePath"
}
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
if ([IO.Path]::IsPathRooted($VenvPath)) {
  $VenvRoot = [IO.Path]::GetFullPath($VenvPath)
} else {
  $VenvRoot = [IO.Path]::GetFullPath((Join-Path $ProjectRoot $VenvPath))
}
$PyExe = Join-Path $VenvRoot "Scripts\python.exe"
$Stamp = Join-Path $VenvRoot "camheartbeat-requirements.sha256"
$Requirements = Join-Path $ProjectRoot "requirements-platform.txt"
$ExpectedHash = (Get-FileHash -LiteralPath $Requirements -Algorithm SHA256).Hash
$NeedsSetup = -not (Test-Path -LiteralPath $PyExe) -or -not (Test-Path -LiteralPath $Stamp)
if (-not $NeedsSetup) {
  $NeedsSetup = (Get-Content -Raw -LiteralPath $Stamp).Trim() -ne $ExpectedHash
}
if (-not $NeedsSetup) {
  # Windows PowerShell treats redirected native stderr as an error record even
  # when Python succeeds; a dependency may emit a harmless import warning.
  $SavedErrorAction = $ErrorActionPreference
  try {
    $ErrorActionPreference = "Continue"
    & $PyExe -I -X utf8 -c "import flask,cv2,numpy,scipy,imageio_ffmpeg,hid,bleak,serial,torch,torchvision,timm,einops,neurokit2" 2>$null
    $NeedsSetup = $LASTEXITCODE -ne 0
  } finally {
    $ErrorActionPreference = $SavedErrorAction
  }
}
if ($NeedsSetup) {
  Write-Host "Preparing the project environment. The first run requires Internet access."
  & (Join-Path $ProjectRoot "install_windows.ps1") -VenvPath $VenvRoot -InstallPython
}

if ($Port -lt 1 -or $Port -gt 65535) { throw "Port must be between 1 and 65535." }
$Address = [System.Net.IPAddress]::Parse($HostAddress)
$SelectedPort = $null
$LastPort = [Math]::Min($Port + 99, 65535)
for ($Candidate = $Port; $Candidate -le $LastPort; $Candidate++) {
  $Listener = [System.Net.Sockets.TcpListener]::new($Address, $Candidate)
  try {
    $Listener.Start()
    $SelectedPort = $Candidate
    break
  } catch [System.Net.Sockets.SocketException] {
  } finally {
    $Listener.Stop()
  }
}
if ($null -eq $SelectedPort) { throw "No available port found starting at $Port." }
$Url = "http://${HostAddress}:$SelectedPort"
Write-Host "Starting CamHeartBeat: $Url"
if ($SelectedPort -ne $Port) { Write-Host "Port $Port is in use; using port $SelectedPort instead." }

$BrowserJob = $null
if (-not $NoBrowser) {
  $BrowserJob = Start-Job -ArgumentList $Url -ScriptBlock {
    param($Address)
    $ProgressPreference = "SilentlyContinue"
    for ($Attempt = 0; $Attempt -lt 60; $Attempt++) {
      try {
        $Response = Invoke-WebRequest -Uri "$Address/api/status" -UseBasicParsing -TimeoutSec 1
        if ($Response.StatusCode -eq 200) { Start-Process $Address; return }
      } catch { }
      Start-Sleep -Milliseconds 500
    }
  }
}
try {
  $RunArgs = @((Join-Path $ProjectRoot "run_platform.py"), "--host", $HostAddress, "--port", $SelectedPort)
  if ($Device) {
    $RunArgs += @("--device", $Device)
  }
  & $PyExe -X utf8 -E -s @RunArgs
  $ExitCode = $LASTEXITCODE
} finally {
  if ($BrowserJob) {
    Stop-Job -Job $BrowserJob -ErrorAction SilentlyContinue
    Remove-Job -Job $BrowserJob -Force -ErrorAction SilentlyContinue
  }
}
if ($ExitCode -ne 0) { throw "CamHeartBeat exited with code $ExitCode." }
