param(
  [string]$Python = "",
  [string]$VenvPath = ".venv",
  [switch]$NoHardware,
  [switch]$InstallPython
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if ($PSVersionTable.PSEdition -eq "Desktop") {
  $env:PSModulePath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\Modules;$env:PSModulePath"
}
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "CamHeartBeat requires 64-bit Windows."
}

if ([IO.Path]::IsPathRooted($VenvPath)) {
  $VenvRoot = [IO.Path]::GetFullPath($VenvPath)
} else {
  $VenvRoot = [IO.Path]::GetFullPath((Join-Path $ProjectRoot $VenvPath))
}
$RuntimeRoot = Join-Path $ProjectRoot ".runtime"
$RuntimePath = Join-Path $RuntimeRoot "python-3.12.10"
$RuntimePython = Join-Path $RuntimePath "tools\python.exe"
$PyExe = Join-Path $VenvRoot "Scripts\python.exe"

function Get-CompatiblePython {
  param([string]$Exe, [string[]]$PythonArgs = @())
  try {
    $Lines = @(& $Exe @PythonArgs -I -X utf8 -c "import sys,struct; print('.'.join(map(str,sys.version_info[:3]))); print(struct.calcsize('P')*8)" 2>$null)
    if ($LASTEXITCODE -ne 0 -or $Lines.Count -lt 2) { return $null }
    $Version = [version]$Lines[0].Trim()
    if ($Version -lt [version]"3.10" -or $Version -ge [version]"3.13" -or $Lines[1].Trim() -ne "64") {
      return $null
    }
    return @{ Exe = $Exe; Version = $Version }
  } catch {
    return $null
  }
}

function Find-CompatiblePython {
  if ($Python) {
    $Info = Get-CompatiblePython $Python
    if ($null -eq $Info) { throw "Specified Python must be 64-bit Python 3.10, 3.11, or 3.12: $Python" }
    return $Info
  }
  if (Test-Path -LiteralPath $RuntimePython) {
    $Info = Get-CompatiblePython $RuntimePython
    if ($null -eq $Info) { throw "The project Python runtime is incomplete: $RuntimePath" }
    return $Info
  }
  if (Test-Path -LiteralPath $PyExe) {
    $Info = Get-CompatiblePython $PyExe
    if ($null -ne $Info) { return $Info }
  }
  return $null
}

function Install-LocalPython {
  $PackageUrl = "https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg"
  $ExpectedHash = "0EB85C2DFCCCCF1B17352DE4C397F69194035B7D37149EACC16F1147D93DE3B8"
  New-Item -ItemType Directory -Path $RuntimeRoot -Force | Out-Null
  if (Test-Path -LiteralPath $RuntimePath) {
    throw "The project Python runtime is incomplete: $RuntimePath"
  }
  $Id = [guid]::NewGuid().ToString("N")
  $Archive = Join-Path $RuntimeRoot ("python-3.12.10-" + $Id + ".zip")
  $Staging = Join-Path $RuntimeRoot ("python-staging-" + $Id)
  Write-Host "Downloading Python 3.12.10 for this project..."
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Invoke-WebRequest -Uri $PackageUrl -OutFile $Archive -UseBasicParsing -TimeoutSec 180
  if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $ExpectedHash) {
    throw "Python package checksum does not match. Installation stopped."
  }
  Expand-Archive -LiteralPath $Archive -DestinationPath $Staging
  $Info = Get-CompatiblePython (Join-Path $Staging "tools\python.exe")
  if ($null -eq $Info) { throw "Downloaded Python runtime could not be started." }
  Move-Item -LiteralPath $Staging -Destination $RuntimePath
  return Get-CompatiblePython $RuntimePython
}

$PythonInfo = Find-CompatiblePython
if ($null -eq $PythonInfo) {
  if (-not $InstallPython) {
    throw "64-bit Python 3.10-3.12 was not found. Run start.bat to install it automatically."
  }
  $PythonInfo = Install-LocalPython
}
if ($null -eq $PythonInfo) { throw "No compatible Python runtime is available." }

if ($NoHardware) {
  $Requirements = Join-Path $ProjectRoot "requirements-platform-basic.txt"
} else {
  $Requirements = Join-Path $ProjectRoot "requirements-platform.txt"
}
if (-not (Test-Path -LiteralPath $Requirements)) { throw "Requirements file not found: $Requirements" }

Write-Host "Project: $ProjectRoot"
Write-Host "Python: $($PythonInfo.Exe) ($($PythonInfo.Version))"
Write-Host "Environment: $VenvRoot"
if (Test-Path -LiteralPath $VenvRoot) {
  if (-not (Test-Path -LiteralPath $PyExe) -or $null -eq (Get-CompatiblePython $PyExe)) {
    throw "Existing virtual environment is incomplete or incompatible: $VenvRoot"
  }
} else {
  & $PythonInfo.Exe -I -X utf8 -m venv $VenvRoot
  if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}

Write-Host "Installing project dependencies..."
& $PyExe -I -X utf8 -m pip install --disable-pip-version-check -r $Requirements
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. Check the network and retry." }
if ($NoHardware) {
  $Imports = "import flask,cv2,numpy,scipy,imageio_ffmpeg,torch,torchvision,timm,einops,neurokit2,retinaface,h5py"
} else {
  $Imports = "import flask,cv2,numpy,scipy,imageio_ffmpeg,hid,bleak,serial,torch,torchvision,timm,einops,neurokit2,retinaface,h5py"
}
& $PyExe -I -X utf8 -c $Imports
if ($LASTEXITCODE -ne 0) { throw "Installed dependencies could not be imported." }
if (-not $NoHardware) {
  $Hash = (Get-FileHash -LiteralPath $Requirements -Algorithm SHA256).Hash
  Set-Content -LiteralPath (Join-Path $VenvRoot "camheartbeat-requirements.sha256") -Value $Hash -Encoding ASCII -NoNewline
}
Write-Host "Installation complete."
