param(
  [string]$Python = "",
  [string]$VenvPath = ".venv",
  [switch]$NoHardware,
  [switch]$InstallPython
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Resolve-PythonCommand {
  param([string]$Preferred)

  if ($Preferred) {
    return @{ Exe = $Preferred.Trim().Trim([char]34, [char]39); Args = @() }
  }
  return $null
}

function Get-PythonVersion {
  param([string]$Exe, [string[]]$Args)

  $VersionText = & $Exe @Args -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
  if ($LASTEXITCODE -ne 0 -or -not $VersionText) {
    throw "Failed to read Python version from $Exe."
  }
  return [version]($VersionText.Trim())
}

function Get-PythonInfo {
  param([string]$Exe, [string[]]$Args)

  $Exe = $Exe.Trim().Trim([char]34, [char]39)
  $Lines = @(& $Exe @Args -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'); print(sys.executable)")
  if ($LASTEXITCODE -ne 0 -or $Lines.Count -lt 2) {
    throw "Failed to read Python info from $Exe."
  }
  $ResolvedExe = $Lines[1].Trim().Trim([char]34, [char]39)
  return @{
    Version = [version]($Lines[0].Trim())
    Exe = $ResolvedExe
    Args = @()
    Display = (($Exe + " " + ($Args -join " ")).Trim())
  }
}

function Assert-CompatiblePython {
  param([version]$Version, [string]$Source)

  if ($Version -lt [version]"3.10.0" -or $Version -ge [version]"3.13.0") {
    throw "$Source is Python $Version. CamHeartBeat requires Python 3.10-3.12. Install Python 3.10/3.11/3.12 and check 'Add python.exe to PATH'."
  }
}

function Test-CompatiblePython {
  param($PythonCommand)

  if ($null -eq $PythonCommand) {
    return $false
  }
  try {
    $Version = Get-PythonVersion $PythonCommand.Exe $PythonCommand.Args
    return ($Version -ge [version]"3.10.0" -and $Version -lt [version]"3.13.0")
  } catch {
    return $false
  }
}

function Convert-ToCompatiblePythonInfo {
  param($Candidate)

  try {
    $Info = Get-PythonInfo $Candidate.Exe $Candidate.Args
    if ($Info.Version -ge [version]"3.10.0" -and $Info.Version -lt [version]"3.13.0") {
      return $Info
    }
  } catch {
    return $null
  }
  return $null
}

function Resolve-CompatiblePythonCommand {
  param([string]$Preferred)

  $Candidates = @()
  if ($Preferred) {
    $Candidates += @{ Exe = $Preferred; Args = @() }
  }
  if (Get-Command py -ErrorAction SilentlyContinue) {
    $Candidates += @{ Exe = "py"; Args = @("-3.12") }
    $Candidates += @{ Exe = "py"; Args = @("-3.11") }
    $Candidates += @{ Exe = "py"; Args = @("-3.10") }
    $Candidates += @{ Exe = "py"; Args = @("-3") }
  }
  if (Get-Command python -ErrorAction SilentlyContinue) {
    $Candidates += @{ Exe = "python"; Args = @() }
  }
  if (Get-Command python3 -ErrorAction SilentlyContinue) {
    $Candidates += @{ Exe = "python3"; Args = @() }
  }
  $LocalAppData = [Environment]::GetFolderPath("LocalApplicationData")
  $KnownPaths = @(
    (Join-Path $LocalAppData "Programs\Python\Python312\python.exe"),
    (Join-Path $LocalAppData "Programs\Python\Python311\python.exe"),
    (Join-Path $LocalAppData "Programs\Python\Python310\python.exe")
  )
  foreach ($Path in $KnownPaths) {
    if (Test-Path $Path) {
      $Candidates += @{ Exe = $Path; Args = @() }
    }
  }

  foreach ($Candidate in $Candidates) {
    $Info = Convert-ToCompatiblePythonInfo $Candidate
    if ($null -ne $Info) {
      return $Info
    }
  }
  return $null
}

function Install-Python311 {
  if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "Compatible Python was not found and winget is unavailable. Install Python 3.11/3.12 manually from https://www.python.org/downloads/ and check 'Add python.exe to PATH'."
  }

  Write-Host "Compatible Python 3.10-3.12 was not found."
  Write-Host "Installing Python 3.11 via winget..."
  & winget install --id Python.Python.3.11 --source winget --scope user --accept-package-agreements --accept-source-agreements
  if ($LASTEXITCODE -ne 0) {
    throw "winget failed to install Python 3.11. Install Python 3.11/3.12 manually and check 'Add python.exe to PATH'."
  }

  $MachinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
  $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  $env:Path = "$MachinePath;$UserPath"
}

function Remove-ProjectVenv {
  param([string]$Path)

  if (-not (Test-Path $Path)) {
    return
  }
  $ResolvedVenv = Resolve-Path -LiteralPath $Path
  if (-not $ResolvedVenv.Path.StartsWith($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to remove venv outside project: $($ResolvedVenv.Path)"
  }
  Remove-Item -LiteralPath $ResolvedVenv.Path -Recurse -Force
}

$PythonCommand = Resolve-CompatiblePythonCommand $Python
$NeedsPythonInstall = ($null -eq $PythonCommand)
if ($NeedsPythonInstall) {
  if ($InstallPython) {
    Install-Python311
    $PythonCommand = Resolve-CompatiblePythonCommand $Python
  } else {
    throw "Compatible Python was not found. Run install.bat to auto-install Python 3.11, or install Python 3.10-3.12 manually and check 'Add python.exe to PATH'."
  }
}

if ($null -eq $PythonCommand) {
  throw "Python 3.11 installation finished, but no compatible Python command was found. Close this window and double-click install.bat again, or install Python manually with PATH enabled."
}

$BasePythonVersion = $PythonCommand.Version
Assert-CompatiblePython $BasePythonVersion ("Base Python command '" + $PythonCommand.Exe + "'")

if ($NoHardware) {
  $Requirements = "requirements-platform-basic.txt"
  Write-Host "Installing minimal camera/rPPG dependencies without CMS50E/BLE extras."
} else {
  $Requirements = "requirements-platform.txt"
  Write-Host "Installing full Web data-collection dependencies."
}

if (-not (Test-Path $Requirements)) {
  throw "Requirements file not found: $Requirements"
}

Write-Host "Project: $ProjectRoot"
Write-Host "Virtual environment: $VenvPath"
Write-Host ("Base Python: " + $BasePythonVersion)

$PyExe = Join-Path $ProjectRoot (Join-Path $VenvPath "Scripts\python.exe")
if (Test-Path $PyExe) {
  try {
    $VenvPythonVersion = Get-PythonVersion $PyExe @()
    Write-Host ("Existing venv Python: " + $VenvPythonVersion)
    if ($VenvPythonVersion -lt [version]"3.10.0" -or $VenvPythonVersion -ge [version]"3.13.0") {
      Write-Host "Existing .venv uses an incompatible Python version. Recreating .venv..."
      Remove-ProjectVenv $VenvPath
    }
  } catch {
    Write-Host "Existing .venv is broken and cannot run Python. Recreating .venv..."
    Remove-ProjectVenv $VenvPath
  }
} elseif (Test-Path $VenvPath) {
  Write-Host "Existing .venv folder is incomplete. Recreating .venv..."
  Remove-ProjectVenv $VenvPath
}

if (-not (Test-Path $PyExe)) {
  Write-Host ("Python command: " + $PythonCommand.Exe)
  if ($PythonCommand.Display) {
    Write-Host ("Detected from: " + $PythonCommand.Display)
  }
  & $PythonCommand.Exe -m venv $VenvPath
}

$PyExe = Join-Path $ProjectRoot (Join-Path $VenvPath "Scripts\python.exe")
if (-not (Test-Path $PyExe)) {
  throw "Virtual environment Python not found: $PyExe"
}

$VenvPythonVersion = Get-PythonVersion $PyExe @()
Assert-CompatiblePython $VenvPythonVersion "Virtual environment"

& $PyExe -m pip install --upgrade pip setuptools wheel
& $PyExe -m pip install -r $Requirements

Write-Host ""
Write-Host "Install complete."
Write-Host "Start the platform with:"
Write-Host "  .\$VenvPath\Scripts\python.exe run_platform.py"
Write-Host ""
Write-Host "Then open:"
Write-Host "  http://127.0.0.1:5000"
