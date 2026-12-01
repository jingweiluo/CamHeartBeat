@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo [CamHeartBeat] Installing dependencies...
echo [CamHeartBeat] This may take several minutes on first run.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1" -InstallPython

echo.
if errorlevel 1 (
  echo [CamHeartBeat] Install failed, error code: %errorlevel%
  echo If automatic Python install failed, install Python 3.11/3.12 manually and enable "Add python.exe to PATH".
) else (
  echo [CamHeartBeat] Install complete. Double-click start.bat to open the platform.
)
pause
