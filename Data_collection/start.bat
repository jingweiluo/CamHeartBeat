@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo [CamHeartBeat] Preparing and starting the platform...
echo [CamHeartBeat] The first run may take several minutes.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_platform_windows.ps1" %*

echo.
if errorlevel 1 (
  echo [CamHeartBeat] Start failed, error code: %errorlevel%
  pause
  exit /b 1
)
echo [CamHeartBeat] Platform stopped.
exit /b 0
