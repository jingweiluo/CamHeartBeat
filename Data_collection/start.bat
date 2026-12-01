@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [CamHeartBeat] .venv was not found.
  echo Please double-click install.bat first.
  echo.
  pause
  exit /b 1
)

echo [CamHeartBeat] Starting platform...
echo [CamHeartBeat] Browser will open: http://127.0.0.1:5000
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_platform_windows.ps1"

echo.
if errorlevel 1 (
  echo [CamHeartBeat] Start failed, error code: %errorlevel%
)
echo [CamHeartBeat] Platform stopped.
pause
