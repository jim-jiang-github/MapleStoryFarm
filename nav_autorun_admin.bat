@echo off
rem Auto-pathfinding launcher. Keep this file ASCII/GBK-compatible with CRLF.
rem The game runs elevated: SendInput from a non-elevated process is dropped by UIPI,
rem so this script relaunches itself via UAC before sending any key.
setlocal
cd /d "%~dp0"

net session >nul 2>&1
if not errorlevel 1 goto :elevated
echo [!] Requesting administrator privileges (UAC)...
set "SELF=%~f0"
set "ARGS=%*"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:SELF -WorkingDirectory (Split-Path -Parent $env:SELF) -Verb RunAs -ArgumentList $env:ARGS } catch { exit 1 }"
if errorlevel 1 (
    echo [!] Elevation failed or cancelled.
    pause
    exit /b 1
)
exit /b 0

:elevated
echo Running as Administrator - software key injection is available.
set "PICKED="
for %%C in ("python" "C:\Python312\python.exe") do (
    if not defined PICKED (
        %%~C -c "import numpy,cv2,win32gui" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)
if not defined PICKED (
    echo [ERROR] No Python with numpy / opencv-python / pywin32 found.
    pause
    exit /b 1
)
echo Python: %PICKED%
echo Tip: run "nav_autorun_admin.bat --once" first to verify locating + anchor_dy.
echo Args : %*
echo.
"%PICKED%" "tools\nav_autorun.py" %*
echo.
echo Auto-run stopped. (exit code %errorlevel%)
pause
