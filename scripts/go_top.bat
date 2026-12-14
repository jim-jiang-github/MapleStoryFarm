@echo off
rem ============================================================
rem  One-click: let the character try to climb to the TOP of the map.
rem  Uses SOFTWARE key injection (SendInput) and therefore REQUIRES
rem  administrator rights. This script relaunches itself via UAC.
rem  (CH9329 HID board is no longer the default - it stopped answering.)
rem
rem  Safety: keys are sent ONLY while the game window is in front.
rem          Switch away -> all keys released immediately.
rem          Ctrl-C stops and releases all keys.
rem  Output: .tmp/image\nav\go_top\<timestamp>\  (frames + track.jsonl + report.json)
rem ============================================================
setlocal
cd /d "%~dp0.."

net session >nul 2>&1
if not errorlevel 1 goto :elevated
echo [!] Requesting administrator privileges (UAC)...
echo     Please click "Yes" on the UAC prompt.
set "SELF=%~f0"
set "ARGS=%*"
if not defined ARGS set "ARGS=--default"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:SELF -WorkingDirectory (Split-Path -Parent $env:SELF) -Verb RunAs -ArgumentList $env:ARGS } catch { exit 1 }"
if errorlevel 1 (
    echo [!] Elevation failed or cancelled.
    pause
    exit /b 1
)
exit /b 0

:elevated
set "EXTRA=%*"
if "%EXTRA%"=="--default" set "EXTRA="

set "PICKED="
for /f "delims=" %%P in ('powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_python.ps1" -PathOnly') do set "PICKED=%%P"
if not exist "%PICKED%" (
    echo [ERROR] Project Python environment not found.
    echo         Run the launcher and choose option 1 to set up the environment.
    pause
    exit /b 1
)
"%PICKED%" -c "import numpy,cv2,win32gui" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Project Python environment is missing required packages.
    echo         Run the launcher and choose option 1 to install dependencies.
    pause
    exit /b 1
)

echo.
echo   Python : %PICKED%
echo   Admin  : YES
echo   Input  : software SendInput (no CH9329 board needed)
echo   Jump   : up=78 dx=105 minup=30 inset=20 shape=vert/45deg tinset=12 (calibrated)
echo   Grid   : step_len=40 walk_lead=0 (one walk step calibration)
echo   Target : TOP of the map
echo   Note   : keep the GAME window in front while running.
echo            Switching away releases all keys and pauses. Ctrl-C stops.
echo   Args   : %EXTRA%
echo.

"%PICKED%" "tools\nav_autorun.py" --input soft --jump-up 78 --jump-dx 105 --jump-min-up 30 --land-inset 20 --step-len 40 --walk-lead 0 --jump-shape --takeoff-inset 12 --cruise --speed-brake 0.10 --max-seconds 180 %EXTRA%

echo.
echo   Auto-run stopped. Results are under .tmp/image\nav\go_top\
echo   (report.json = how high it climbed / where it got stuck)
pause
