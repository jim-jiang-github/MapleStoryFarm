@echo off
rem ============================================================
rem  One-click: let the character try to climb to the TOP of the map.
rem  Uses the CH9329 hardware HID board (auto-detect COM port).
rem  Hardware HID = a real USB keyboard, so NO admin / UAC needed.
rem
rem  Safety: keys are sent ONLY while the game window is in front.
rem          Switch away -> all keys released immediately.
rem          Ctrl-C stops and releases all keys.
rem
rem  Output: .image\nav\go_top\<timestamp>\  (frames + track.jsonl + report.json)
rem ============================================================
setlocal
cd /d "%~dp0"

set "PICKED="
for %%C in ("python" "C:\Python312\python.exe") do (
    if not defined PICKED (
        %%~C -c "import numpy,cv2,win32gui,serial" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)
if not defined PICKED (
    echo [ERROR] No Python with numpy / opencv-python / pywin32 / pyserial found.
    pause
    exit /b 1
)

echo.
echo   Python : %PICKED%
echo   Input  : CH9329 hardware HID (auto-detect, no admin needed)
echo   Target : TOP of the map
echo   Note   : keep the GAME window in front while running.
echo            Switching away releases all keys and pauses. Ctrl-C stops.
echo   Args   : %*
echo.

"%PICKED%" "tools\nav_autorun.py" --input hid --jump-up 78 --max-seconds 180 %*

echo.
echo   Auto-run stopped. Results are under .image\nav\go_top\
echo   (report.json = how high it climbed / where it got stuck)
pause
