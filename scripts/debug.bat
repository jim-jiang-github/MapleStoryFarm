@echo off
rem Build the video simulator only when needed, then start debug mode.
setlocal
cd /d "%~dp0.."

set "PICKED="
set "USER_VENV=%LOCALAPPDATA%\Programs\MapleStoryFarm\venv\Scripts\python.exe"
for %%C in ("%USER_VENV%" ".venv\Scripts\python.exe" "python" "C:\Users\JimJiang\.workbuddy\binaries\python\versions\3.13.12\python.exe") do (
    if not defined PICKED (
        %%~C -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)

if not defined PICKED (
    echo [ERROR] No usable Python found.
    pause
    exit /b 1
)

"%PICKED%" build_simulator.py --if-needed
if errorlevel 1 (
    echo.
    echo Simulator build failed. Debug mode was not started.
    pause
    exit /b 1
)

call "scripts\start.bat" --debug-frames
