@echo off

rem NOTE: This file MUST stay GBK(ANSI)-encoded with CRLF line endings.
rem       cmd parses .bat in the system ANSI codepage - saving it as UTF-8
rem       garbles the Chinese text below and the output breaks.
setlocal enabledelayedexpansion
cd /d "%~dp0.."
title Build MapleStoryFarm exe

rem ---- pick a Python that has PyInstaller: system python first, then the fixed local install ----
set "PICKED="
set "USER_VENV=%LOCALAPPDATA%\Programs\MapleStoryFarm\venv\Scripts\python.exe"
for %%C in ("%USER_VENV%" ".venv\Scripts\python.exe" "python" "C:\Users\JimJiang\.workbuddy\binaries\python\versions\3.13.12\python.exe") do (
    if not defined PICKED (
        %%~C -c "import PyInstaller" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)

if not defined PICKED (
    echo [ERROR] No Python with PyInstaller found. Run: pip install pyinstaller ultralytics openvino
    echo.
    pause
    exit /b 1
)

echo Python : %PICKED%
echo Building: takes several minutes ^(torch is big^). Keep this window open.
echo.

"%PICKED%" build_exe.py %*
set "RC=%errorlevel%"

echo.
if "%RC%"=="0" (
    echo Build done. Copy the whole dist\MapleStoryFarm folder to the target machine and run MapleStoryFarm.exe.
) else (
    echo Build FAILED ^(exit code %RC%^). Check the errors above.
)
echo.
pause
