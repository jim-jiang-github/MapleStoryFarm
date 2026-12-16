@echo off

rem NOTE: Keep this file ASCII/ANSI with CRLF line endings.
rem cmd parses .bat in the system ANSI codepage; non-ASCII text can break.
setlocal
cd /d "%~dp0.."
title Build MapleStoryFarm exe

set "PICKED="
set "CUDA=cu128"
if defined MAPLE_CUDA set "CUDA=%MAPLE_CUDA%"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_python.ps1" -Build -Cuda %CUDA%
if errorlevel 1 (
    echo [ERROR] Environment setup failed. Build was not started.
    echo.
    pause
    exit /b 1
)
for /f "delims=" %%P in ('powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_python.ps1" -PathOnly') do set "PICKED=%%P"
if not defined PICKED (
    echo [ERROR] Could not locate the user Python environment.
    pause
    exit /b 1
)

echo Python : %PICKED%
echo CUDA   : %CUDA%
echo Building: takes several minutes ^(torch is big^). Keep this window open.
echo.

"%PICKED%" "scripts\packaging\build_exe.py" %*
set "RC=%errorlevel%"

echo.
if "%RC%"=="0" (
    echo Build done. Directory build: copy dist\MapleStoryFarm.
    echo Onefile build: copy dist\MapleStoryFarm.exe and dist\MapleStoryFarmSimulator.
) else (
    echo Build FAILED ^(exit code %RC%^). Check the errors above.
)
echo.
pause
exit /b %RC%
