@echo off

rem NOTE: This file MUST stay GBK(ANSI)-encoded with CRLF line endings.
rem       cmd parses .bat in the system ANSI codepage - saving it as UTF-8
rem       garbles the Chinese text below and the output breaks.
setlocal
cd /d "%~dp0.."
title Build MapleStoryFarm exe

set "PICKED="
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_python.ps1" -Build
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
echo Building: takes several minutes ^(torch is big^). Keep this window open.
echo.

"%PICKED%" packaging\build_exe.py %*
set "RC=%errorlevel%"

echo.
if "%RC%"=="0" (
    echo Build done. Copy the whole dist\MapleStoryFarm folder to the target machine and run MapleStoryFarm.exe.
) else (
    echo Build FAILED ^(exit code %RC%^). Check the errors above.
)
echo.
pause
exit /b %RC%
