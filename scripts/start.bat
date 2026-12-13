@echo off

rem NOTE: This file MUST stay GBK(ANSI)-encoded with CRLF line endings.
rem       cmd parses .bat in the system ANSI codepage - saving it as UTF-8
rem       garbles the Chinese filename below and the call fails.
setlocal enabledelayedexpansion
cd /d "%~dp0.."
title Capture Preview

set "PICKED="
set "USER_VENV=%LOCALAPPDATA%\Programs\MapleStoryFarm\venv\Scripts\python.exe"
for %%C in ("%USER_VENV%" ".venv\Scripts\python.exe" "python" "C:\Users\JimJiang\.workbuddy\binaries\python\versions\3.13.12\python.exe") do (
    if not defined PICKED (
        %%~C -c "import sys; assert sys.version_info >= (3,10); import mss,cv2,fastapi,uvicorn,win32gui,numpy,scipy" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)

if not defined PICKED (
    echo [ERROR] No usable Python found ^(need 3.10+ with mss, opencv-python, fastapi, uvicorn, pywin32, numpy, scipy^).
    echo         Run the launcher and choose option 5 to install the environment.
    echo.
    pause
    exit /b 1
)

echo Python : %PICKED%
echo Service: http://127.0.0.1:8765
echo Close this window to stop the service.
echo.

"%PICKED%" "webui\server.py" --open %*

rem ---- post-mortem: exact exit time + full process list at that moment ----
rem python's own records in service.log stop at startup; how it died is not visible there.
>> "webui\service.log" echo [%date% %time%] python exited exit=%errorlevel%
>> "webui\service.log" tasklist

echo.
echo Service stopped. (exit code %errorlevel% ^| see webui\service.log)
pause
