@echo off

rem NOTE: This file MUST stay GBK(ANSI)-encoded with CRLF line endings.
rem       cmd parses .bat in the system ANSI codepage - saving it as UTF-8
rem       garbles the Chinese filename below and the call fails.
setlocal enabledelayedexpansion
cd /d "%~dp0.."
title Capture Preview

set "PICKED="
for %%C in ("python" "C:\Users\JimJiang\.workbuddy\binaries\python\versions\3.13.12\python.exe") do (
    if not defined PICKED (
        %%~C -c "import mss,cv2,fastapi,uvicorn,win32gui,numpy" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)

if not defined PICKED (
    echo [ERROR] No usable Python found ^(need 3.10+ with mss, opencv-python, fastapi, uvicorn, pywin32^).
    echo.
    pause
    exit /b 1
)

echo Python : %PICKED%
echo Service: http://127.0.0.1:8765
echo Close this window to stop the service.
echo.

"%PICKED%" "webui\server.py" --open

rem ---- post-mortem: exact exit time + full process list at that moment ----
rem python's own records in service.log stop at startup; how it died is not visible there.
>> "webui\service.log" echo [%date% %time%] python exited exit=%errorlevel%
>> "webui\service.log" tasklist

echo.
echo Service stopped. (exit code %errorlevel% ^| see webui\service.log)
pause
