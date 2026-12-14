@echo off

rem NOTE: This file MUST stay GBK(ANSI)-encoded with CRLF line endings.
rem       cmd parses .bat in the system ANSI codepage - saving it as UTF-8
rem       garbles the Chinese filename below and the call fails.
setlocal
cd /d "%~dp0.."
title Capture Preview

set "PICKED="
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_python.ps1"
if errorlevel 1 (
    echo [ERROR] Environment setup failed. Service was not started.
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
echo Service: http://127.0.0.1:8765
echo Close this window to stop the service.
echo.

"%PICKED%" "webui\server.py" --open %*
set "RC=%errorlevel%"

rem ---- post-mortem: exact exit time + full process list at that moment ----
rem python's own records in service.log stop at startup; how it died is not visible there.
>> "webui\service.log" echo [%date% %time%] python exited exit=%RC%
>> "webui\service.log" tasklist

echo.
echo Service stopped. (exit code %RC% ^| see webui\service.log)
pause
exit /b %RC%
