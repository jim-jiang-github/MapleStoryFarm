@echo off

rem NOTE: Keep this file ASCII/ANSI with CRLF line endings.
rem Double-click starts the WebUI. Mode selection happens inside the page;
rem optional CLI arguments are forwarded for diagnostics.
setlocal
cd /d "%~dp0"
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

set "HANDOFF=%APPDATA%\MapleStoryFarm\launcher_handoff.json"
if defined MAPLE_DATA_DIR set "HANDOFF=%MAPLE_DATA_DIR%\launcher_handoff.json"
if exist "%HANDOFF%" del /f /q "%HANDOFF%"

echo Python : %PICKED%
echo Service: http://127.0.0.1:8765
echo Close this window to stop the service.
echo.

"%PICKED%" "webui\server.py" --open %*
set "RC=%errorlevel%"

rem A selected launch mode may retire this starter process on purpose.
rem The launcher writes a handoff marker before starting the replacement.
if exist "%HANDOFF%" goto :handoff

rem ---- post-mortem: exact exit time + full process list at that moment ----
rem python's own records in service.log stop at startup; how it died is not visible there.
>> "webui\service.log" echo [%date% %time%] python exited exit=%RC%
>> "webui\service.log" tasklist

echo.
echo Service stopped. (exit code %RC% ^| see webui\service.log)
pause
exit /b %RC%

:handoff
if exist "%HANDOFF%" del /f /q "%HANDOFF%"
echo.
echo Mode switched. The new service takes over in the background.
echo This console can be closed.
pause
exit /b 0
