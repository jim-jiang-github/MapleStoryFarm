@echo off
rem ============================================================
rem  Start the WebUI service as Administrator (UAC).
rem
rem  Why: the game runs elevated. Software key injection (SendInput)
rem  from a non-elevated process is silently dropped by Windows UIPI.
rem  The single-step debugger /navdbg needs this to actually move the
rem  character when "software injection" is selected.
rem
rem  Double-click this file and answer "Yes" on the UAC prompt.
rem  Then open http://127.0.0.1:8765/navdbg (or refresh the panel).
rem  Close this window to stop the service.
rem ============================================================
setlocal
cd /d "%~dp0"

net session >nul 2>&1
if not errorlevel 1 goto :elevated
echo [!] Requesting administrator privileges (UAC)...
echo     Please click "Yes" on the UAC prompt.
set "SELF=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:SELF -WorkingDirectory (Split-Path -Parent $env:SELF) -Verb RunAs } catch { exit 1 }"
if errorlevel 1 (
    echo [!] Elevation failed or cancelled.
    pause
    exit /b 1
)
exit /b 0

:elevated
set "PY=C:\Python312\python.exe"
if not exist "%PY%" set "PY=python"
echo.
echo   Admin   : YES (SendInput software injection available)
echo   Python  : %PY%
echo   Service : http://127.0.0.1:8765/navdbg
echo   Close this window to stop the service.
echo.
"%PY%" "webui\server.py"
echo.
echo   Service stopped. (exit code %errorlevel%)
pause
