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
rem  Then open the URL printed in the NEW window (it has ?k=token),
rem  go to /navdbg and press Ctrl+F5 to force-refresh.
rem  Extra args are forwarded to webui/server.py, e.g.
rem     navdbg_admin.bat --open        auto-open the browser
rem  To use another port: set PREVIEW_PORT=8766 before starting.
rem  Close the new window to stop the service.
rem ============================================================
setlocal
cd /d "%~dp0.."

net session >nul 2>&1
if not errorlevel 1 goto :elevated
echo [!] Requesting administrator privileges (UAC)...
echo     Please click "Yes" on the UAC prompt.
set "SELF=%~f0"
set "ARGS=%*"
if not defined ARGS set "ARGS=--default"
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Start-Process -FilePath $env:SELF -WorkingDirectory (Split-Path -Parent $env:SELF) -Verb RunAs -ArgumentList $env:ARGS } catch { exit 1 }"
if errorlevel 1 (
    echo [!] Elevation failed or cancelled.
    pause
    exit /b 1
)
exit /b 0

:elevated
set "EXTRA=%*"
if "%EXTRA%"=="--default" set "EXTRA="

set "PICKED="
set "USER_VENV=%LOCALAPPDATA%\Programs\MapleStoryFarm\venv\Scripts\python.exe"
for %%C in ("%USER_VENV%" ".venv\Scripts\python.exe" "C:\Python312\python.exe" "python") do (
    if not defined PICKED (
        %%~C -c "import sys; assert sys.version_info >= (3,10); import numpy,cv2,win32gui,fastapi,uvicorn,mss,scipy" >nul 2>nul
        if not errorlevel 1 set "PICKED=%%~C"
    )
)
if not defined PICKED (
    echo [ERROR] No Python with numpy / opencv-python / pywin32 /
    echo         fastapi / uvicorn / mss found. Install the deps first.
    pause
    exit /b 1
)

echo.
echo   Admin   : YES (SendInput software injection available)
echo   Python  : %PICKED%
echo   Service : http://127.0.0.1:8765/navdbg
echo   URL     : use the address printed in this window (has ?k=token).
echo             If 8765 is busy the port auto-shifts (8766+).
echo   Input   : page starts READ-ONLY - pick "software injection" to move.
echo   Args    : %EXTRA%
echo   Tip     : Ctrl+F5 in the browser after restarting the service.
echo   Close this window to stop the service.
echo.
"%PICKED%" "webui\server.py" %EXTRA%
echo.
echo   Service stopped. (exit code %errorlevel%)
pause
