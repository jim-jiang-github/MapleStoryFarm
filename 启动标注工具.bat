@echo off
setlocal
cd /d "%~dp0"

set "PICKED="
for %%C in ("C:\Python312\python.exe" "python") do (
    if not defined PICKED (
        %%~C -c "import numpy,cv2,win32gui,fastapi,uvicorn,mss" >nul 2>nul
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
echo   Tool    : manual minimap annotation / map matching
echo   Python  : %PICKED%
echo   URL     : http://127.0.0.1:8767/
echo   Note    : this tool does NOT need Administrator. Use the regular
echo             navdbg tool only after you applied the matched map.
echo   Close this window to stop the tool.
echo.
"%PICKED%" -m uvicorn webui.maptool:app --host 127.0.0.1 --port 8767
echo.
echo   Tool stopped. (exit code %errorlevel%)
pause

