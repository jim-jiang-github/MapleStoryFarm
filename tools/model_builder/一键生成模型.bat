@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

set "PY=python"
where py >nul 2>nul
if not errorlevel 1 (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=py -3.12"
)

echo ============================================================
echo  MapleStoryFarm - YOLO Model Builder
echo  Working directory: %~dp0
echo  Put one .pt file in this folder, then run this BAT.
echo ============================================================
echo.

%PY% "%~dp0build_models.py"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo Build completed.
) else (
  echo Build failed. Exit code: %RC%
)
echo.
pause
endlocal & exit /b %RC%
