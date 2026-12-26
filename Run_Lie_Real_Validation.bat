@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Python312\python.exe"
if not exist "%PY%" set "PY=python"

echo MapleStoryFarm Lie Detector - Real Hardware Validation
echo Pipeline: preloaded simulator, production YOLO, causal tracker, CH9329 mouse, GetCursorPos.
echo Source: %%APPDATA%%\MapleStoryFarm\debug
echo Only direct folders with manual_annotations.json are validated.
echo debug\pass is skipped. Sessions above 95%% hit rate are moved into debug\pass.
echo CH9329 hardware mouse will take control during the run.
echo.

"%PY%" tools\lie_real_validation.py %*
set "RC=%ERRORLEVEL%"

echo.
echo Reports: %~dp0test\manual\lie_real_validation\results
if not "%LIE_REAL_NO_PAUSE%"=="1" pause
exit /b %RC%
