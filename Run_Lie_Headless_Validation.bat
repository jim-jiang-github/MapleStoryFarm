@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Python312\python.exe"
if not exist "%PY%" set "PY=python"

echo MapleStoryFarm Lie Detector - Headless Validation
echo Pipeline: production 640 YOLO + live candidate post-processing + causal tracker.
echo Source: %%APPDATA%%\MapleStoryFarm\debug and debug\pass
echo Only folders with manual_annotations.json are validated.
echo Detection output is cached; tracker changes replay without rerunning YOLO.
echo.

"%PY%" tools\lie_headless_validation.py %*
set "RC=%ERRORLEVEL%"

echo.
echo Reports: %~dp0test\manual\lie_headless_validation\results
if not "%LIE_HEADLESS_NO_PAUSE%"=="1" pause
exit /b %RC%
