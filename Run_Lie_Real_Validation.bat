@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Python312\python.exe"
if not exist "%PY%" set "PY=python"

echo TimeSaver Lie Detector - Real Hardware Validation
echo Pipeline: simulator, production 640 YOLO + shared causal temporal fusion, CH9329 mouse, GetCursorPos.
echo Primary weight: %%APPDATA%%\TimeSaver\resources\models\lie_detector\cpu\best.pt
echo Temporal weights: %%APPDATA%%\TimeSaver\resources\models\lie_detector\temporal\v2style.pt
echo Source: %%APPDATA%%\TimeSaver\debug
echo Only folders with manual_annotations.json are validated, including debug\pass.
echo Sessions reaching the 99%% hit-rate threshold are moved into debug\pass.
echo CH9329 hardware mouse will take control during the run.
echo.

"%PY%" tools\lie_real_validation.py --include-pass --pass-rate 0.99 %*
set "RC=%ERRORLEVEL%"

echo.
echo Reports: %~dp0test\manual\lie_real_validation\results
if not "%LIE_REAL_NO_PAUSE%"=="1" pause
exit /b %RC%
