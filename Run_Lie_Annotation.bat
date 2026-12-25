@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Python312\python.exe"
if not exist "%PY%" set "PY=python"

echo MapleStoryFarm Lie Detector - Manual Annotation
echo Source: %%APPDATA%%\MapleStoryFarm\debug and debug\pass
echo Manual points are saved to each session's manual_annotations.json.
echo.

"%PY%" tools\lie_frame_reviewer.py %*
set "RC=%ERRORLEVEL%"
echo.
if not "%LIE_REAL_NO_PAUSE%"=="1" pause
exit /b %RC%
