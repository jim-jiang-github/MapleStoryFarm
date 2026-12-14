@echo off
rem Start debug mode without requiring a packaged simulator.
setlocal
cd /d "%~dp0.."

call "scripts\start.bat" --debug-frames
exit /b %errorlevel%
