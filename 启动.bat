@echo off
rem Pure ASCII on purpose: cmd mis-parses UTF-8 batch files (multi-byte text
rem gets cut at read-buffer boundaries and executed as commands).
rem The Chinese menu is drawn by scripts\menu.ps1.
setlocal
cd /d "%~dp0"
title MapleStoryFarm

rem With an argument, skip the menu:   <this>.bat 1
set "PICK=%~1"
if defined PICK goto :run

:menu
cls
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\menu.ps1"
set "PICK=%errorlevel%"
if "%PICK%"=="0" exit /b 0

:run
if "%PICK%"=="0" exit /b 0
if not "%PICK%"=="1" if not "%PICK%"=="2" if not "%PICK%"=="3" if not "%PICK%"=="4" (
    echo [ERROR] Invalid selection: %PICK%
    exit /b 1
)
echo.
if "%PICK%"=="1" call "scripts\start.bat"
if "%PICK%"=="2" call "scripts\navdbg_admin.bat" --open
if "%PICK%"=="3" call "scripts\debug.bat"
if "%PICK%"=="4" call "packaging\build.bat"
set "RC=%errorlevel%"
if "%~1"=="" goto :menu
exit /b %RC%
