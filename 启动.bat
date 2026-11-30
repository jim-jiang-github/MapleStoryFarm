@echo off
rem Pure ASCII on purpose: cmd mis-parses UTF-8 batch files (multi-byte text
rem gets cut at read-buffer boundaries and executed as commands).
rem The Chinese menu is drawn by scripts\menu.ps1.
setlocal
cd /d "%~dp0"
title MapleStoryFarm

rem With an argument, skip the menu:   <this>.bat 1     <this>.bat 4 --once
set "PICK=%~1"
if defined PICK goto :run

:menu
cls
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\menu.ps1"
set "PICK=%errorlevel%"
if "%PICK%"=="0" exit /b 0

:run
echo.
if "%PICK%"=="1" call "scripts\start.bat"
if "%PICK%"=="2" call "scripts\navdbg_admin.bat" --open
if "%PICK%"=="3" call "scripts\wan.bat"
if "%PICK%"=="4" call "scripts\go_top.bat" %2 %3 %4 %5 %6 %7 %8 %9
if "%PICK%"=="5" call "scripts\go_top.bat" --once
if "%PICK%"=="6" call "scripts\build.bat"
if "%~1"=="" goto :menu
exit /b 0
