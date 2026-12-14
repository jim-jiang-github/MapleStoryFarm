@echo off
rem Pure ASCII on purpose: cmd mis-parses UTF-8 batch files.
rem Double-click starts the WebUI in normal mode. The three launch modes are
rem selected inside the WebUI startup page; legacy numeric arguments still work.
setlocal
cd /d "%~dp0"
title MapleStoryFarm

set "PICK=%~1"
if not defined PICK set "PICK=1"
if "%PICK%"=="0" exit /b 0
if "%PICK%"=="1" goto :normal
if "%PICK%"=="2" goto :admin
if "%PICK%"=="3" goto :debug
if "%PICK%"=="4" goto :build

echo [ERROR] Invalid selection: %PICK%
exit /b 1

:normal
call "scripts\start.bat"
exit /b %errorlevel%

:admin
call "scripts\navdbg_admin.bat" --open
exit /b %errorlevel%

:debug
call "scripts\debug.bat"
exit /b %errorlevel%

:build
call "packaging\build.bat"
exit /b %errorlevel%