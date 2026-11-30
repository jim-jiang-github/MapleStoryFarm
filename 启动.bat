@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title MapleStoryFarm

rem 带参数直接执行，不进菜单：  启动.bat 1   /   启动.bat 4 --once
set "PICK=%~1"
if defined PICK goto :run

:menu
cls
echo.
echo   ================  MapleStoryFarm  ================
echo.
echo     1. 启动预览           普通权限：预览 / 识别 / 硬件按键挂机
echo     2. 管理员启动         软件注入按键、寻路调试需要（会弹 UAC）
echo     3. 外网访问           带口令启动 + 内网穿透
echo     4. 自动寻路爬到顶     真机、管理员、已标定参数
echo     5. 寻路单帧校准       只定位不发键，检查定位是否对得上
echo     6. 打包 exe
echo     0. 退出
echo.
echo   ==================================================
echo.
choice /c 1234560 /n /m "  请按数字键选择: "
if errorlevel 7 exit /b 0
set "PICK=%errorlevel%"

:run
echo.
if "%PICK%"=="1" call "scripts\start.bat"
if "%PICK%"=="2" call "scripts\navdbg_admin.bat" --open
if "%PICK%"=="3" call "scripts\wan.bat"
if "%PICK%"=="4" call "scripts\go_top.bat" %2 %3 %4 %5 %6 %7 %8 %9
if "%PICK%"=="5" call "scripts\go_top.bat" --once
if "%PICK%"=="6" call "scripts\build.bat"
if "%PICK%"=="0" exit /b 0
if defined PICK if "%~1"=="" goto :menu
exit /b 0
