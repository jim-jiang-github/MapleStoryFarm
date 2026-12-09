# -*- coding: utf-8 -*-
"""Game window capture -> MJPEG web preview.

Run:  python webui/server.py
Open: http://127.0.0.1:8765

本文件只做装配：设好进程级环境（DPI / 控制台编码）、把各功能模块的路由挂到
FastAPI 应用上、按顺序拉起后台线程。功能本身在各自的包里：

    capture/   游戏窗口与抓屏
    vision/    识别：状态条、怪物检测与跟踪、人物定位、小地图黄点、画面叠加
    bot/       挂机决策
    inputs/    按键出口（软件注入 / CH9329 硬件）
    runtime/   把识别结果接到挂机 / 寻路上的运行时胶水
    web/       FastAPI 应用、内网穿透、各功能的 HTTP 接口
    navui/     寻路调试器与小地图标注工具（可选，缺地图数据时停用）
    infra/     路径、JSON 配置读写、局域网地址、启动与日志
"""
import ctypes
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

# 抓屏坐标必须是物理像素，这一步要在抓屏/窗口调用之前做。
# 不做的话，150% 缩放下 GetClientRect 给的是缩放前的逻辑值（实测物理 2049x1152 的
# 客户区被报成 1366x768），而 mss 按物理像素抓图，抓到的区域比窗口大一圈 → 画面混进
# 别的窗口、人物框和屏蔽区全错位（表现就是「重启一下就好了」）。
# 注意这两个数字是 1.5 倍关系，不是巧合：游戏 Maplestory_Classic.exe 自己是
# **DPI-unaware**，在 150% 下按 1366x768 渲染、再由 Windows 位图拉伸到 2049x1152。
# 我们抓物理像素，所以名字牌的像素尺寸也跟着 ×1.5 —— 换 DPI / RDP 重连后模板尺度
# 必须重标，这就是 char_state["calib_w"] 那套自愈存在的理由。
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # noqa: BLE001  老系统没有这个函数
    ctypes.windll.user32.SetProcessDPIAware()

# 打包成 exe 后控制台默认是 GBK(936)，print 的中文会变成一片乱码
# （「手机(同 WiFi)」变成 `\xca\xd6\xbb\xfa`）。把控制台代码页和 Python 输出
# 一起切到 UTF-8，两边一致才不会花。
if getattr(sys, "frozen", False):
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001  没有控制台（重定向）时无所谓
        pass

import uvicorn

# 各功能包与本文件同目录；直接 `python webui/server.py` 时它已在 sys.path 里，
# 用 uvicorn webui.server:app 方式启动时补一下，免得为了 import 去改运行方式
sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402
from capture import screen, window  # noqa: E402
from infra import bootstrap  # noqa: E402
from runtime import botrun, navbridge, uistate  # noqa: E402,F401
from runtime import lie  # noqa: E402,F401
from vision import (charfinder, detector, explog, masks, minimap,  # noqa: E402,F401
                    motion, render, statusbars)
from web import app as webapp  # noqa: E402
from web import tunnel  # noqa: E402,F401
from web.routes import bars as r_bars  # noqa: E402
from web.routes import bot as r_bot  # noqa: E402
from web.routes import char as r_char  # noqa: E402
from web.routes import debug as r_debug  # noqa: E402
from web.routes import detect as r_detect  # noqa: E402
from web.routes import input_test as r_input_test  # noqa: E402
from web.routes import lie as r_lie  # noqa: E402
from web.routes import masks as r_masks  # noqa: E402
from web.routes import minimap as r_minimap  # noqa: E402
from web.routes import pages as r_pages  # noqa: E402
from web.routes import profiles as r_profiles  # noqa: E402
from web.routes import status as r_status  # noqa: E402
from web.routes import stream as r_stream  # noqa: E402
from web.routes import tunnel as r_tunnel  # noqa: E402
from web.routes import vminput as r_vminput  # noqa: E402

# 寻路依赖 mapdata/ 地图数据，是可选功能：统一经 navfeature 加载，缺数据时
# 拿到的是空实现（见 navui/feature.py），其余功能照常。
from navui import feature as navfeature  # noqa: E402

app = webapp.app

# ---- 后台线程：抓屏最先起，其余各自轮询最新帧 ----
if "--debug-frames" in sys.argv:
    count = screen.grabber.enable_debug_frames()
    print(f"debug frames -> {count} image(s), 1 second each")
screen.start()
statusbars.start()
motion.start()
minimap.start()
charfinder.start()
detector.start()
lie.start()

# ---- 路由 ----
app.include_router(r_tunnel.router)
navfeature.bind(
    screen.grabber,
    render.encode,
    window.bring_to_front,
    navbridge._nav_char_provider,
    navbridge._nav_force_char_reacquire,
)
for _nav_router in navfeature.routers():
    app.include_router(_nav_router)
for _mod in (
    r_pages,
    r_status,
    r_bars,
    r_detect,
    r_input_test,
    r_bot,
    r_minimap,
    r_masks,
    r_char,
    r_stream,
    r_debug,
    r_lie,
    r_vminput,
    r_profiles,
):
    app.include_router(_mod.router)


if __name__ == "__main__":
    # 打包成 exe 之后用户就是双击运行的，不会记得加 --open；
    # 不自动开页面的话，双击只会看到一块黑框，还得自己去浏览器敲地址。
    want_open = ("--open" in sys.argv) or getattr(sys, "frozen", False)

    if bootstrap.port_busy("127.0.0.1", settings.PORT):
        existing_instance = bootstrap._is_our_instance(settings.PORT)
        if existing_instance and screen.grabber.debug_frames is None:
            # 占口的是自家的老实例（双击两次/上次没退干净）：再起一个只会
            # 互相抢屏抢按键，照旧行为——开个页面指过去，自己退出。
            local = f"http://127.0.0.1:{settings.PORT}"
            print(f"already running -> {local}")
            if want_open:
                webbrowser.open(local)
            raise SystemExit(0)
        # 端口被占用时往后找空位；调试模式即使已有普通实例也要另起服务。
        for cand in range(settings.PORT + 1, settings.PORT + 21):
            if not bootstrap.port_busy("127.0.0.1", cand):
                owner = "已有服务" if existing_instance else "别的程序"
                print(f"端口 {settings.PORT} 被{owner}占了 -> 换 {cand}（记住浏览器里"
                      f"的地址以实际打印的为准）")
                settings.PORT = cand
                break
        else:
            print(f"端口 {settings.PORT}~{settings.PORT + 20} 全被占用，起不来；"
                  f"关掉占口的程序再试，或设环境变量 PREVIEW_PORT 指定别的口")
            raise SystemExit(1)

    # 走到这里才是真正要起服务。预览/识别调试默认普通权限启动，避免 UAC。
    # 只有确实需要 SendInput 软件注入时，才用管理员启动（启动.bat 选 2）。
    try:
        _admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                          # noqa: BLE001
        _admin = False

    local = f"http://127.0.0.1:{settings.PORT}"
    tail = f"/?k={settings.PREVIEW_TOKEN}" if settings.PREVIEW_TOKEN else "/"
    open_url = local + tail if settings.PREVIEW_TOKEN else local

    bootstrap._diag_bootstrap()
    bootstrap._log(f"服务启动 port={settings.PORT} pid={os.getpid()} admin={_admin}")

    print(f"preview -> {open_url}   (Ctrl+C to stop)")
    print(f"admin   -> {'YES  软件注入(SendInput)可用' if _admin else 'NO   软件注入会被 UIPI 拦截，需以管理员启动'}")
    if not navfeature.available:
        print(f"寻路    -> 已停用（{navfeature.reason}）；挂机打怪等其它功能照常")
    if settings.HOST in ("0.0.0.0", "::"):
        ips = bootstrap.lan_ipv4()          # 虚拟网卡（Hyper-V/WSL/VMware/VPN）的地址已被滤掉
        if ips:
            for ip in ips:
                print(f"手机(同 WiFi) -> http://{ip}:{settings.PORT}{tail}   ← 在家就用这个，最流畅")
        else:
            print("手机(同 WiFi) -> 没找到可用地址（电脑没连 WiFi / 网线？）")
    if want_open:
        threading.Timer(1.2, lambda: webbrowser.open(open_url)).start()
    if (screen.grabber.debug_frames is not None
            and not getattr(sys, "frozen", False)):
        simulator = (
            Path(__file__).resolve().parent.parent
            / "tools" / "input_simulator.py"
        )
        try:
            subprocess.Popen([
                sys.executable, str(simulator), local,
            ])
        except OSError as e:
            print(f"输入调试窗体启动失败: {e}")
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=settings.HOST,
            port=settings.PORT,
            log_level="warning",
            timeout_graceful_shutdown=3,
        )
    )
    restart_requested = threading.Event()

    def request_restart():
        restart_requested.set()
        threading.Timer(0.5, lambda: setattr(server, "should_exit", True)).start()

    r_profiles.restart_service = request_restart
    try:
        server.run()
    except KeyboardInterrupt:
        bootstrap._log("收到 Ctrl+C，正常退出")
        raise
    except SystemExit as e:
        bootstrap._log(f"sys.exit({e.code})")
        raise
    except BaseException as e:  # noqa: BLE001
        bootstrap._log(f"!! uvicorn 异常退出: {e!r}")
        raise
    else:
        # uvicorn 优雅返回 = 收到了 Ctrl+C / 关闭信号，或者有代码调了 sys.exit。
        # 前面没有异常记录的话，基本就是窗口里按过 Ctrl+C（或 Ctrl+Break）。
        if restart_requested.is_set():
            bootstrap._log("正在重启服务")
            os.environ["PREVIEW_PORT"] = str(settings.PORT)
            args = [arg for arg in sys.argv[1:] if arg != "--open"]
            if not getattr(sys, "frozen", False):
                args.insert(0, str(Path(__file__).resolve()))
            os.execv(sys.executable, [sys.executable, *args])
        bootstrap._log("uvicorn 正常返回（收到中断信号），进程结束")
