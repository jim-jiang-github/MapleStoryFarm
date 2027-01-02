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
    web/       FastAPI 应用、各功能的 HTTP 接口
    navui/     寻路调试器与小地图标注工具（可选，缺地图数据时停用）
    infra/     路径、JSON 配置读写、局域网地址、启动与日志
"""
import ctypes
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

# 抓屏坐标必须是物理像素，这一步要在抓屏/窗口调用之前做。
# 不做的话，150% 缩放下 GetClientRect 给的是缩放前的逻辑值（实测物理 2049x1152 的
# 客户区被报成 1366x768），而 mss 按物理像素抓图，抓到的区域比窗口大一圈 → 画面混进
# 别的窗口、人物框和屏蔽区全错位（表现就是「重启一下就好了」）。
# 注意这两个数字是 1.5 倍关系，不是巧合：游戏 TimeSaver_Classic.exe 自己是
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
from infra import bootstrap, paths  # noqa: E402
from infra import launcher, resources, simulator_launcher, tray as service_tray  # noqa: E402
from infra.lifecycle import ApplicationServices  # noqa: E402
from runtime import (autounlock, botrun, channelswitch, chat as chat_runtime,  # noqa: E402,F401
                     farm_cycle, loginflow,
                     friendrequest, gameshutdown, navbridge, partyinvite, phonecontrol,
                     push_service,
                     reconnect, revive, uistate, upgrade)
from runtime import lie  # noqa: E402,F401
from vision import (charfinder, detector, explog, masks, minimap,  # noqa: E402,F401
                    motion, render, statusbars)
from web import app as webapp  # noqa: E402
from web.routes import bars as r_bars  # noqa: E402
from web.routes import autounlock as r_autounlock  # noqa: E402
from web.routes import bot as r_bot  # noqa: E402
from web.routes import char as r_char  # noqa: E402
from web.routes import channelswitch as r_channelswitch  # noqa: E402
from web.routes import chat as r_chat  # noqa: E402
from web.routes import debug as r_debug  # noqa: E402
from web.routes import detect as r_detect  # noqa: E402
from web.routes import friendrequest as r_friendrequest  # noqa: E402
from web.routes import gameshutdown as r_gameshutdown  # noqa: E402
from web.routes import farm_cycle as r_farm_cycle  # noqa: E402
from web.routes import input_test as r_input_test
from web.routes import launcher as r_launcher  # noqa: E402
from web.routes import lie as r_lie  # noqa: E402
from web.routes import masks as r_masks  # noqa: E402
from web.routes import onboarding as r_onboarding  # noqa: E402
from web.routes import partyinvite as r_partyinvite  # noqa: E402
from web.routes import phonecontrol as r_phonecontrol  # noqa: E402
from web.routes import push as r_push  # noqa: E402
from web.routes import quest as r_quest  # noqa: E402
from web.routes import upgrade as r_upgrade  # noqa: E402
from web.routes import minimap as r_minimap  # noqa: E402
from web.routes import pages as r_pages  # noqa: E402
from web.routes import profiles as r_profiles  # noqa: E402
from web.routes import resources as r_resources  # noqa: E402
from web.routes import revive as r_revive  # noqa: E402
from web.routes import status as r_status  # noqa: E402
from web.routes import stream as r_stream  # noqa: E402

# 寻路依赖 navdata/ 完整地图数据，是可选功能：统一经 navfeature 加载，缺数据时
# 拿到的是空实现（见 navui/feature.py），其余功能照常。
from navui import feature as navfeature  # noqa: E402


def _find_available_port(host, start_port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    if start_port == 0:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return sock.getsockname()[1]
    for port in range(start_port, 65536):
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise OSError(f"从端口 {start_port} 开始没有可用端口")


def build_services(debug_frames=False):
    def start_minimap():
        minimap.set_map_check_callback(r_minimap.dynamic_check)
        minimap.set_black_clear_callback(r_minimap.clear_minimap)
        minimap.start()
        # 第一次打开页面时地图指纹已经就绪，刷新不必再等待全量索引。
        r_minimap.warm_map_identifier()

    def start_capture():
        if debug_frames:
            count = screen.grabber.enable_debug_frames()
            window.set_game_window_provider(window.find_debug_window)
            lie.use_game_window_tracking_source()
            lie.use_shape_start_detector()
            lie.set_seg_mask_publisher(lie.publish_locked_contour_to_input_test)
            print(f"debug frames -> {count} image(s), 1 second each")
        screen.start()

    def stop_capture():
        screen.stop()
        if debug_frames:
            screen.grabber.debug_frames = None
            window.set_game_window_provider(None)
            lie.set_tracking_frame_source(None)
            lie.set_start_detector(None)
            lie.set_seg_mask_publisher(None)

    def start_navigation():
        navfeature.bind(
            screen.grabber,
            render.encode,
            window.bring_to_front,
            navbridge._nav_char_provider,
            navbridge._nav_force_char_reacquire,
        )
        navfeature.preload()

    farm_cycle.bind(
        botrun.game_bot,
        lambda: (navfeature.navdbg.dbg
                 if navfeature.available and navfeature.navdbg is not None else None),
        paths.data_file("farm_cycle.json"),
        window.bring_to_front,
    )

    services = ApplicationServices((
        ("capture", start_capture, stop_capture),
        ("bot", botrun.start, botrun.stop),
        ("navigation", start_navigation, navfeature.shutdown),
        ("farm-cycle", farm_cycle.start, farm_cycle.stop),
        ("bars", statusbars.start, statusbars.stop),
        ("motion", motion.start, motion.stop),
        ("minimap", start_minimap, minimap.stop),
        ("character", charfinder.start, charfinder.stop),
        ("detector", detector.start, detector.stop),
        ("lie", lie.start, lie.stop),
        ("party", partyinvite.start, partyinvite.stop),
        ("friend-request", friendrequest.start, friendrequest.stop),
        ("upgrade", upgrade.start, upgrade.stop),
        ("login", loginflow.start, loginflow.stop),
        ("reconnect", reconnect.start, reconnect.stop),
        ("revive", revive.start, revive.stop),
        ("autounlock", autounlock.start, autounlock.stop),
        ("game-shutdown", gameshutdown.start, gameshutdown.stop),
        ("phone-control", phonecontrol.start, phonecontrol.stop),
        ("push", push_service.start, push_service.stop),
        ("chat-history", chat_runtime.start, chat_runtime.stop),
    ))

    def suspend_for_lie():
        # 测谎运行线程自身不能停；bot 持有共享 CH9329 出口。抓屏线程也必须
        # 保留，测谎和取证都需要持续拿到最新游戏帧，不能把画面冻结。
        return services.suspend(exclude={"lie", "bot", "capture"})

    def resume_after_lie():
        return services.resume()

    lie.set_background_resource_control(suspend_for_lie, resume_after_lie)
    return services


def create_app(services, *, auto_start=True):
    app = webapp.create_app(services, auto_start=auto_start)
    # 用户在启动页选过模式后写回这里，页面刷新仍属于同一个服务进程，
    # 因此直接沿用已选模式；服务重启后会重新从启动参数解析。
    app.state.launch_mode = launcher.launch_mode_from_argv()
    # 启动页选择 CH9329F 硬件输入时据此判断：若资源是本次页面导入的，需要新进程重新装配导航。
    app.state.resources_ready_at_boot = bool(resources.validate()["ready"])
    app.state.set_launch_mode = botrun.set_launch_mode
    app.state.set_launch_mode(app.state.launch_mode)
    if navfeature.available:
        r_minimap.set_hud_box_listener(navfeature.sync_hud_box)
        r_minimap.set_hud_box_clear_listener(navfeature.clear_hud_box)
    for router in navfeature.routers():
        app.include_router(router)
    for module in (
        r_pages, r_status, r_bars, r_detect, r_input_test, r_launcher, r_bot, r_minimap,
        r_chat,
        r_masks, r_char, r_stream, r_debug, r_lie, r_profiles, r_partyinvite,
        r_farm_cycle,
        r_friendrequest, r_upgrade,
        r_channelswitch, r_onboarding,
        r_resources, r_revive, r_autounlock, r_gameshutdown, r_phonecontrol,
        r_quest, r_push,
    ):
        app.include_router(module.router)
    return app


services = build_services(debug_frames="--debug-frames" in sys.argv)
app = create_app(
    services,
    # 双击启动时先只提供启动模式页；选完 CH9329F 硬件输入后再初始化抓屏、识别等后台资源。
    auto_start=not (__name__ == "__main__" and launcher.launch_mode_from_argv() == launcher.CHOOSER),
)

if __name__ == "__main__":
    mode_restart = any(arg.startswith("--launch-mode=") for arg in sys.argv)
    if mode_restart:
        parent_arg = next(
            (arg for arg in sys.argv if arg.startswith("--retire-parent-pid=")),
            "",
        )
        try:
            parent_pid = int(parent_arg.split("=", 1)[1])
        except (IndexError, ValueError):
            parent_pid = os.getppid()
        listeners = bootstrap.listener_pids(settings.PORT)
        if parent_pid in listeners:
            if not bootstrap.stop_port_occupiers(settings.PORT):
                raise SystemExit(f"无法释放启动端口 {settings.PORT}")
        elif bootstrap.port_busy(settings.HOST, settings.PORT):
            raise SystemExit(f"启动端口 {settings.PORT} 被其他进程占用")
    else:
        settings.PORT = _find_available_port(settings.HOST, settings.PORT)
    os.environ["PREVIEW_PORT"] = str(settings.PORT)


if __name__ == "__main__":
    # 默认只启动服务，页面由用户按需打开；`--open` 保留为显式调试入口。
    want_open = "--open" in sys.argv

    # 走到这里才是真正要起服务。CH9329F 硬件输入默认无需管理员权限，避免 UAC。
    # 只有确实需要 SendInput 软件注入时，才在 WebUI 启动页选择软件模拟键鼠。
    try:
        _admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                          # noqa: BLE001
        _admin = False

    local = f"http://127.0.0.1:{settings.PORT}"
    open_url = local

    bootstrap._diag_bootstrap()
    bootstrap._log(f"服务启动 port={settings.PORT} pid={os.getpid()} admin={_admin}")

    print(f"preview -> {open_url}   (Ctrl+C to stop)")
    print(f"admin   -> {'YES  软件注入(SendInput)可用' if _admin else 'NO   软件注入会被 UIPI 拦截，需以管理员启动'}")
    if not navfeature.available:
        print(f"寻路    -> 已停用（{navfeature.reason}）；基础小地图、挂机打怪照常")
    if settings.HOST in ("0.0.0.0", "::"):
        ips = bootstrap.lan_ipv4()          # 虚拟网卡（虚拟交换机/VPN 等）的地址已被滤掉
        if ips:
            for ip in ips:
                print(f"手机(同 WiFi) -> http://{ip}:{settings.PORT}   ← 在家就用这个，最流畅")
        else:
            print("手机(同 WiFi) -> 没找到可用地址（电脑没连 WiFi / 网线？）")
    if want_open:
        threading.Timer(1.2, lambda: webbrowser.open(open_url)).start()
    if "--debug-frames" in sys.argv:
        try:
            simulator_launcher.launch_simulator(local)
        except simulator_launcher.SimulatorLaunchError as e:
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
    tray = None
    tray_exit = threading.Event()

    def quit_from_tray():
        tray_exit.set()
        server.should_exit = True

    # 启动模式选择页仍有控制台；只给接管后台的模式装托盘，避免模式切换时留下旧图标。
    if (
        sys.platform.startswith("win")
        and not os.environ.get("TIMESAVER_HEADLESS")
        and launcher.launch_mode_from_argv() != launcher.CHOOSER
    ):
        tray = service_tray.ServiceTray(local, quit_from_tray, log=bootstrap._log)
        tray.start()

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
        if tray_exit.is_set():
            bootstrap._log("收到托盘退出，服务正常结束")
        else:
            # uvicorn 优雅返回 = 收到了 Ctrl+C / 关闭信号，或者有代码调了 sys.exit。
            # 前面没有异常记录的话，基本就是窗口里按过 Ctrl+C（或 Ctrl+Break）。
            bootstrap._log("uvicorn 正常返回（收到中断信号），进程结束")
    finally:
        if tray is not None:
            tray.stop()
