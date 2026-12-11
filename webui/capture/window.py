# -*- coding: utf-8 -*-
"""游戏窗口：查找、客户区位置、抬到前台。"""
import ctypes
from ctypes import wintypes
import tempfile
import time
from pathlib import Path

import win32con
import win32gui


# 抓屏目标改为 Hyper-V 虚拟机窗口。窗口没激活时也能抓：
# Hyper-V 的窗口 DC/PrintWindow 实测会返回全黑，所以必须走屏幕区域抓取。
DEFAULT_WINDOW_TITLE = "Clone_1 on JIMJIANGWIN11 - Virtual Machine Connection"
WINDOW_TITLE = DEFAULT_WINDOW_TITLE
VM_WINDOW_SUFFIX = "Virtual Machine Connection"

VM_REGION_WIDTH = 1366
VM_REGION_HEIGHT = 768
# 以虚拟机窗口客户区左上角为原点，先裁掉窗口边框/工具栏，再取虚拟机画面。
# 实测 Hyper-V 默认布局是 (1, 52)；换 DPI/工具栏状态后可在 captureconf.json 调。
DEFAULT_VM_REGION_OFFSET_X = 1
DEFAULT_VM_REGION_OFFSET_Y = 52
VM_REGION_OFFSET_X = DEFAULT_VM_REGION_OFFSET_X
VM_REGION_OFFSET_Y = DEFAULT_VM_REGION_OFFSET_Y

# 游戏本体窗口：画面来源选「游戏窗口」时直接 BitBlt 它的绘制表面。
GAME_WINDOW_TITLE = "冒险岛怀旧服"
GAME_TITLE_HINTS = ("冒险岛", "MapleStory", "Maple", "mxdc")
DEBUG_WINDOW_TITLE = "mdxs"
SIM_PID_FILE = Path(tempfile.gettempdir()) / "maplestoryfarm-simulator.pid"

# 屏幕区域：画面来源选「屏幕区域」时抓的固定 1366×768 区域，
# X/Y 是屏幕左上角的绝对坐标，可在面板手动微调（自动保存）。
SCREEN_REGION_WIDTH = 1366
SCREEN_REGION_HEIGHT = 768
DEFAULT_SCREEN_REGION_X = 0
DEFAULT_SCREEN_REGION_Y = 0
SCREEN_REGION_X = DEFAULT_SCREEN_REGION_X
SCREEN_REGION_Y = DEFAULT_SCREEN_REGION_Y


def _find_local_game_window():
    """默认提供者：找真实游戏本体窗口。"""
    sim_pid = _simulator_pid()
    hwnd = win32gui.FindWindow(None, GAME_WINDOW_TITLE)
    if hwnd and win32gui.IsWindowVisible(hwnd) and not _is_simulator(hwnd, sim_pid):
        return hwnd
    hits = []

    def cb(h, _):
        if not win32gui.IsWindowVisible(h):
            return
        if _is_simulator(h, sim_pid):
            return
        title = win32gui.GetWindowText(h)
        if not any(k.casefold() in title.casefold() for k in GAME_TITLE_HINTS):
            return
        l, t, r, b = win32gui.GetClientRect(h)
        area = max(0, (r - l) * (b - t))
        exact = 1 if title == GAME_WINDOW_TITLE else 0
        hits.append((exact, area, h))

    win32gui.EnumWindows(cb, None)
    return max(hits)[2] if hits else None


_game_window_provider = _find_local_game_window


def set_game_window_provider(provider):
    """由启动装配层注入窗口提供者。

    真实模式保留默认提供者；调试模式注入模拟器窗口提供者。业务模块只调用
    find_game_window()，不需要知道当前跑的是哪种模式。
    """
    global _game_window_provider
    _game_window_provider = provider or _find_local_game_window


def find_game_window():
    """当前模式下的游戏窗口，具体来源由注入的提供者决定。"""
    return _game_window_provider()


def _simulator_pid():
    try:
        return int(SIM_PID_FILE.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return 0


def _window_pid(hwnd):
    pid = ctypes.wintypes.DWORD()
    try:
        ctypes.windll.user32.GetWindowThreadProcessId(
            wintypes.HWND(hwnd), ctypes.byref(pid))
    except Exception:  # noqa: BLE001
        return 0
    return int(pid.value)


def _is_simulator(hwnd, sim_pid=None):
    sim_pid = sim_pid if sim_pid is not None else _simulator_pid()
    if not sim_pid or _window_pid(hwnd) != sim_pid:
        return False
    try:
        return win32gui.GetClassName(hwnd) == "TkTopLevel"
    except Exception:  # noqa: BLE001
        return False


def find_debug_window():
    """Find the fake game client used by debug mode."""
    sim_pid = _simulator_pid()
    if not sim_pid:
        return None
    found = []

    def cb(h, _):
        if (win32gui.IsWindowVisible(h)
                and win32gui.GetWindowText(h) == DEBUG_WINDOW_TITLE
                and _is_simulator(h, sim_pid)):
            found.append(h)

    win32gui.EnumWindows(cb, None)
    if found:
        return found[0]
    return None


def game_client_region(hwnd=None):
    """游戏窗口客户区的屏幕绝对位置（窗口模式下点击映射用）。"""
    if hwnd is None:
        hwnd = find_game_window()
    if not hwnd or win32gui.IsIconic(hwnd):
        return None
    l, t, r, b = win32gui.GetClientRect(hwnd)
    if r - l < 64 or b - t < 64:
        return None
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return {"left": x, "top": y, "width": r - l, "height": b - t}


def screen_region():
    """屏幕区域模式的绝对抓取区域。"""
    return {"left": SCREEN_REGION_X, "top": SCREEN_REGION_Y,
            "width": SCREEN_REGION_WIDTH, "height": SCREEN_REGION_HEIGHT}


def screen_capture_info():
    """屏幕区域模式的实时参数（给 /api/stats 和设置面板用）。"""
    return {
        "left": SCREEN_REGION_X,
        "top": SCREEN_REGION_Y,
        "offset_x": SCREEN_REGION_X,
        "offset_y": SCREEN_REGION_Y,
        "region_width": SCREEN_REGION_WIDTH,
        "region_height": SCREEN_REGION_HEIGHT,
    }


def find_window():
    hwnd = win32gui.FindWindow(None, WINDOW_TITLE)
    if hwnd and win32gui.IsWindowVisible(hwnd):
        return hwnd
    for item in list_vm_windows():
        if item["title"] == WINDOW_TITLE:
            return item["hwnd"]
    return None


def list_vm_windows():
    """列出当前可见的 Hyper-V 虚拟机连接窗口，供面板选择。"""
    hits = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if VM_WINDOW_SUFFIX not in title:
            return
        name = title.split(" on ", 1)[0] or title
        hits.append({"hwnd": hwnd, "title": title, "name": name})

    win32gui.EnumWindows(cb, None)
    return hits


def set_vm_window(title):
    """切换抓屏目标 VM；标题存盘后由 screen.py 写回配置。"""
    global WINDOW_TITLE
    if not isinstance(title, str) or VM_WINDOW_SUFFIX not in title:
        return False
    WINDOW_TITLE = title
    return True


def client_region(hwnd):
    if win32gui.IsIconic(hwnd):
        return None
    l, t, r, b = win32gui.GetClientRect(hwnd)
    if r - l < 64 or b - t < 64:
        return None
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return {
        "left": x + VM_REGION_OFFSET_X,
        "top": y + VM_REGION_OFFSET_Y,
        "width": VM_REGION_WIDTH,
        "height": VM_REGION_HEIGHT,
    }


def capture_info():
    """虚拟机窗口与当前抓屏区域的实时参数（给 /api/stats 和设置面板用）。"""
    hwnd = find_window()
    region = client_region(hwnd) if hwnd else None
    if hwnd:
        l, t, r, b = win32gui.GetClientRect(hwnd)
        client_w, client_h = r - l, b - t
    else:
        client_w = client_h = 0
    return {
        "window_title": WINDOW_TITLE,
        "window_found": bool(hwnd),
        "client_width": client_w,
        "client_height": client_h,
        "region_width": VM_REGION_WIDTH,
        "region_height": VM_REGION_HEIGHT,
        "offset_x": VM_REGION_OFFSET_X,
        "offset_y": VM_REGION_OFFSET_Y,
        "left": region["left"] if region else None,
        "top": region["top"] if region else None,
        "window_too_small": (client_w < VM_REGION_WIDTH + VM_REGION_OFFSET_X
                             or client_h < VM_REGION_HEIGHT + VM_REGION_OFFSET_Y),
    }


def _wait_foreground(hwnd, timeout=0.6):
    """等到游戏真的成了前台窗口。

    最小化也占着「前台」这个名分，但那种前台一帧都抓不到——所以必须连
    IsIconic 一起判断，否则会把「还原失败」当成成功报给用户。
    """
    u32 = ctypes.windll.user32
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if u32.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd):
            return True
        time.sleep(0.03)
    return False


def bring_to_front():
    """把游戏窗口抬到最前并获得焦点。

    游戏用 DX 渲染，PrintWindow 抓不到内容（实测返回全黑），被别的窗口挡住时
    mss 抓到的就是挡在前面的窗口。所以凡是要截图的地方都得先前置。

    Windows 的"前台锁"会静默忽略 SetForegroundWindow（返回值 0，前台不变）。
    实测这台机器上 AttachThreadInput 跨进程会 Access denied（错误 5），真正管用
    的是：先模拟按一下 ALT —— 系统认为"用户刚有输入"，随后那次 SetForegroundWindow
    就放行。所以按"直接切 → ALT 唤醒 → 置顶兜底"三级依次尝试。

    返回 (ok, 说明文字)。
    """
    # 本地游戏优先；游戏在 VM 里时宿主看不到游戏窗口，退回前置 VM 连接窗口。
    hwnd = find_game_window() or find_window()
    if not hwnd:
        return False, "未找到游戏窗口或虚拟机窗口"
    u32 = ctypes.windll.user32
    SWP = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
    was_min = bool(win32gui.IsIconic(hwnd))
    ok_msg = "已还原并前置" if was_min else "已前置"
    try:
        if was_min:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            time.sleep(0.2)
        if u32.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd):
            return True, ok_msg

        # 1) 直接切（游戏刚被用过时这一步就够）
        u32.SetForegroundWindow(hwnd)
        if _wait_foreground(hwnd, 0.35):
            return True, ok_msg

        # 2) 模拟一次 ALT：解除前台锁，系统放行紧接着的切换
        u32.keybd_event(win32con.VK_MENU, 0, 0, 0)
        u32.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        time.sleep(0.03)
        u32.SetForegroundWindow(hwnd)
        if _wait_foreground(hwnd, 0.45):
            return True, ok_msg

        # 3) 置顶再取消置顶，最后再切一次
        u32.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, SWP)
        u32.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, SWP)
        u32.SetForegroundWindow(hwnd)
        if _wait_foreground(hwnd, 0.45):
            return True, ok_msg
        # 这里要分开报：最小化还还原不了，基本就是游戏跑在管理员权限下、当前
        # 进程够不着它的窗口（UIPI 拦 ShowWindow），手动点任务栏一下就成。
        if win32gui.IsIconic(hwnd):
            return False, "窗口仍是最小化：游戏以管理员身份运行，脚本无权还原，请手动点任务栏"
        return False, "前置被系统拒绝（游戏是否以管理员身份运行？手动点一下游戏窗口即可）"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
