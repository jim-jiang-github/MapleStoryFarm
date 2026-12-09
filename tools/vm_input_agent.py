# -*- coding: utf-8 -*-
"""虚拟机内的键鼠输入代理：宿主机把按键事件用 UDP 发过来，这里注入到本机。

跑在虚拟机里（和 tools/udp_game_stream.py 的 sender 同一台机器）：

    python tools/vm_input_agent.py            # 监听 UDP 9998

协议（JSON 数据报）：
    {"t": "ping"}                     -> 回 {"t": "pong", "admin": bool, "err": str}
    {"t": "k", "n": 键名, "d": 0/1}   -> 注入一次按下/抬起（不回包）
    {"t": "r"}                        -> 松开所有按住的键，回 {"t": "rok"}
    {"t": "m", "x": .., "y": .., "w": .., "h": ..,
     "btn": "left"/"right"/"", "d": 0/1}
                                      -> 鼠标。x/y 是「游戏画面内」的像素坐标
                                         （w/h = 画面尺寸），代理先定位游戏窗口、
                                         换算成 VM 屏幕坐标再注入

注入后端二选一：
1. Interception（推荐，反外挂友好）：内核级过滤驱动注入，系统视角和真实键盘
   完全一样，没有任何注入标记。装法：
       pip install interception-python
       从 https://github.com/oblitum/Interception/releases 下载 zip，
       管理员运行 install-interception.exe /install（注意是斜杠），然后重启虚拟机。
2. SendInput（兜底，没装驱动时自动用）：复用 webui/inputs/sendinput.py 的扫描码
   实现——按键带 LLKHF_INJECTED 标记，可能被反外挂识别；游戏跑在管理员权限下时
   本代理也要用管理员启动，否则会被 UIPI 拦掉。
"""
from __future__ import annotations

import ctypes
import json
import socket
import sys
from pathlib import Path

AGENT_PORT = 9998

# sendinput / keymap 在仓库的 webui/inputs 里，按仓库布局自动找到它
_WEBUI = Path(__file__).resolve().parent.parent / "webui"
if str(_WEBUI) not in sys.path:
    sys.path.insert(0, str(_WEBUI))

from inputs import sendinput  # noqa: E402
from inputs import keymap  # noqa: E402  EXTENDED / CODE_EXTENDED 键位表


def _load_interception():
    """驱动可用时返回 Interception 上下文，否则 None（退回 SendInput）。"""
    try:
        from interception import (Interception, KeyFlag, KeyStroke,  # noqa: F401
                                  MouseButtonFlag, MouseFlag, MouseStroke)
    except ImportError:
        return None
    try:
        ctx = Interception()
    except Exception:  # noqa: BLE001
        return None
    if not ctx.valid:
        return None
    return ctx


_ic_ctx = _load_interception()
_BACKEND = "interception" if _ic_ctx is not None else "sendinput"


def ic_send_key(name, down):
    """Interception 后端：直接发硬件扫描码，和物理键盘报文同构。"""
    from interception import KeyFlag, KeyStroke
    _, sc = sendinput._scan_for(name)
    if sc <= 0:
        return sendinput.send_key(name, down)   # 极少数键没有扫描码，退回 SendInput
    flag = KeyFlag.KEY_DOWN if down else KeyFlag.KEY_UP
    if name in keymap.EXTENDED or name in keymap.CODE_EXTENDED:
        flag |= KeyFlag.KEY_E0
    stroke = KeyStroke(sc, flag)
    return 1 if _ic_ctx.send(_ic_ctx.keyboard, stroke) else 0


def ic_send_mouse(x, y, w, h, btn, down):
    """Interception 后端：屏幕归一化坐标移动 + 可选按键。x/y 已是 0..65535。"""
    from interception import MouseButtonFlag, MouseFlag, MouseStroke

    button = {"left": (MouseButtonFlag.MOUSE_LEFT_BUTTON_DOWN,
                       MouseButtonFlag.MOUSE_LEFT_BUTTON_UP),
              "right": (MouseButtonFlag.MOUSE_RIGHT_BUTTON_DOWN,
                        MouseButtonFlag.MOUSE_RIGHT_BUTTON_UP)}.get(btn)
    flag = (button[0] if down else button[1]) if button else 0
    stroke = MouseStroke(flags=MouseFlag.MOUSE_MOVE_ABSOLUTE,
                         button_flags=flag, button_data=0,
                         x=x, y=y)
    return 1 if _ic_ctx.send(_ic_ctx.mouse, stroke) else 0


def inject_key(name, down):
    if _ic_ctx is not None:
        return ic_send_key(name, down)
    return sendinput.send_key(name, down)


def inject_mouse(x, y, btn="", down=True):
    if _ic_ctx is not None:
        return ic_send_mouse(x, y, 0, 0, btn, down)
    return send_mouse(x, y, btn, down)


def _is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return False


def send_mouse(x, y, btn="", down=True):
    """绝对坐标移动 + 可选按键。x/y 已是 0..65535 归一化屏幕坐标。"""
    MOUSEEVENTF_ABSOLUTE = 0x8000
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010

    def _send_mouse_input(flags):
        inp = sendinput._INPUT(
            type=0, u=sendinput._INPUTUNION(mi=sendinput._MOUSEINPUT(
                dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)))
        return sendinput._u32.SendInput(
            1, ctypes.byref(inp), ctypes.sizeof(sendinput._INPUT))

    inp = sendinput._INPUT(
        type=0, u=sendinput._INPUTUNION(mi=sendinput._MOUSEINPUT(
            dx=x, dy=y, mouseData=0,
            dwFlags=MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_MOVE,
            time=0, dwExtraInfo=0)))
    n = sendinput._u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(sendinput._INPUT))
    if n < 1 or not btn:
        return n
    flags = {"left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
             "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)}[btn]
    return _send_mouse_input(flags[0] if down else flags[1])


# ---------------- 游戏窗口定位（鼠标坐标换算用） ----------------
_GAME_TITLE_HINTS = ("冒险岛怀旧服", "冒险岛", "MapleStory", "mxdc")
_win_cache = {"t": 0.0, "rect": None}


def _game_client_rect():
    """游戏窗口客户区的 (left, top, w, h)；找不到返回 None。缓存 2 秒。"""
    import time as _time
    import ctypes.wintypes as wt
    now = _time.time()
    if now - _win_cache["t"] < 2.0:
        return _win_cache["rect"]
    rect = None

    @ctypes.WINFUNCTYPE(ctypes.c_int, wt.HWND, wt.LPARAM)
    def _enum(hwnd, _lp):
        nonlocal rect
        if rect is not None:
            return 1
        n = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        u32 = ctypes.windll.user32
        if title and any(h in title for h in _GAME_TITLE_HINTS) \
                and u32.IsWindowVisible(hwnd):
            rc = wt.RECT()
            pt = wt.POINT(0, 0)
            if u32.GetClientRect(hwnd, ctypes.byref(rc)) \
                    and u32.ClientToScreen(hwnd, ctypes.byref(pt)):
                w, h = rc.right - rc.left, rc.bottom - rc.top
                if w >= 200 and h >= 150:
                    rect = (pt.x, pt.y, w, h)
        return 1

    ctypes.windll.user32.EnumWindows(_enum, 0)
    _win_cache["t"] = now
    _win_cache["rect"] = rect
    return rect


def _game_hwnd():
    import ctypes.wintypes as wt
    u32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_int, wt.HWND, wt.LPARAM)
    def _enum(hwnd, _lp):
        n = u32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        u32.GetWindowTextW(hwnd, buf, n + 1)
        if buf.value and any(h in buf.value for h in _GAME_TITLE_HINTS) \
                and u32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return 1

    u32.EnumWindows(_enum, 0)
    return found[0] if found else None


def handle_mouse(x, y, w, h, btn, down):
    """画面内坐标 -> 游戏窗口客户区 -> VM 屏幕归一化坐标 -> 注入。

    点击前把游戏窗口拉到前台：UDP 推流场景下游戏窗口很可能不在前台，
    点下去会点到挡在前面的别的窗口。
    """
    rect = _game_client_rect()
    if rect is None:
        raise RuntimeError("找不到游戏窗口（标题需含 冒险岛/MapleStory/mxdc）")
    gx, gy, gw, gh = rect
    u32 = ctypes.windll.user32
    sx = gx + int(x) * gw / max(1, int(w))
    sy = gy + int(y) * gh / max(1, int(h))
    sx = int(sx * 65535 / max(1, u32.GetSystemMetrics(0) - 1))
    sy = int(sy * 65535 / max(1, u32.GetSystemMetrics(1) - 1))
    sx = max(0, min(65535, sx))
    sy = max(0, min(65535, sy))
    if btn and down:
        hwnd = _game_hwnd()
        if hwnd:
            u32.SetForegroundWindow(hwnd)
    return inject_mouse(sx, sy, btn, down)


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", AGENT_PORT))
    admin = _is_admin()
    print(f"vm input agent -> listening on :{AGENT_PORT}  backend={_BACKEND}  "
          f"admin={'YES' if admin else 'NO（游戏以管理员运行时按键会被 UIPI 拦掉）'}",
          flush=True)
    if _BACKEND == "sendinput":
        print("  未检测到 Interception 驱动：按键带注入标记，可能被反外挂识别。"
              "装法见本文件头部注释。", flush=True)
    last_err = ""
    while True:
        try:
            data, addr = sock.recvfrom(4096)
            msg = json.loads(data.decode("utf-8"))
        except (socket.error, UnicodeDecodeError, ValueError):
            continue
        try:
            kind = msg.get("t")
            if kind == "ping":
                reply = json.dumps({"t": "pong", "admin": admin,
                                    "backend": _BACKEND,
                                    "game_window": _game_client_rect() is not None,
                                    "err": last_err})
                sock.sendto(reply.encode("utf-8"), addr)
            elif kind == "k":
                n = inject_key(msg["n"], bool(msg.get("d")))
                if n < 1:
                    last_err = ("注入被系统拦下（游戏是管理员？代理也要管理员启动）"
                                if _BACKEND == "sendinput"
                                else "Interception 注入失败（驱动/设备状态异常）")
            elif kind == "r":
                sock.sendto(json.dumps({"t": "rok"}).encode("utf-8"), addr)
            elif kind == "m":
                handle_mouse(msg.get("x", 0), msg.get("y", 0),
                             msg.get("w", 1), msg.get("h", 1),
                             msg.get("btn", ""), bool(msg.get("d", True)))
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    main()
