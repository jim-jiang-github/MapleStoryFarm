# -*- coding: utf-8 -*-
"""自动寻路真机入口需要的 Windows 抓屏/前台/管理员助手。

为什么不直接 import webui/server.py：那个模块一 import 就会开 90fps 抓屏线程、
motion/mm 循环、Bot 线程、FastAPI app，还会把 bars.json 等写进真实数据目录。
自动寻路是独立进程，只需要「找到窗口 / 前置 / 抓一帧 / 判断是否前台 / 是否管理员」
这五件事，所以这里自带一份精简实现，BitBlt 逻辑与 server.grab_window 完全一致
（读游戏窗口自己的 DC，拿原生 1366x768 像素，不受 DPI 拉伸和完整性级别影响）。

全部 import 都包在 try 里：非 Windows / 少装 pywin32 时 import nav 也不会炸，
离线自测（Linux/CI/无游戏窗口）照样能跑。
"""
from __future__ import annotations

import ctypes
import sys
import time

WIN32_OK = False
try:
    if sys.platform == "win32":
        import win32con
        import win32gui
        from ctypes import wintypes
        WIN32_OK = True
except Exception:                                    # noqa: BLE001
    WIN32_OK = False

WINDOW_TITLE = "\u5192\u9669\u5c9b\u6000\u65e7\u670d"


def is_admin():
    """本进程是否以管理员身份运行（SendInput 注入到管理员游戏窗口的前提）。"""
    if not WIN32_OK:
        return None
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                                # noqa: BLE001
        return None


def find_window():
    if not WIN32_OK:
        return None
    hwnd = win32gui.FindWindow(None, WINDOW_TITLE)
    if hwnd and win32gui.IsWindowVisible(hwnd):
        return hwnd
    hits = []

    def cb(h, _):
        if win32gui.IsWindowVisible(h):
            t = win32gui.GetWindowText(h)
            if t and (WINDOW_TITLE in t or "\u5192\u9669\u5c9b" in t):
                hits.append(h)

    win32gui.EnumWindows(cb, None)
    return hits[0] if hits else None


def is_foreground(hwnd):
    """游戏窗口是否真的在前台且没最小化（没帧就不算）。"""
    if not WIN32_OK or not hwnd:
        return False
    u32 = ctypes.windll.user32
    try:
        return (u32.GetForegroundWindow() == hwnd
                and not win32gui.IsIconic(hwnd)
                and win32gui.IsWindowVisible(hwnd))
    except Exception:                                # noqa: BLE001
        return False


def bring_to_front(hwnd):
    """前置游戏窗口（三级：直接切 → 模拟 ALT 解前台锁 → 置顶兜底）。

    返回 (ok, 说明)。游戏以管理员身份运行时，普通权限进程还原不了最小化窗口，
    这正是自动寻路必须用管理员启动的原因之一。
    """
    if not WIN32_OK or not hwnd:
        return False, "没有窗口/非 Windows"
    u32 = ctypes.windll.user32
    SWP = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
    try:
        was_min = bool(win32gui.IsIconic(hwnd))
        if was_min:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            time.sleep(0.15)
        if is_foreground(hwnd):
            return True, "已在前台"
        u32.SetForegroundWindow(hwnd)
        if _wait_fg(hwnd, 0.35):
            return True, "已前置"
        # 模拟一次 ALT：系统认为"用户刚有输入"，随后的切换才放行
        u32.keybd_event(win32con.VK_MENU, 0, 0, 0)
        u32.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        time.sleep(0.03)
        u32.SetForegroundWindow(hwnd)
        if _wait_fg(hwnd, 0.45):
            return True, "ALT 唤醒后前置"
        u32.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, SWP)
        u32.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, SWP)
        u32.SetForegroundWindow(hwnd)
        if _wait_fg(hwnd, 0.45):
            return True, "置顶兜底前置"
        if win32gui.IsIconic(hwnd):
            return False, "窗口仍最小化：游戏以管理员运行，脚本无权还原"
        return False, "前置被拒绝（游戏是否管理员运行？点一下游戏窗口）"
    except Exception as e:                           # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def _wait_fg(hwnd, timeout):
    u32 = ctypes.windll.user32
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if is_foreground(hwnd):
            return True
        time.sleep(0.02)
    return False


class _BmpHeader(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32)]


def _call_unaware(fn):
    """在 DPI-unaware 线程上下文里问客户区尺寸，拿到游戏原生渲染像素。"""
    u32 = ctypes.windll.user32
    old = None
    try:
        u32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        old = u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-1))
    except Exception:                                # noqa: BLE001
        old = None
    try:
        return fn()
    finally:
        if old:
            try:
                u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
            except Exception:                        # noqa: BLE001
                pass


def grab_frame(hwnd):
    """BitBlt 游戏窗口绘制表面 → 原生分辨率 BGR 帧。失败抛异常。"""
    if not WIN32_OK or not hwnd:
        raise RuntimeError("没有窗口/非 Windows")
    import numpy as np
    w, h = _call_unaware(lambda: win32gui.GetClientRect(hwnd))[2:]
    if w < 64 or h < 64:
        raise RuntimeError(f"客户区尺寸异常 {w}x{h}（窗口最小化？）")
    u32, gdi = ctypes.windll.user32, ctypes.windll.gdi32
    hdc = u32.GetDC(hwnd)
    if not hdc:
        raise RuntimeError("GetDC 失败")
    mdc = bmp = None
    try:
        mdc = gdi.CreateCompatibleDC(hdc)
        bmp = gdi.CreateCompatibleBitmap(hdc, w, h)
        gdi.SelectObject(mdc, bmp)
        if not gdi.BitBlt(mdc, 0, 0, w, h, hdc, 0, 0, 0x00CC0020):
            raise RuntimeError("BitBlt 失败")
        bi = _BmpHeader(biSize=ctypes.sizeof(_BmpHeader), biWidth=w,
                        biHeight=-h, biPlanes=1, biBitCount=32, biCompression=0)
        buf = (ctypes.c_char * (w * h * 4))()
        if not gdi.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0):
            raise RuntimeError("GetDIBits 失败")
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
    finally:
        if bmp:
            gdi.DeleteObject(bmp)
        if mdc:
            gdi.DeleteDC(mdc)
        u32.ReleaseDC(hwnd, hdc)
