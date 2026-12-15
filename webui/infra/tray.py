# -*- coding: utf-8 -*-
"""Windows 系统托盘控制。

打包后的服务运行在后台且没有窗口，用户无法用关闭窗口或 Ctrl+C 结束它。
这里注册一个消息-only 窗口和 Shell 托盘图标，提供：

- 打开 WebUI
- 退出服务

退出只设置 uvicorn 的 should_exit，让应用 lifespan 正常释放抓屏、输入等资源。
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import webbrowser
from ctypes import wintypes
from pathlib import Path


WM_TRAY = 0x8001
WM_STOP = 0x8002
WM_LBUTTONUP = 0x0202
WM_RBUTTONUP = 0x0205
WM_NULL = 0x0000

NIM_ADD = 0x00000000
NIM_DELETE = 0x00000002
NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004

MF_STRING = 0x00000000
TPM_RETURNCMD = 0x0100
TPM_RIGHTBUTTON = 0x0002

ID_OPEN = 1
ID_QUIT = 2

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
)
HWND_MESSAGE = ctypes.c_void_p(-3)
IDI_APPLICATION = ctypes.c_void_p(32512)
ERROR_CLASS_ALREADY_EXISTS = 1410


class GUID(ctypes.Structure):
    _fields_ = (
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    )


class POINT(ctypes.Structure):
    _fields_ = (("x", wintypes.LONG), ("y", wintypes.LONG))


class WNDCLASSW(ctypes.Structure):
    _fields_ = (
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    )


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = (
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeout", wintypes.UINT),
        ("szTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", GUID),
        ("hBalloonIcon", wintypes.HICON),
    )


class ServiceTray:
    """管理单个后台服务的托盘图标；所有 Win32 调用局限于本线程。"""

    def __init__(self, url, on_quit, *, log=None, open_browser=None):
        self._url = str(url)
        self._on_quit = on_quit
        self._log = log or (lambda msg: None)
        self._open_browser = open_browser or webbrowser.open
        self._class_name = f"MapleStoryFarmTray{os.getpid()}"
        self._ready = threading.Event()
        self._thread = None
        self._error = None
        self._hwnd = None
        self._atom = None
        self._icon_added = False
        self._nid = None
        self._wnd_proc = None
        self._user32 = None
        self._shell32 = None

    def start(self):
        if not sys.platform.startswith("win"):
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run, name="service-tray", daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(2):
            self._log("托盘控制启动超时，服务继续运行")
            return False
        if self._error:
            self._log(f"托盘控制不可用：{self._error}")
            return False
        self._log("托盘控制已启动：点击图标可打开 WebUI 或退出服务")
        return True

    def stop(self):
        thread = self._thread
        if thread is None or not thread.is_alive():
            return
        user32 = self._user32
        if user32 is not None and thread.ident:
            user32.PostThreadMessageW(thread.ident, WM_STOP, 0, 0)
        thread.join(timeout=3)

    def _run(self):
        try:
            self._setup()
        except BaseException as exc:  # noqa: BLE001  托盘失败不能拖垮服务
            self._error = exc
        finally:
            self._ready.set()

        if self._error is None:
            self._message_loop()
        self._cleanup()

    def _setup(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        self._user32 = user32
        self._shell32 = shell32

        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
        user32.LoadIconW.restype = wintypes.HICON
        user32.DefWindowProcW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        user32.DefWindowProcW.restype = LRESULT
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
        ]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.PostThreadMessageW.argtypes = [
            wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        user32.PostMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.PostThreadMessageW.restype = wintypes.BOOL
        user32.CreatePopupMenu.restype = wintypes.HMENU
        user32.AppendMenuW.argtypes = [
            wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR,
        ]
        user32.DestroyMenu.argtypes = [wintypes.HMENU]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
        user32.TrackPopupMenuEx.argtypes = [
            wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, ctypes.c_void_p,
        ]
        user32.TrackPopupMenuEx.restype = wintypes.UINT
        shell32.Shell_NotifyIconW.argtypes = [
            wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW),
        ]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL

        self._wnd_proc = WNDPROC(self._on_message)
        window_class = WNDCLASSW()
        window_class.lpfnWndProc = self._wnd_proc
        window_class.lpszClassName = self._class_name
        self._atom = user32.RegisterClassW(ctypes.byref(window_class))
        if not self._atom and ctypes.get_last_error() != ERROR_CLASS_ALREADY_EXISTS:
            raise ctypes.WinError(ctypes.get_last_error())

        self._hwnd = user32.CreateWindowExW(
            0, self._class_name, "MapleStoryFarm 服务托盘", 0,
            0, 0, 0, 0, HWND_MESSAGE, None, None, None,
        )
        if not self._hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

        self._nid = NOTIFYICONDATAW()
        self._nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        self._nid.hWnd = self._hwnd
        self._nid.uID = 1
        self._nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        self._nid.uCallbackMessage = WM_TRAY
        self._nid.hIcon = user32.LoadIconW(None, IDI_APPLICATION)
        self._nid.szTip = "MapleStoryFarm 服务 - 点击退出"
        if not shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(self._nid)):
            raise ctypes.WinError(ctypes.get_last_error())
        self._icon_added = True

    def _message_loop(self):
        message = wintypes.MSG()
        while True:
            result = self._user32.GetMessageW(ctypes.byref(message), None, 0, 0)
            if result == 0:
                break
            if result == -1:
                self._error = ctypes.WinError(ctypes.get_last_error())
                break
            if message.message == WM_STOP:
                break
            self._user32.TranslateMessage(ctypes.byref(message))
            self._user32.DispatchMessageW(ctypes.byref(message))

    def _cleanup(self):
        if self._icon_added and self._nid is not None and self._shell32 is not None:
            self._shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
        if self._hwnd and self._user32 is not None:
            self._user32.DestroyWindow(self._hwnd)
        if self._atom and self._user32 is not None:
            self._user32.UnregisterClassW(self._class_name, None)
        self._icon_added = False
        self._hwnd = None

    def _on_message(self, hwnd, message, wparam, lparam):
        if message == WM_TRAY:
            mouse_message = wparam & 0xFFFF
            if mouse_message in (WM_LBUTTONUP, WM_RBUTTONUP):
                self._show_menu()
            return 0
        return self._user32.DefWindowProcW(hwnd, message, wparam, lparam)

    def _show_menu(self):
        user32 = self._user32
        point = POINT()
        if not user32.GetCursorPos(ctypes.byref(point)):
            return
        menu = user32.CreatePopupMenu()
        if not menu:
            return
        try:
            user32.AppendMenuW(menu, MF_STRING, ID_OPEN, "打开 WebUI")
            user32.AppendMenuW(menu, MF_STRING, ID_QUIT, "退出服务")
            user32.SetForegroundWindow(self._hwnd)
            command = user32.TrackPopupMenuEx(
                menu, TPM_RETURNCMD | TPM_RIGHTBUTTON,
                point.x, point.y, self._hwnd, None,
            )
            user32.PostMessageW(self._hwnd, WM_NULL, 0, 0)
        finally:
            user32.DestroyMenu(menu)
        self._dispatch_command(command)

    def _dispatch_command(self, command):
        if command == ID_OPEN:
            self._open_browser(self._url)
        elif command == ID_QUIT:
            self._on_quit()


def _icon_path():
    if getattr(sys, "frozen", False):
        root = Path(getattr(sys, "_MEIPASS"))
    else:
        root = Path(__file__).resolve().parents[2]
    return root / "assets" / "maplestoryfarm.png"


def start(url, request_exit):
    """Start the packaged tray UI with the project icon.

    ServiceTray is used by the server because it owns its Win32 message loop and
    shutdown ordering. This entry point keeps the packaged tray API and is also
    what the tray unit test exercises.
    """
    import pystray
    from PIL import Image

    def open_webui(_icon, _item):
        webbrowser.open(url, new=0)

    def exit_application(icon, _item):
        request_exit()
        icon.stop()

    with Image.open(_icon_path()) as source:
        image = source.convert("RGBA")

    icon = pystray.Icon(
        "MapleStoryFarm",
        image,
        "MapleStoryFarm",
        pystray.Menu(
            pystray.MenuItem("打开 WebUI", open_webui),
            pystray.MenuItem("退出", exit_application),
        ),
    )
    icon.run_detached()
    return icon
