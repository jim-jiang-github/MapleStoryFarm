# -*- coding: utf-8 -*-
"""Virtual desktop geometry shared by absolute mouse output paths."""
import ctypes
from ctypes import wintypes

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
_user32.GetSystemMetrics.restype = ctypes.c_int

MONITOR_DEFAULTTONEAREST = 2


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", RECT),
                ("rcWork", RECT), ("dwFlags", wintypes.DWORD)]

_user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
_user32.MonitorFromPoint.restype = wintypes.HMONITOR
_user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR,
                                    ctypes.POINTER(MONITORINFO)]
_user32.GetMonitorInfoW.restype = wintypes.BOOL


def virtual_screen():
    """Return (origin_x, origin_y, width, height) for all monitors."""
    origin_x = int(_user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    origin_y = int(_user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    width = max(1, int(_user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
    height = max(1, int(_user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
    return origin_x, origin_y, width, height


def hid_mouse_coords(x, y):
    """Convert a virtual-desktop point to CH9329 frame coordinates."""
    origin_x, origin_y, width, height = virtual_screen()
    return (int(x) - origin_x, int(y) - origin_y,
            max(1, width - 1), max(1, height - 1))


def monitor_rect_for_point(x, y):
    """Return (left, top, right, bottom) for the monitor containing a point."""
    monitor = _user32.MonitorFromPoint(
        wintypes.POINT(int(x), int(y)), MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not monitor or not _user32.GetMonitorInfoW(
            monitor, ctypes.byref(info)):
        return None
    rect = info.rcMonitor
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def point_in_virtual_screen(x, y):
    origin_x, origin_y, width, height = virtual_screen()
    return (origin_x <= int(x) < origin_x + width
            and origin_y <= int(y) < origin_y + height)