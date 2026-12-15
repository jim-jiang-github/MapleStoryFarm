# -*- coding: utf-8 -*-
"""Screen geometry shared by absolute and relative mouse output paths."""
import ctypes
from ctypes import wintypes

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

MONITOR_DEFAULTTONEAREST = 2
MONITOR_DEFAULTPRIMARY = 1

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
_user32.GetSystemMetrics.restype = ctypes.c_int
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL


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


def primary_monitor_rect():
    """Return (left, top, right, bottom) for the monitor CH9329 maps onto."""
    point = wintypes.POINT(0, 0)
    monitor = _user32.MonitorFromPoint(point, MONITOR_DEFAULTPRIMARY)
    if not monitor:
        return None
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if not _user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return None
    rect = info.rcMonitor
    return (int(rect.left), int(rect.top),
            int(rect.right), int(rect.bottom))


def point_in_rect(x, y, rect):
    """Return whether a virtual-desktop point lies inside a monitor rect."""
    if not rect or len(rect) != 4:
        return False
    left, top, right, bottom = (int(part) for part in rect)
    return left <= int(x) < right and top <= int(y) < bottom


def hid_mouse_coords(x, y):
    """Convert a primary-monitor point to CH9329 absolute frame coordinates.

    The CH9329 absolute HID report is mapped by Windows onto the primary
    monitor, not onto the whole virtual desktop. Secondary monitors use
    relative frames through hid_mouse_delta().
    """
    rect = primary_monitor_rect()
    if rect is None:
        origin_x, origin_y, width, height = virtual_screen()
        rect = (origin_x, origin_y, origin_x + width, origin_y + height)
    left, top, right, bottom = rect
    return (int(x) - left, int(y) - top,
            max(1, right - left - 1), max(1, bottom - top - 1))


def cursor_pos():
    """Return the current virtual-desktop cursor position, or None."""
    pt = wintypes.POINT()
    if not _user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


def hid_mouse_delta(x, y):
    """Relative movement needed to reach a point outside the primary monitor."""
    current = cursor_pos()
    if current is None:
        return None
    return int(x) - current[0], int(y) - current[1]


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
