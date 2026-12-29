# -*- coding: utf-8 -*-
"""把盛趣登录窗口叠加到 WebUI 预览帧。

只有当前游戏帧命中纯登录背景图时，才去扫描 sdologin 进程和抓取登录窗口；
回到游戏画面后停止 WGC 会话。登录框出现时按它在屏幕上的实际位置贴到游戏
画面里，窗口消失后自动恢复原画面。
"""
import ctypes
from ctypes import wintypes
import os
import threading
import time

import cv2
import win32gui
import numpy as np

from capture import window
from infra import paths as apppaths


LOGIN_PROCESS = "sdologin.exe"
SCAN_TTL = 0.25
PROCESS_TTL = 2.0
CAPTURE_WAIT = 1.5
LIVE_PREVIEW_TTL = 0.5
BACKGROUND_FILE = apppaths.RES_DIR.parent / "assets" / "login_background.png"
PANEL_FILE = apppaths.RES_DIR.parent / "assets" / "login_panel.png"
CONNECT_TEMPLATE_FILE = apppaths.RES_DIR.parent / "assets" / "login_connect.png"
BG_SAMPLE_SIZE = (342, 192)
BG_COMPARE_ROWS = 168
# 实际客户端抓到的登录背景因 JPEG/色彩输出可到约 13.2；断线弹窗等其它画面在 18 以上。
# 15.5 留有兼容余量，同时继续拒绝其它页面。
BG_MAX_MEAN_DIFF = 15.5
# “连接”按钮模板：先用透明 PNG 挖掉账号区，再在这张木牌图上定位固定按钮。
CONNECT_MATCH_DIFF_THRESH = 0.08
CONNECT_SCALES = (0.80, 0.90, 0.95, 1.00, 1.05, 1.10,
                  1.25, 1.40, 1.50, 1.60, 1.75)
PANEL_MATCH_DIFF_THRESH = 0.08
PANEL_SCALES = (0.80, 0.90, 1.00, 1.10, 1.25, 1.40, 1.50, 1.60, 1.75)
# 木牌模板比对约 20ms，没必要每帧做；窗口句柄不变时沿用最近一次结果。
PANEL_MATCH_TTL = 2.0

_USER32 = ctypes.windll.user32
_GDI32 = ctypes.windll.gdi32
_DWMAPI = ctypes.windll.dwmapi
_KERNEL32 = ctypes.windll.kernel32


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


_USER32.GetWindowDC.argtypes = [wintypes.HWND]
_USER32.GetWindowDC.restype = wintypes.HDC
_USER32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_USER32.ReleaseDC.restype = wintypes.INT
_USER32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
_USER32.PrintWindow.restype = wintypes.BOOL
_GDI32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, wintypes.HDC,
                           ctypes.c_int, ctypes.c_int, wintypes.DWORD]
_GDI32.BitBlt.restype = wintypes.BOOL
_GDI32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_GDI32.CreateCompatibleDC.restype = wintypes.HDC
_GDI32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
_GDI32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
_GDI32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_GDI32.SelectObject.restype = wintypes.HGDIOBJ
_GDI32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_GDI32.DeleteObject.restype = wintypes.BOOL
_GDI32.DeleteDC.argtypes = [wintypes.HDC]
_GDI32.DeleteDC.restype = wintypes.BOOL
_GDI32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                             wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                             wintypes.UINT]
_GDI32.GetDIBits.restype = ctypes.c_int
_DWMAPI.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD,
                                          ctypes.c_void_p, wintypes.DWORD]
_DWMAPI.DwmGetWindowAttribute.restype = ctypes.c_long
_KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_KERNEL32.OpenProcess.restype = wintypes.HANDLE
_KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
_KERNEL32.CloseHandle.restype = wintypes.BOOL
_KERNEL32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                                 wintypes.LPWSTR,
                                                 ctypes.POINTER(wintypes.DWORD)]
_KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL


_STATE_LOCK = threading.Lock()
_PROCESS_LOCK = threading.Lock()
_SESSION_LOCK = threading.Lock()
_LIVE_PREVIEW_LOCK = threading.Lock()
_STATE = {"checked": 0.0, "hwnd": 0, "background": False, "background_diff": None}
_PROCESS_CACHE = {}
_WINDOW_CAPTURE = None
_BG_TEMPLATE = None
_CONNECT_TEMPLATE = None
_CONNECT_MASK = None
_PANEL_TEMPLATE = None
_PANEL_MASK = None
_PANEL_MATCH = {"hwnd": 0, "checked": 0.0, "matched": False}
_PREVIEW_FRAME = {"hwnd": 0, "bgra": None, "rect": None, "source": ""}
_LIVE_PREVIEW = {"checked": 0.0}
_LAST_ERROR = ""


class _WindowCapture:
    """持有一个窗口的 WGC 会话；登录框关闭前不需要反复启动捕获。"""

    def __init__(self, hwnd):
        from windows_capture import WindowsCapture

        self.hwnd = int(hwnd)
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._frame = None
        self._closed = False
        self._error = ""
        capture = WindowsCapture(
            window_hwnd=self.hwnd,
            cursor_capture=False,
            draw_border=False,
        )

        @capture.event
        def on_frame_arrived(frame, control):
            try:
                image = np.asarray(frame.frame_buffer, dtype=np.uint8)
                if image.ndim != 3 or image.shape[2] != 4:
                    raise RuntimeError(f"窗口画面通道异常: {image.shape}")
                with self._lock:
                    self._frame = image.copy()
                    self._error = ""
                self._frame_ready.set()
            except Exception as exc:  # noqa: BLE001 回调异常只能记下
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"

        @capture.event
        def on_closed():
            with self._lock:
                self._closed = True

        self._capture = capture
        self._control = capture.start_free_threaded()

    def latest(self, timeout=CAPTURE_WAIT):
        self._frame_ready.wait(max(0.0, timeout))
        with self._lock:
            if self._frame is not None:
                return self._frame.copy(), self._error, self._closed
            return None, self._error, self._closed

    def stop(self):
        with self._lock:
            control = getattr(self, "_control", None)
            self._control = None
        if control is not None:
            try:
                control.stop()
            except Exception:  # noqa: BLE001 已关闭的会话不影响主流程
                pass


def _stop_window_capture():
    global _WINDOW_CAPTURE
    with _SESSION_LOCK:
        session = _WINDOW_CAPTURE
        _WINDOW_CAPTURE = None
    if session is not None:
        session.stop()


def _window_capture(hwnd):
    """取得当前登录窗口的 WGC 会话；窗口句柄变化时自动换会话。"""
    global _WINDOW_CAPTURE
    hwnd = int(hwnd)
    old = None
    with _SESSION_LOCK:
        current = _WINDOW_CAPTURE
        if current is not None and current.hwnd == hwnd:
            return current
        old = current
        _WINDOW_CAPTURE = _WindowCapture(hwnd)
        current = _WINDOW_CAPTURE
    if old is not None:
        old.stop()
    return current


def _capture_wgc_bgra(hwnd, timeout=CAPTURE_WAIT):
    for attempt in range(2):
        session = _window_capture(hwnd)
        bgra, error, closed = session.latest(timeout if attempt == 0 else 0.5)
        if bgra is not None:
            return bgra
        _stop_window_capture()
        if error:
            raise RuntimeError(f"WGC 抓取登录窗口失败: {error}")
        if closed:
            raise RuntimeError("WGC 会话已关闭")
    raise RuntimeError("WGC 等待登录窗口首帧超时")


def reset_state():
    """供测试或进程重载时清掉窗口查找缓存和抓取会话。"""
    global _LAST_ERROR
    _stop_window_capture()
    with _STATE_LOCK:
        _STATE.update(checked=0.0, hwnd=0, background=False, background_diff=None)
        _LAST_ERROR = ""
    with _PROCESS_LOCK:
        _PROCESS_CACHE.clear()
    with _STATE_LOCK:
        _PANEL_MATCH.update(hwnd=0, checked=0.0, matched=False)
        _PREVIEW_FRAME.update(hwnd=0, bgra=None, rect=None, source="")
        _LIVE_PREVIEW["checked"] = 0.0


def status():
    with _STATE_LOCK:
        return {
            "hwnd": int(_STATE["hwnd"]),
            "error": _LAST_ERROR,
            "background": bool(_STATE["background"]),
            "background_diff": _STATE["background_diff"],
        }


def _load_background_template():
    global _BG_TEMPLATE
    with _STATE_LOCK:
        if _BG_TEMPLATE is not None:
            return _BG_TEMPLATE
    raw = cv2.imread(str(BACKGROUND_FILE), cv2.IMREAD_COLOR)
    if raw is None:
        raise RuntimeError(f"登录背景模板不存在: {BACKGROUND_FILE}")
    template = cv2.resize(raw, BG_SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
    with _STATE_LOCK:
        if _BG_TEMPLATE is None:
            _BG_TEMPLATE = template
        return _BG_TEMPLATE


def background_diff(frame):
    """返回画面与纯登录背景图缩小后的平均像素差，越小越像。"""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or min(frame.shape[:2]) < 32:
        return float("inf")
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image = image[:, :, :3]
    small = cv2.resize(image, BG_SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
    template = _load_background_template()
    diff = cv2.absdiff(small[:BG_COMPARE_ROWS], template[:BG_COMPARE_ROWS])
    return float(diff.mean())


def is_login_background(frame):
    """当前帧是不是纯登录背景；命中后才允许扫描登录窗口。"""
    diff = background_diff(frame)
    matched = diff <= BG_MAX_MEAN_DIFF
    with _STATE_LOCK:
        _STATE["background"] = matched
        _STATE["background_diff"] = diff if diff != float("inf") else None
    return matched


def _load_connect_template():
    global _CONNECT_TEMPLATE, _CONNECT_MASK
    if _CONNECT_TEMPLATE is not None:
        return _CONNECT_TEMPLATE, _CONNECT_MASK
    raw = cv2.imread(str(CONNECT_TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape[2] < 4:
        raise RuntimeError(f"连接按钮模板不可用: {CONNECT_TEMPLATE_FILE}")
    _CONNECT_TEMPLATE = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    _CONNECT_MASK = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _CONNECT_TEMPLATE, _CONNECT_MASK


def _load_panel_template():
    global _PANEL_TEMPLATE, _PANEL_MASK
    if _PANEL_TEMPLATE is not None:
        return _PANEL_TEMPLATE, _PANEL_MASK
    raw = cv2.imread(str(PANEL_FILE), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape[2] < 4:
        raise RuntimeError(f"登录木牌模板不可用: {PANEL_FILE}")
    _PANEL_TEMPLATE = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    _PANEL_MASK = (raw[:, :, 3] > 0).astype(np.uint8) * 255
    return _PANEL_TEMPLATE, _PANEL_MASK


def _min_masked_diff(image, template, mask):
    """带遮罩的归一化像素差；OpenCV 在平坦区域会返回 NaN，这里直接跳过。"""
    if not np.any(mask):
        return None
    if int(mask.min()) == 255:
        # 全不透明模板不用带遮罩的慢路径（实测快约 10 倍）。
        result = cv2.matchTemplate(image, template, cv2.TM_SQDIFF_NORMED)
    else:
        result = cv2.matchTemplate(image, template, cv2.TM_SQDIFF_NORMED, mask=mask)
    if result.size == 0:
        return None
    finite = np.where(np.isfinite(result), result, np.inf)
    index = int(np.argmin(finite))
    diff = float(finite.flat[index])
    if not np.isfinite(diff):
        return None
    y, x = divmod(index, finite.shape[1])
    return diff, x, y


def _match_template_masked(image, template, mask, scales, threshold):
    best = None
    for scale in scales:
        tw = max(1, int(round(template.shape[1] * scale)))
        th = max(1, int(round(template.shape[0] * scale)))
        if tw > image.shape[1] or th > image.shape[0]:
            continue
        tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        found = _min_masked_diff(image, tpl, msk)
        if found is None:
            continue
        diff, x, y = found
        if best is None or diff < best[0]:
            best = (diff, x, y, tw, th, scale)
    if best is None or best[0] > threshold:
        return None
    diff, x, y, tw, th, scale = best
    score = 1.0 - max(0.0, min(1.0, diff))
    return score, x, y, tw, th, scale


def match_login_panel(panel):
    """用挖掉账号区的模板确认识别到的是登录木牌，不依赖手机号。"""
    if panel is None or min(panel.shape[:2]) < 64:
        return None
    image = panel[:, :, :3] if panel.ndim == 3 and panel.shape[2] >= 3 else panel
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    template, mask = _load_panel_template()
    matched = _match_template_masked(
        gray, template, mask, PANEL_SCALES, PANEL_MATCH_DIFF_THRESH)
    if matched is not None:
        return matched
    # 高 DPI、渲染缩放或系统主题会让木牌整体像素差不稳定；连接按钮是
    # 同一登录窗口上的强特征，可在木牌整框像素比对失败时独立确认。
    return match_connect_button(panel)


def login_panel_matched(hwnd, panel, now=None):
    """带短缓存的木牌确认；同一个窗口在 TTL 内只比对一次。"""
    now = time.monotonic() if now is None else now
    hwnd = int(hwnd)
    with _STATE_LOCK:
        cached = _PANEL_MATCH
        if cached["hwnd"] == hwnd and now - cached["checked"] < PANEL_MATCH_TTL:
            return cached["matched"]
    matched = match_login_panel(panel) is not None
    with _STATE_LOCK:
        _PANEL_MATCH.update(hwnd=hwnd, checked=now, matched=matched)
    return matched


def hide_account_area(panel):
    """按挖孔模板把账号区从实时登录窗口画面里也抹掉，不显示个人手机号。"""
    if not isinstance(panel, np.ndarray) or panel.ndim != 3 or panel.shape[2] != 4:
        return panel
    _template, mask = _load_panel_template()
    if mask.shape != panel.shape[:2]:
        mask = cv2.resize(mask, (panel.shape[1], panel.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    out = panel.copy()
    out[mask == 0] = 0
    return out


def remember_preview_frame(hwnd, panel, rect, source="auto"):
    """缓存已确认并脱敏的登录窗口，供手机预览直接合成。"""
    if not isinstance(panel, np.ndarray) or panel.ndim != 3 or panel.shape[2] != 4:
        return
    safe_panel = hide_account_area(panel).copy()
    safe_rect = {key: int(rect[key]) for key in ("left", "top", "width", "height")}
    with _STATE_LOCK:
        _PREVIEW_FRAME.update(
            hwnd=int(hwnd), bgra=safe_panel, rect=safe_rect, source=str(source))


def clear_preview_frame(source=None):
    with _STATE_LOCK:
        if source is not None and _PREVIEW_FRAME["source"] != source:
            return False
        had_frame = _PREVIEW_FRAME["bgra"] is not None
        _PREVIEW_FRAME.update(hwnd=0, bgra=None, rect=None, source="")
    return had_frame


def preview_hwnd():
    with _STATE_LOCK:
        return int(_PREVIEW_FRAME["hwnd"])


def overlay_cached_frame(frame):
    """只合成自动登录流程刚刚确认的登录框；这里不扫描也不抓取窗口。"""
    if not isinstance(frame, np.ndarray):
        return frame
    with _STATE_LOCK:
        panel = _PREVIEW_FRAME["bgra"]
        rect = dict(_PREVIEW_FRAME["rect"] or {})
    if panel is None or not rect:
        return frame
    try:
        if not is_login_background(frame):
            return frame
        client = window.game_client_region()
        if not client:
            return frame
        return composite(frame, panel, rect, client)
    except Exception as exc:  # noqa: BLE001 预览失败不能影响推流
        with _STATE_LOCK:
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return frame


def overlay_live_frame(frame, now=None):
    """手机横屏远控的无血条按需登录预览，不依赖断线重连开关。

    只有客户端正在推流且当前没有有效血条时才会调用。窗口扫描和抓取最多每
    LIVE_PREVIEW_TTL 秒执行一次，确认后复用脱敏缓存。
    """
    if not isinstance(frame, np.ndarray):
        return frame
    now = time.monotonic() if now is None else float(now)
    with _LIVE_PREVIEW_LOCK:
        with _STATE_LOCK:
            panel = _PREVIEW_FRAME["bgra"]
            rect = dict(_PREVIEW_FRAME["rect"] or {})
            due = now - float(_LIVE_PREVIEW["checked"]) >= LIVE_PREVIEW_TTL
            if due:
                _LIVE_PREVIEW["checked"] = now

        if panel is not None and rect:
            try:
                if is_login_background(frame):
                    if due:
                        hwnd = int(_PREVIEW_FRAME["hwnd"])
                        current = login_hwnd(now)
                        if not current or (hwnd and hwnd != current):
                            clear_preview_frame()
                            _stop_window_capture()
                            with _STATE_LOCK:
                                _STATE.update(checked=0.0, hwnd=0)
                            return frame
                    client = window.game_client_region()
                    return composite(frame, panel, rect, client) if client else frame
                clear_preview_frame("live")
                _stop_window_capture()
                with _STATE_LOCK:
                    _STATE.update(checked=0.0, hwnd=0)
            except Exception as exc:  # noqa: BLE001
                with _STATE_LOCK:
                    _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            return frame

        if not due:
            return frame
        try:
            if not is_login_background(frame):
                return frame
            hwnd = login_hwnd(now)
            if not hwnd:
                _stop_window_capture()
                return frame
            client = window.game_client_region()
            if not client:
                return frame
            captured, captured_rect = capture_login(hwnd)
            if not login_panel_matched(hwnd, captured):
                _stop_window_capture()
                return frame
            safe_panel = hide_account_area(captured)
            remember_preview_frame(hwnd, safe_panel, captured_rect, source="live")
            return composite(frame, safe_panel, captured_rect, client)
        except Exception as exc:  # noqa: BLE001 预览失败不能影响推流
            with _STATE_LOCK:
                _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            return frame


def match_connect_button(panel):
    """在登录窗口截图里找“连接”按钮，返回 (score, x, y, w, h, scale)。"""
    if panel is None or min(panel.shape[:2]) < 64:
        return None
    image = panel[:, :, :3] if panel.ndim == 3 and panel.shape[2] >= 3 else panel
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    template, mask = _load_connect_template()
    return _match_template_masked(
        gray, template, mask, CONNECT_SCALES, CONNECT_MATCH_DIFF_THRESH)


def _process_path(pid):
    if not pid:
        return ""
    handle = _KERNEL32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if not _KERNEL32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return ""
        return buf.value
    finally:
        _KERNEL32.CloseHandle(handle)


def _is_login_pid(pid):
    with _PROCESS_LOCK:
        cached = _PROCESS_CACHE.get(pid)
        if cached and time.monotonic() - cached[0] < PROCESS_TTL:
            return cached[1]
    path = _process_path(pid)
    result = os.path.basename(path).casefold() == LOGIN_PROCESS
    with _PROCESS_LOCK:
        _PROCESS_CACHE[pid] = (time.monotonic(), result)
    return result


def _is_login_process(hwnd):
    return _is_login_pid(window._window_pid(hwnd))


def _cloaked(hwnd):
    value = wintypes.DWORD(0)
    hr = _DWMAPI.DwmGetWindowAttribute(wintypes.HWND(hwnd), 14,
                                       ctypes.byref(value), ctypes.sizeof(value))
    return hr == 0 and bool(value.value)


def visible_rect(hwnd):
    """窗口真正可见的矩形，去掉 DWM 的隐形边框。"""
    rect = RECT()
    hr = _DWMAPI.DwmGetWindowAttribute(wintypes.HWND(hwnd), 9,
                                       ctypes.byref(rect), ctypes.sizeof(rect))
    if hr != 0:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        rect = RECT(left, top, right, bottom)
    return {"left": rect.left, "top": rect.top,
            "width": max(0, rect.right - rect.left),
            "height": max(0, rect.bottom - rect.top)}


def _is_login_window(hwnd):
    if not hwnd or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
        return False
    rect = visible_rect(hwnd)
    if rect["width"] < 64 or rect["height"] < 64 or _cloaked(hwnd):
        return False
    return _is_login_process(hwnd)


def _scan_login_window():
    hits = []

    def cb(hwnd, _):
        try:
            if _is_login_window(hwnd):
                hits.append(hwnd)
        except Exception:  # noqa: BLE001  单个窗口查不到就跳过
            pass

        def child_cb(child, __):
            try:
                if _is_login_window(child):
                    hits.append(child)
            except Exception:  # noqa: BLE001
                pass
            return True

        try:
            win32gui.EnumChildWindows(hwnd, child_cb, None)
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        win32gui.EnumWindows(cb, None)
    except Exception:  # noqa: BLE001
        return 0
    if not hits:
        return 0
    return max(hits, key=lambda h: visible_rect(h)["width"] * visible_rect(h)["height"])


def login_hwnd(now=None):
    now = time.monotonic() if now is None else now
    with _STATE_LOCK:
        if now - _STATE["checked"] < SCAN_TTL:
            return int(_STATE["hwnd"])
    hwnd = _scan_login_window()
    with _STATE_LOCK:
        _STATE["checked"] = now
        _STATE["hwnd"] = hwnd
    return hwnd


def grab_window_bgra(hwnd):
    """PrintWindow 抓取登录窗口，失败时退回窗口 DC。返回 BGRA。"""
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    w, h = right - left, bottom - top
    if w < 1 or h < 1:
        raise RuntimeError(f"登录窗口尺寸异常 {w}x{h}")

    hdc = _USER32.GetWindowDC(wintypes.HWND(hwnd))
    if not hdc:
        raise RuntimeError("GetWindowDC 取不到登录窗口 DC")
    mdc = bmp = old = None
    try:
        mdc = _GDI32.CreateCompatibleDC(hdc)
        bmp = _GDI32.CreateCompatibleBitmap(hdc, w, h)
        if not mdc or not bmp:
            raise RuntimeError("创建登录窗口位图失败")
        old = _GDI32.SelectObject(mdc, bmp)
        printed = _USER32.PrintWindow(wintypes.HWND(hwnd), mdc, 2)
        if not printed:
            printed = _USER32.PrintWindow(wintypes.HWND(hwnd), mdc, 0)
        if not printed and not _GDI32.BitBlt(mdc, 0, 0, w, h, hdc, 0, 0, 0x00CC0020):
            raise RuntimeError("PrintWindow/BitBlt 抓登录窗口失败")

        bi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER),
                              biWidth=w, biHeight=-h, biPlanes=1,
                              biBitCount=32, biCompression=0)
        buf = (ctypes.c_char * (w * h * 4))()
        if not _GDI32.GetDIBits(mdc, bmp, 0, h, ctypes.byref(buf),
                                ctypes.byref(bi), 0):
            raise RuntimeError("GetDIBits 取不到登录窗口像素")
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4).copy()
    finally:
        if old:
            _GDI32.SelectObject(mdc, old)
        if bmp:
            _GDI32.DeleteObject(bmp)
        if mdc:
            _GDI32.DeleteDC(mdc)
        _USER32.ReleaseDC(wintypes.HWND(hwnd), hdc)


def capture_login(hwnd):
    """抓一张登录窗口，返回 (BGRA, 可见矩形)。

    登录框是独立的高完整性分层窗口，普通权限进程用窗口 DC/PrintWindow
    只能拿到全黑；Windows Graphics Capture 可以读取这个窗口自己的画面。
    旧抓法留作 WGC 不可用时的回退。
    """
    global _LAST_ERROR
    wgc_error = None
    try:
        bgra = _capture_wgc_bgra(hwnd)
    except Exception as exc:  # noqa: BLE001 兼容没有 WGC 的环境
        wgc_error = exc
        bgra = grab_window_bgra(hwnd)

    if not np.any(bgra[:, :, :3] > 8):
        detail = f"；WGC: {wgc_error}" if wgc_error else ""
        raise RuntimeError(f"登录窗口画面为空{detail}")

    rect = visible_rect(hwnd)
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    x0, y0 = rect["left"] - left, rect["top"] - top
    x1, y1 = x0 + rect["width"], y0 + rect["height"]
    if 0 <= x0 < x1 <= bgra.shape[1] and 0 <= y0 < y1 <= bgra.shape[0]:
        bgra = bgra[y0:y1, x0:x1]

    alpha = bgra[:, :, 3]
    if int(alpha.max()) == 0:
        # PrintWindow 有些窗口只填 RGB，不写 alpha；这种按不透明处理。
        bgra[:, :, 3] = 255
    with _STATE_LOCK:
        _LAST_ERROR = ""
    return bgra, rect


def composite(frame, bgra, rect, client):
    """把登录窗口按屏幕位置贴到游戏帧；越界部分自动裁掉。"""
    fh, fw = frame.shape[:2]
    cw, ch = client.get("width", 0), client.get("height", 0)
    if cw <= 0 or ch <= 0:
        return frame

    sx, sy = fw / cw, fh / ch
    dx = int(round((rect["left"] - client["left"]) * sx))
    dy = int(round((rect["top"] - client["top"]) * sy))
    dw = max(1, int(round(rect["width"] * sx)))
    dh = max(1, int(round(rect["height"] * sy)))

    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(fw, dx + dw), min(fh, dy + dh)
    if x0 >= x1 or y0 >= y1:
        return frame

    ow, oh = bgra.shape[1], bgra.shape[0]
    src_x0 = int(round((x0 - dx) * ow / dw))
    src_y0 = int(round((y0 - dy) * oh / dh))
    src_x1 = int(round((x1 - dx) * ow / dw))
    src_y1 = int(round((y1 - dy) * oh / dh))
    patch = bgra[src_y0:src_y1, src_x0:src_x1]
    if patch.size == 0:
        return frame
    if patch.shape[1] != x1 - x0 or patch.shape[0] != y1 - y0:
        patch = cv2.resize(patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)

    alpha = patch[:, :, 3].astype(np.float32) / 255.0
    base = frame[y0:y1, x0:x1].astype(np.float32)
    merged = base * (1.0 - alpha[:, :, None]) + patch[:, :, :3].astype(np.float32) * alpha[:, :, None]

    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(merged, 0, 255).astype(np.uint8)
    return out


def overlay_frame(frame, now=None):
    """只处理输出帧；检测、导航、测谎都拿不到叠加后的画面。"""
    global _LAST_ERROR
    if not isinstance(frame, np.ndarray):
        return frame
    try:
        if not is_login_background(frame):
            # 离开登录画面后立刻关掉 WGC 会话和窗口查找缓存：
            # 游戏里每帧都扫描 sdologin 窗口和查询进程路径是白费性能。
            _stop_window_capture()
            with _STATE_LOCK:
                _STATE["checked"] = 0.0
                _STATE["hwnd"] = 0
            return frame
        hwnd = login_hwnd(now)
        if not hwnd:
            _stop_window_capture()
            return frame
        client = window.game_client_region()
        if not client:
            return frame
        bgra, rect = capture_login(hwnd)
        # 用挖孔模板确认这是登录木牌（账号区不参与匹配），再把账号区抹掉后叠加。
        if not login_panel_matched(hwnd, bgra):
            return frame
        bgra = hide_account_area(bgra)
        return composite(frame, bgra, rect, client)
    except Exception as e:  # noqa: BLE001  叠加失败不能影响预览
        with _STATE_LOCK:
            _LAST_ERROR = f"{type(e).__name__}: {e}"
        return frame
