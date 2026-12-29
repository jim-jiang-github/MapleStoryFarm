# -*- coding: utf-8 -*-
"""抓屏：BitBlt 游戏窗口的绘制表面，后台线程保留最新一帧。"""
import ctypes
import json
import threading
import time
from pathlib import Path
from ctypes import wintypes

import cv2
import mss
import numpy as np
import win32gui

from capture import window
from capture.debugframes import DebugFrameSequence
from inputs.screen_geometry import primary_monitor_rect
from infra import jsonstore
from infra import paths as apppaths
from settings import DEFAULT_FPS as STREAM_FPS_DEFAULT


SCREENSHOT = getattr(mss, "MSS", None) or getattr(mss, "mss")
CAPTURE_CONF_FILE = apppaths.data_file("captureconf.json")
CONF_LOCK = threading.Lock()
DEBUG_FRAME_INTERVAL = 1.0


def placeholder(msg=b"NO WINDOW"):
    img = np.full((360, 640, 3), 24, np.uint8)
    cv2.putText(img, msg.decode(), (40, 190), cv2.FONT_HERSHEY_DUPLEX,
                1.0, (120, 120, 120), 1, cv2.LINE_AA)
    return img


def _primary_monitor(sct):
    """双屏时也只取 Windows 主显示器，和手机端触控坐标映射保持一致。"""
    monitors = getattr(sct, "monitors", None) or []
    rect = primary_monitor_rect()
    if rect:
        left, top, right, bottom = rect
        want = (left, top, max(1, right - left), max(1, bottom - top))
        for monitor in monitors:
            got = (monitor["left"], monitor["top"],
                   monitor["width"], monitor["height"])
            if got == want:
                return monitor
        # mss 的 monitors 条目可能因 DPI 或桌面会话报告成逻辑尺寸。
        # 这时直接按 Windows 返回的主屏物理矩形抓，别退回第一块副屏。
        return {"left": want[0], "top": want[1],
                "width": want[2], "height": want[3]}
    if len(monitors) > 1:
        return monitors[1]
    return monitors[0] if monitors else {"left": 0, "top": 0,
                                         "width": 1920, "height": 1080}


# ---------------- 抓屏：优先读游戏窗口的绘制表面（原生像素） ----------------
# 以前用 mss 抓「屏幕上的一个区域」，踩到两个坑，而且都会表现成「人物识别不到」：
#   ① 权限：游戏以管理员身份运行（High 完整性）时，普通权限的服务 BitBlt 整屏会
#      被系统拒绝（实测 GetLastError=Access denied）。抓屏就此静默死掉，界面还在
#      刷几秒前的旧帧，看着像模板/尺度出了问题。
#   ② DPI：游戏是 DPI-unaware 进程，150% 缩放下它按 1366x768 渲染、再由 Windows
#      把整幅位图拉伸 1.5 倍铺到 2049x1152 物理像素上。抓屏幕 = 抓被拉糊的大图，
#      白算 2.25 倍像素，而且名字牌尺寸随系统缩放/RDP 分辨率漂移（scale 卡 1.0 的病根）。
# 改成 BitBlt 游戏窗口自己的 DC：拿到的是游戏原生渲染尺寸（1366x768），清晰、
# 模板 1:1 就能匹配（实测 0.998）、尺寸只跟游戏自己的渲染设置有关，与 DPI/RDP 无关，
# 而且窗口 DC 不受完整性级别限制（实测普通权限也能读到管理员窗口的画面）。

class _BmpHeader(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32)]


def _call_unaware(fn):
    """在「DPI 不感知」的线程上下文里调用 fn。

    本进程声明成 per-monitor aware，直接问 GetClientRect 拿到的是被 Windows
    **拉伸后**的物理尺寸（2049x1152）。临时把当前线程切成 unaware，问到的才是
    游戏自己的渲染尺寸（1366x768）——也就是窗口 DC 那张位图的真实大小。
    """
    u32 = ctypes.windll.user32
    old = None
    try:
        u32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        old = u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-1))   # UNAWARE
    except Exception:  # noqa: BLE001  老系统没这个 API
        old = None
    try:
        return fn()
    finally:
        if old:
            try:
                u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
            except Exception:  # noqa: BLE001
                pass


def native_client_size(hwnd):
    """游戏窗口的原生客户区尺寸（游戏自己渲染的像素数）。"""
    r = _call_unaware(lambda: win32gui.GetClientRect(hwnd))
    return r[2] - r[0], r[3] - r[1]


def grab_window(hwnd, region=None):
    """BitBlt 游戏窗口客户区或指定区域，返回原生分辨率 BGR 帧。"""
    client_w, client_h = native_client_size(hwnd)
    if client_w < 64 or client_h < 64:
        raise RuntimeError(f"客户区尺寸异常 {client_w}x{client_h}")
    if region is None:
        left, top, w, h = 0, 0, client_w, client_h
    else:
        left, top, w, h = map(int, region)
        if (left < 0 or top < 0 or w < 1 or h < 1
                or left + w > client_w or top + h > client_h):
            raise RuntimeError("窗口截图区域超出客户区")
    u32, gdi = ctypes.windll.user32, ctypes.windll.gdi32
    hdc = u32.GetDC(hwnd)
    if not hdc:
        raise RuntimeError("GetDC 取不到窗口 DC")
    mdc = bmp = None
    try:
        mdc = gdi.CreateCompatibleDC(hdc)
        bmp = gdi.CreateCompatibleBitmap(hdc, w, h)
        gdi.SelectObject(mdc, bmp)
        if not gdi.BitBlt(mdc, 0, 0, w, h, hdc, left, top, 0x00CC0020):
            raise RuntimeError(f"BitBlt 失败（错误码 {ctypes.get_last_error()}）")
        bi = _BmpHeader(biSize=ctypes.sizeof(_BmpHeader), biWidth=w, biHeight=-h,
                        biPlanes=1, biBitCount=32, biCompression=0)
        buf = (ctypes.c_char * (w * h * 4))()
        if not gdi.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0):
            raise RuntimeError("GetDIBits 取不到像素")
        # GetDIBits 给的是 BGRA，前三个通道正好是 BGR
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
    finally:
        if bmp:
            gdi.DeleteObject(bmp)
        if mdc:
            gdi.DeleteDC(mdc)
        u32.ReleaseDC(hwnd, hdc)


def _input_desktop_locked():
    """当前输入桌面是不是锁屏界面（Winlogon）。"""
    u32 = ctypes.windll.user32
    desk = u32.OpenInputDesktop(0, False, 0x0001)
    if not desk:
        return True
    try:
        name = ctypes.create_unicode_buffer(256)
        length = wintypes.DWORD()
        if not u32.GetUserObjectInformationW(
                desk, 2, name, 512, ctypes.byref(length)):
            return False
        return name.value.lower() != "default"
    finally:
        u32.CloseDesktop(desk)


def _open_input_desktop(u32):
    """打开当前输入桌面；优先申请完整权限，必要时退回只读。"""
    for access in (0x10000000, 0x000F01FF, 0x0001):
        desk = u32.OpenInputDesktop(0, False, access)
        if desk:
            return desk
    return None


_LOCK_CAPTURE_GUARD = threading.Lock()
_LOCK_CAPTURE_FAILED_AT = 0.0
_LOCK_CAPTURE_WORKER_UNTIL = 0.0
_LOCK_CAPTURE_ERROR = ""


def _set_lock_capture_error(message):
    global _LOCK_CAPTURE_ERROR
    _LOCK_CAPTURE_ERROR = str(message or "")


def lock_capture_error():
    """最近一次锁屏安全桌面抓取失败的原因。"""
    return _LOCK_CAPTURE_ERROR


def _capture_input_desktop_frame():
    """在当前线程切到输入桌面并抓一帧；调用线程不能持有窗口或钩子。"""
    u32, gdi = ctypes.windll.user32, ctypes.windll.gdi32
    desk = _open_input_desktop(u32)
    if not desk:
        _set_lock_capture_error("无法打开锁屏安全桌面（OpenInputDesktop 失败）")
        return None
    old_desk = u32.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId())
    if not old_desk or not u32.SetThreadDesktop(desk):
        _set_lock_capture_error("无法切换到锁屏安全桌面（SetThreadDesktop 失败）")
        u32.CloseDesktop(desk)
        return None
    hdc = bmp = mdc = old_bmp = None
    try:
        width = max(1, int(u32.GetSystemMetrics(0)))
        height = max(1, int(u32.GetSystemMetrics(1)))
        hdc = u32.GetDC(0)
        if not hdc:
            _set_lock_capture_error("无法获取锁屏画面 DC")
            return None
        mdc = gdi.CreateCompatibleDC(hdc)
        bmp = gdi.CreateCompatibleBitmap(hdc, width, height)
        if not mdc or not bmp:
            _set_lock_capture_error("无法创建锁屏画面缓冲区")
            return None
        old_bmp = gdi.SelectObject(mdc, bmp)
        # CAPTUREBLT 把锁屏界面的分层窗口也带进画面。
        if not gdi.BitBlt(mdc, 0, 0, width, height, hdc, 0, 0, 0x40CC0020):
            _set_lock_capture_error("BitBlt 抓取锁屏画面失败")
            return None
        bi = _BmpHeader(biSize=ctypes.sizeof(_BmpHeader), biWidth=width,
                        biHeight=-height, biPlanes=1, biBitCount=32,
                        biCompression=0)
        buf = (ctypes.c_char * (width * height * 4))()
        if not gdi.GetDIBits(mdc, bmp, 0, height, buf, ctypes.byref(bi), 0):
            _set_lock_capture_error("GetDIBits 读取锁屏画面失败")
            return None
        frame = np.frombuffer(buf, np.uint8).reshape(
            height, width, 4)[:, :, :3].copy()
        if int(frame[::8, ::8].max()) < 8:
            _set_lock_capture_error("锁屏画面为全黑，系统可能阻止了安全桌面抓取")
            return None
        _set_lock_capture_error("")
        return frame
    except Exception as e:  # noqa: BLE001
        _set_lock_capture_error(f"抓取锁屏画面异常: {type(e).__name__}: {e}")
        return None
    finally:
        if mdc and old_bmp:
            gdi.SelectObject(mdc, old_bmp)
        if bmp:
            gdi.DeleteObject(bmp)
        if mdc:
            gdi.DeleteDC(mdc)
        if hdc:
            u32.ReleaseDC(0, hdc)
        if old_desk:
            u32.SetThreadDesktop(old_desk)
        u32.CloseDesktop(desk)


def _capture_input_desktop_on_worker():
    """抓屏线程已绑定窗口/钩子时，用干净临时线程切安全桌面。"""
    result = []

    def run():
        try:
            frame = _capture_input_desktop_frame()
            if frame is not None:
                result.append(frame)
        except Exception:  # noqa: BLE001
            pass

    thread = threading.Thread(
        target=run, name="locked-screen-capture", daemon=True)
    thread.start()
    thread.join(0.8)
    return result[0] if result else None


def grab_locked_screen():
    """切到 Winlogon 桌面抓锁屏画面；普通屏幕抓屏拿不到安全桌面。

    mss 绑定的是创建时的 Default 桌面，锁屏时仍只能拿到黑帧。优先在抓屏线程
    直接切输入桌面；如果该线程持有窗口/钩子导致 SetThreadDesktop 失败，再换一个
    临时干净线程抓。抓到的画面包含锁屏界面和密码输入框。
    """
    global _LOCK_CAPTURE_FAILED_AT, _LOCK_CAPTURE_WORKER_UNTIL
    now = time.monotonic()
    with _LOCK_CAPTURE_GUARD:
        if now - _LOCK_CAPTURE_FAILED_AT < 0.25:
            return None
        use_worker = now < _LOCK_CAPTURE_WORKER_UNTIL
    frame = None if use_worker else _capture_input_desktop_frame()
    if frame is None:
        if not use_worker:
            with _LOCK_CAPTURE_GUARD:
                _LOCK_CAPTURE_WORKER_UNTIL = time.monotonic() + 5.0
        frame = _capture_input_desktop_on_worker()
    if frame is None:
        with _LOCK_CAPTURE_GUARD:
            _LOCK_CAPTURE_FAILED_AT = time.monotonic()
        if not lock_capture_error():
            _set_lock_capture_error("无法抓取锁屏安全桌面画面")
    else:
        _set_lock_capture_error("")
    return frame


class Grabber:
    """持续抓取游戏客户区，保留最新一帧供 Web 层取用。"""

    def __init__(self, target_fps=15):
        self._thread = None
        self._thread_lock = threading.Lock()
        self._capture_rate_lock = threading.Lock()
        self._capture_boosts = {}
        self._base_interval = 1.0 / float(target_fps)
        self.interval = self._base_interval
        # 抓屏线程用同一个条件变量发布新帧，识别线程可以等待帧更新，
        # 不需要各自维护一套轮询帧率。
        self.lock = threading.Condition()
        self.frame = placeholder()
        self.window_found = False
        self.window_minimized = False
        self.desktop_mode = False
        self.locked_capture_error = ""
        self.client_size = (0, 0)
        self.capture_fps = 0.0
        self.stream_fps = 0.0
        self.target_fps = float(target_fps)
        self.stream_fps_limit = int(STREAM_FPS_DEFAULT)
        self.last_sent_wall = 0.0
        self.frames_sent = 0
        self.last_frame_ts = 0.0
        self.frame_seq = 0
        self.error = ""
        self.debug_frames = None
        self.debug_frame_name = ""
        self.debug_frame_index = 0
        self.debug_frame_count = 0
        self.running = True
        self.mode = "game_shot"   # 默认直接读取游戏绘制表面
        self.prefer = "game_shot" # 当前画面来源，保留字段兼容旧接口
        self.win_fails = 0        # 窗口抓取连续失败次数
        self.win_error = ""       # 窗口抓取为什么失败（和屏幕的错误分开记，好排查）
        self.screen_until = 0.0   # 在这之前不再试窗口抓取（避免每帧白折腾）

    def set_prefer(self, value):
        """auto/window=屏幕上的游戏窗口；game_shot=游戏绘制表面；screen=屏幕区域。"""
        if self.debug_frames is not None:
            return "debug_frames"
        if value in ("auto", "window"):   # auto 是旧接口的兼容值，归到游戏窗口
            self.prefer = "window"
        elif value == "game_shot":
            self.prefer = "game_shot"
        elif value == "screen":
            self.prefer = value
        else:
            self.prefer = "window"
        self.mode = self.prefer
        self.window_found = False
        self.desktop_mode = False
        self.locked_capture_error = ""
        self.error = ""
        self.capture_fps = 0.0
        self.win_fails = 0
        self.screen_until = 0.0
        self._save_conf()
        return self.prefer

    def enable_debug_frames(self):
        directory = Path(apppaths.DATA_DIR) / "debug_frames"
        frames = DebugFrameSequence(directory)
        self.debug_frames = frames
        self.debug_frame_count = frames.count
        self.mode = "debug_frames"
        self.error = ""
        return frames.count

    def debug_info(self):
        with self.lock:
            return {
                "debug_frames": self.debug_frames is not None,
                "debug_frame": self.debug_frame_name,
                "debug_frame_index": self.debug_frame_index,
                "debug_frame_count": self.debug_frame_count,
            }

    def set_screen_offset(self, x, y):
        """屏幕区域左上角的绝对坐标，立即生效并写回 captureconf.json。"""
        x = max(-4096, min(8192, int(x)))
        y = max(-4096, min(8192, int(y)))
        window.SCREEN_REGION_X = x
        window.SCREEN_REGION_Y = y
        self._save_conf()
        return {"offset_x": x, "offset_y": y}

    def _apply_interval_locked(self):
        interval = self._base_interval
        for boost_fps in self._capture_boosts.values():
            interval = min(interval, 1.0 / float(boost_fps))
        self.interval = interval

    def set_capture_fps(self, value, persist=True):
        """设置抓屏基准帧率；手机横屏预览的临时加速不会改动这个值。"""
        try:
            val = int(value)
        except (TypeError, ValueError):
            raise ValueError("游戏画面录制帧率必须是 1~120 的整数")
        if not 1 <= val <= 120:
            raise ValueError("游戏画面录制帧率必须是 1~120 的整数")
        with self._capture_rate_lock:
            self.target_fps = val
            self._base_interval = 1.0 / val
            self._apply_interval_locked()
        # WebUI 渲染帧率是输出，不能比录制输入还高；降低输入时同步收紧。
        self.stream_fps_limit = min(self.stream_fps_limit, val)
        if persist:
            self._save_conf()
        return {"capture_fps_limit": val, "stream_fps_limit": self.stream_fps_limit}

    def acquire_capture_boost(self, fps=30):
        """临时提高抓屏帧率，供低延迟预览租用；返回用于释放的令牌。"""
        try:
            val = int(fps)
        except (TypeError, ValueError):
            raise ValueError("抓屏加速帧率必须是 1~120 的整数") from None
        if not 1 <= val <= 120:
            raise ValueError("抓屏加速帧率必须是 1~120 的整数")
        token = object()
        with self._capture_rate_lock:
            self._capture_boosts[token] = val
            self._apply_interval_locked()
        return token

    def release_capture_boost(self, token):
        """释放临时抓屏加速；多个预览同时存在时按最高需求取有效帧率。"""
        if token is None:
            return
        with self._capture_rate_lock:
            if self._capture_boosts.pop(token, None) is not None:
                self._apply_interval_locked()

    def set_stream_fps(self, value):
        """限制 WebUI 渲染每秒最多推送多少帧 MJPEG，立即生效并自动保存。"""
        try:
            val = int(value)
        except (TypeError, ValueError):
            raise ValueError("WebUI渲染帧率必须是 1~120 的整数")
        if not 1 <= val <= 120:
            raise ValueError("WebUI渲染帧率必须是 1~120 的整数")
        # WebUI 渲染是输出，不能超过游戏画面录制输入。
        val = min(val, int(self.target_fps))
        self.stream_fps_limit = val
        self._save_conf()
        return {"stream_fps_limit": val}

    def _save_conf(self):
        with CONF_LOCK:
            try:
                jsonstore.write_json(CAPTURE_CONF_FILE, {
                    "prefer": self.prefer,
                    "screen_x": window.SCREEN_REGION_X,
                    "screen_y": window.SCREEN_REGION_Y,
                    "capture_fps": int(self.target_fps),
                    "stream_fps": int(self.stream_fps_limit),
                }, indent=None)
            except Exception:
                pass

    def snapshot(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else placeholder()

    def wait_for_frame(self, after_seq=0, timeout=None):
        """等待抓屏线程发布比 after_seq 更新的帧。

        返回 ``(frame_seq, frame_copy)``；超时或没有新帧时返回 ``None``。
        多个识别消费者各自记录自己的序号，共享同一份抓屏频率，不会各自
        触发额外的系统截图。
        """
        try:
            after_seq = int(after_seq)
        except (TypeError, ValueError):
            after_seq = 0
        deadline = None
        if timeout is not None:
            deadline = time.monotonic() + max(0.0, float(timeout))
        with self.lock:
            while self.frame_seq <= after_seq:
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                self.lock.wait(remaining)
            if self.frame is None:
                return None
            return self.frame_seq, self.frame.copy()

    def stamp(self):
        """最新一帧的时间戳。判断"抓到的是不是前置之后的新帧"用。"""
        return self.last_frame_ts

    def wait_fresh(self, since, timeout=1.5):
        """等到出现比 since 更新的一帧；超时返回 False。"""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.last_frame_ts > since:
                return True
            time.sleep(0.01)
        return False

    def _grab(self, sct, hwnd, region):
        """按 prefer 抓游戏窗口 DC 或屏幕上的固定 1366x768 区域。"""
        # 锁屏是系统状态，和游戏窗口是否存在无关：一旦锁屏就抓屏幕，
        # 不拿游戏窗口的旧帧/黑屏冒充当前画面。
        if _input_desktop_locked():
            return self._grab_desktop(sct)
        if self.prefer == "game_shot":
            try:
                ghwnd = window.find_game_window()
                if not ghwnd:
                    raise RuntimeError("未找到游戏窗口")
                frame = grab_window(ghwnd)
                if int(frame[::8, ::8].max()) < 8:
                    raise RuntimeError("游戏窗口画面全黑")
                self.win_error = ""
                return frame, "game_shot"
            except Exception as e:  # noqa: BLE001
                self.win_error = f"{type(e).__name__}: {e}"
                self.error = f"抓屏失败｜游戏截图：{self.win_error}"
                return self._grab_desktop(sct)

        if self.prefer == "window":
            ghwnd = window.find_game_window()
            if not ghwnd:
                self.error = "未找到游戏窗口"
                return self._grab_desktop(sct)
            # 低延迟优先：直接抓窗口客户区所在的屏幕位置（桌面合成器即时输出）。
            # BitBlt 窗口 DC 对 DirectX 游戏要经 GDI 重定向，滞后 1~2 个合成周期。
            region = window.game_client_region(ghwnd)
            if region:
                try:
                    raw = sct.grab(region)
                    frame = np.asarray(raw)[:, :, :3].copy()
                    w, h = native_client_size(ghwnd)
                    if frame.shape[1] != w or frame.shape[0] != h:
                        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
                    if int(frame[::8, ::8].max()) >= 8:
                        self.win_error = ""
                        return frame, "window"
                except Exception as e:  # noqa: BLE001
                    self.win_error = f"屏幕：{type(e).__name__}: {e}"
            # 兜底：窗口被完全遮挡/最小化时屏幕上没有它的内容，退回读窗口 DC。
            try:
                frame = grab_window(ghwnd)
                if int(frame[::8, ::8].max()) < 8:
                    raise RuntimeError("游戏窗口画面全黑")
                self.win_error = ""
                return frame, "window"
            except Exception as e:  # noqa: BLE001
                self.win_error = (self.win_error + "｜" if self.win_error else "") + f"窗口：{type(e).__name__}: {e}"
                self.error = f"抓屏失败｜{self.win_error}"
                return self._grab_desktop(sct)

        if self.prefer == "screen":
            try:
                raw = sct.grab(window.screen_region())
                return np.asarray(raw)[:, :, :3].copy(), "screen"
            except Exception as e:  # noqa: BLE001
                self.error = f"抓屏失败｜屏幕：{type(e).__name__}: {e}"
                time.sleep(0.2)
                return None

        self.error = f"未知抓屏模式：{self.prefer}"
        time.sleep(0.2)
        return None

    def _grab_desktop(self, sct):
        """游戏窗口不在或已锁屏时抓主屏，让预览仍有当前画面。"""
        locked = _input_desktop_locked()
        if locked:
            # mss 绑定的是创建时的 Default 桌面；锁屏在 Winlogon 安全桌面，
            # 必须切线程桌面直接 BitBlt，才能看到登录框和密码圆点。
            secure = grab_locked_screen()
            if secure is not None and int(secure[::8, ::8].max()) >= 8:
                self.locked_capture_error = ""
                self.error = ""
                return secure, "locked"
            self.locked_capture_error = (
                lock_capture_error() or "无法抓取锁屏安全桌面画面")
            self.error = f"锁屏画面抓取失败：{self.locked_capture_error}"
        try:
            raw = sct.grab(_primary_monitor(sct))
            frame = np.asarray(raw)[:, :, :3].copy()
            return frame, "locked" if locked else "desktop"
        except Exception as e:  # noqa: BLE001
            self.error = f"抓屏失败｜桌面：{type(e).__name__}: {e}"
            if locked:
                return placeholder(b"LOCKED"), "locked"
            time.sleep(0.2)
            return None

    def run(self):
        if self.debug_frames is not None:
            self._run_debug_frames()
            return
        while self.running:
            self._run_screen()

    def start(self):
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                if not self.running:
                    raise RuntimeError("capture is still stopping")
                return
            self.running = True
            thread = threading.Thread(target=self.run, name="capture", daemon=True)
            thread.start()
            self._thread = thread

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self.running = False
        self.join(timeout=10)
        if self.is_alive():
            raise RuntimeError("capture did not stop within 10 seconds")

    def _run_debug_frames(self):
        while self.running:
            frame, mode, name, index, count = self._next_debug_frame()
            with self.lock:
                self.frame = frame
                self.frame_seq += 1
                self.lock.notify_all()
                self.window_found = True
                self.window_minimized = False
                self.client_size = (frame.shape[1], frame.shape[0])
                self.mode = mode
                self.last_frame_ts = time.time()
                self.error = ""
                interval = (
                    self.interval if mode == "debug_simulator"
                    else DEBUG_FRAME_INTERVAL
                )
                self.capture_fps = 1.0 / interval
                self.debug_frame_name = name
                self.debug_frame_index = index
                self.debug_frame_count = count
            time.sleep(interval)

    def _next_debug_frame(self):
        hwnd = window.find_debug_window()
        if hwnd:
            try:
                frame = grab_window(hwnd)
                if int(frame[::8, ::8].max()) >= 8:
                    self.win_error = ""
                    return frame, "debug_simulator", "输入模拟器", 1, 1
                self.win_error = "输入模拟器画面为空"
            except Exception as e:  # noqa: BLE001
                self.win_error = f"{type(e).__name__}: {e}"
        else:
            self.win_error = "找不到游戏窗口（调试模式下是输入模拟器窗口）"
        blank = np.full(
            (window.SCREEN_REGION_HEIGHT, window.SCREEN_REGION_WIDTH, 3),
            24,
            np.uint8,
        )
        cv2.putText(
            blank,
            "NO SIMULATOR",
            (40, 190),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        return blank, "debug_simulator", "输入模拟器", 1, 1

    def _run_screen(self):
        with SCREENSHOT() as sct:
            count, t0 = 0, time.perf_counter()
            while self.running:
                tick = time.perf_counter()
                got = self._grab(sct, None, None)
                if got is None:
                    with self.lock:
                        self.window_found = False
                        self.client_size = (0, 0)
                    continue
                frame, mode = got

                with self.lock:
                    self.frame = frame
                    self.frame_seq += 1
                    self.lock.notify_all()
                    # 桌面/锁屏帧不是游戏画面：window_found 必须为 False，
                    # 否则断线重连、挂机、识别会拿桌面帧继续跑。
                    self.window_found = mode not in ("desktop", "locked")
                    self.desktop_mode = mode in ("desktop", "locked")
                    if mode != "locked":
                        self.locked_capture_error = ""
                    self.window_minimized = False
                    # 客户区尺寸以实际抓到的帧为准：窗口抓取给原生像素，屏幕抓取给 DPI 拉伸后的尺寸。
                    self.client_size = (frame.shape[1], frame.shape[0])
                    self.mode = mode
                    self.last_frame_ts = time.time()
                    if mode == "locked" and self.locked_capture_error:
                        self.error = f"锁屏画面抓取失败：{self.locked_capture_error}"
                    else:
                        self.error = ""
                count += 1
                dt = time.perf_counter() - t0
                if dt >= 1.0:
                    self.capture_fps, count, t0 = count / dt, 0, time.perf_counter()

                spare = self.interval - (time.perf_counter() - tick)
                if spare > 0:
                    time.sleep(spare)

    def note_sent(self):
        self.frames_sent += 1
        self.last_sent_wall = time.time()


grabber = Grabber()


def _load_capture_conf():
    with CONF_LOCK:
        try:
            raw = json.loads(CAPTURE_CONF_FILE.read_text("utf-8"))
        except Exception:
            raw = {}
    window.SCREEN_REGION_X = window.DEFAULT_SCREEN_REGION_X
    window.SCREEN_REGION_Y = window.DEFAULT_SCREEN_REGION_Y
    # auto/window=屏幕上的游戏窗口；game_shot=游戏绘制表面；screen=屏幕区域。
    prefer = raw.get("prefer")
    if prefer in ("auto", "window", "screen", "game_shot"):
        grabber.prefer = prefer
    else:
        grabber.prefer = "game_shot"
    # 允许在 captureconf.json 里微调屏幕区域左上角坐标：
    try:
        window.SCREEN_REGION_X = int(raw.get("screen_x", window.SCREEN_REGION_X))
    except Exception:
        pass
    try:
        window.SCREEN_REGION_Y = int(raw.get("screen_y", window.SCREEN_REGION_Y))
    except Exception:
        pass
    try:
        cap_fps = int(raw.get("capture_fps", grabber.target_fps))
        if 1 <= cap_fps <= 120:
            grabber.set_capture_fps(cap_fps, persist=False)
    except Exception:
        pass
    try:
        stream_fps = int(raw.get("stream_fps", grabber.stream_fps_limit))
        if 1 <= stream_fps <= 120:
            grabber.stream_fps_limit = min(stream_fps, int(grabber.target_fps))
    except Exception:
        pass


def reload_profile():
    global CAPTURE_CONF_FILE
    was_debug = grabber.debug_frames is not None
    CAPTURE_CONF_FILE = apppaths.data_file("captureconf.json")
    _load_capture_conf()
    with grabber.lock:
        grabber.frame = placeholder()
        grabber.window_found = False
        grabber.window_minimized = False
        grabber.client_size = (0, 0)
        grabber.last_frame_ts = 0.0
        grabber.error = ""
        grabber.debug_frame_name = ""
        grabber.debug_frame_index = 0
        grabber.debug_frame_count = 0
        grabber.mode = "debug_frames" if was_debug else grabber.prefer
    if was_debug:
        grabber.enable_debug_frames()


# 直接导入 web.routes.status 做测试 / 其它入口装配时，也要带上存盘里的采集参数。
_load_capture_conf()


def start():
    """启动抓屏线程（由 server.py 在装配阶段调用）。"""
    _load_capture_conf()
    grabber.start()


def stop():
    grabber.stop()
