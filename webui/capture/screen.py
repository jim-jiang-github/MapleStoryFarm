# -*- coding: utf-8 -*-
"""抓屏：BitBlt 游戏窗口的绘制表面，后台线程保留最新一帧。"""
import ctypes
import json
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np
import win32gui

from capture import window
from capture.debugframes import DebugFrameSequence
from infra import jsonstore
from infra import paths as apppaths
from settings import DEFAULT_FPS as STREAM_FPS_DEFAULT


SCREENSHOT = getattr(mss, "MSS", None) or getattr(mss, "mss")
CAPTURE_CONF_FILE = apppaths.data_file("captureconf.json")
CONF_LOCK = threading.Lock()
UDP_PORT = 9999
DEBUG_FRAME_INTERVAL = 1.0


def placeholder(msg=b"NO WINDOW"):
    img = np.full((360, 640, 3), 24, np.uint8)
    cv2.putText(img, msg.decode(), (40, 190), cv2.FONT_HERSHEY_DUPLEX,
                1.0, (120, 120, 120), 1, cv2.LINE_AA)
    return img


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


class Grabber:
    """持续抓取游戏客户区，保留最新一帧供 Web 层取用。"""

    def __init__(self, target_fps=50):
        self._thread = None
        self._thread_lock = threading.Lock()
        self.interval = 1.0 / target_fps
        self.lock = threading.Lock()
        self.frame = placeholder()
        self.window_found = False
        self.window_minimized = False
        self.client_size = (0, 0)
        self.capture_fps = 0.0
        self.stream_fps = 0.0
        self.target_fps = float(target_fps)
        self.stream_fps_limit = int(STREAM_FPS_DEFAULT)
        self.last_sent_wall = 0.0
        self.frames_sent = 0
        self.last_frame_ts = 0.0
        self.error = ""
        self.udp_peer = ""    # UDP 推流发送端的地址，VM 输入代理拿它自动找 VM
        self.debug_frames = None
        self.debug_frame_name = ""
        self.debug_frame_index = 0
        self.debug_frame_count = 0
        self.running = True
        self.mode = "window"      # window = VM 窗口 DC 裁剪；screen = 退回桌面区域
        self.prefer = "screen"    # 固定抓 1366×768 VM 区域，保留字段兼容旧接口
        self.win_fails = 0        # 窗口抓取连续失败次数
        self.win_error = ""       # 窗口抓取为什么失败（和屏幕的错误分开记，好排查）
        self.screen_until = 0.0   # 在这之前不再试窗口抓取（避免每帧白折腾）

    def set_prefer(self, value):
        """udp=VM 内推流；window=屏幕上的游戏窗口；game_shot=游戏绘制表面；screen=屏幕区域。"""
        if self.debug_frames is not None:
            return "debug_frames"
        if value == "udp":
            self.prefer = "udp"
        elif value in ("auto", "window"):   # auto 是旧接口的兼容值，归到游戏窗口
            self.prefer = "window"
        elif value == "game_shot":
            self.prefer = "game_shot"
        elif value == "screen":
            self.prefer = value
        else:
            self.prefer = "window"
        self.mode = self.prefer
        self.window_found = False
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

    def set_vm_offset(self, x, y):
        """微调虚拟机画面起点，立即生效并写回 captureconf.json。"""
        x = max(-200, min(200, int(x)))
        y = max(-200, min(200, int(y)))
        window.VM_REGION_OFFSET_X = x
        window.VM_REGION_OFFSET_Y = y
        self._save_conf()
        return {"offset_x": x, "offset_y": y}

    def set_screen_offset(self, x, y):
        """屏幕区域左上角的绝对坐标，立即生效并写回 captureconf.json。"""
        x = max(-4096, min(8192, int(x)))
        y = max(-4096, min(8192, int(y)))
        window.SCREEN_REGION_X = x
        window.SCREEN_REGION_Y = y
        self._save_conf()
        return {"offset_x": x, "offset_y": y}

    def set_vm_window(self, title):
        """切换抓屏目标 VM，立即生效并自动保存。"""
        if not window.set_vm_window(title):
            return None
        self._save_conf()
        return window.capture_info()

    def set_capture_fps(self, value):
        """限制抓屏线程每秒最多抓多少帧，立即生效并自动保存。"""
        try:
            val = int(value)
        except (TypeError, ValueError):
            raise ValueError("截图帧率必须是 1~120 的整数")
        if not 1 <= val <= 120:
            raise ValueError("截图帧率必须是 1~120 的整数")
        self.target_fps = val
        self.interval = 1.0 / val
        self._save_conf()
        return {"capture_fps_limit": val}

    def set_stream_fps(self, value):
        """限制 MJPEG 预览每秒最多推多少帧，立即生效并自动保存。"""
        try:
            val = int(value)
        except (TypeError, ValueError):
            raise ValueError("推送帧率必须是 1~120 的整数")
        if not 1 <= val <= 120:
            raise ValueError("推送帧率必须是 1~120 的整数")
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
                    "vm_title": window.WINDOW_TITLE,
                    "vm_offset_x": window.VM_REGION_OFFSET_X,
                    "vm_offset_y": window.VM_REGION_OFFSET_Y,
                    "capture_fps": int(self.target_fps),
                    "stream_fps": int(self.stream_fps_limit),
                }, indent=None)
            except Exception:
                pass

    def snapshot(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else placeholder()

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
                time.sleep(0.2)
                return None

        if self.prefer == "window":
            ghwnd = window.find_game_window()
            if not ghwnd:
                self.error = "未找到游戏窗口"
                time.sleep(0.2)
                return None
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
                time.sleep(0.2)
                return None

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

    def _run_udp(self):
        """收 UDP 帧，sender 跑在 VM 内。协议见 tools/udp_game_stream.py。"""
        with self.lock:
            self.mode = "udp"
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.bind(("0.0.0.0", UDP_PORT))
        sock.settimeout(1.0)
        print(f"udp capture -> listening on :{UDP_PORT}", flush=True)

        header = struct.Struct("<4sIIII")
        frame_id = None
        chunks = {}
        last_packet = time.time()
        count, t0 = 0, time.perf_counter()
        try:
            while self.running and self.prefer == "udp":
                try:
                    data, addr = sock.recvfrom(65535)
                    self.udp_peer = addr[0]
                except socket.timeout:
                    if time.time() - last_packet > 2.0:
                        with self.lock:
                            self.window_found = False
                            self.error = "UDP 抓屏：超过 2 秒没收到帧"
                    continue
                last_packet = time.time()
                if len(data) < header.size or data[:4] != b"MSF1":
                    continue
                _, fid, idx, total, plen = header.unpack(data[:header.size])
                payload = data[header.size:]
                if fid != frame_id:
                    frame_id = fid
                    chunks = {}
                if idx >= total:
                    continue
                chunks[idx] = payload
                if len(chunks) != total:
                    continue
                if sum(map(len, chunks.values())) != plen:
                    continue
                payload = b"".join(chunks[i] for i in range(total))
                img = cv2.imdecode(np.frombuffer(payload, np.uint8),
                                   cv2.IMREAD_COLOR)
                chunks = {}
                if img is None:
                    continue
                with self.lock:
                    self.frame = img
                    self.window_found = True
                    self.window_minimized = False
                    self.client_size = (img.shape[1], img.shape[0])
                    self.mode = "udp"
                    self.last_frame_ts = time.time()
                    self.error = ""
                count += 1
                now = time.perf_counter()
                if now - t0 >= 1.0:
                    self.capture_fps, count, t0 = count / (now - t0), 0, now
        finally:
            sock.close()

    def run(self):
        if self.debug_frames is not None:
            self._run_debug_frames()
            return
        while self.running:
            if self.prefer == "udp":
                self._run_udp()
            else:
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
            while self.running and self.prefer != "udp":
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
                    self.window_found = True
                    self.window_minimized = False
                    # 客户区尺寸以实际抓到的帧为准：窗口抓取给原生像素，屏幕抓取给 DPI 拉伸后的尺寸。
                    self.client_size = (frame.shape[1], frame.shape[0])
                    self.mode = mode
                    self.last_frame_ts = time.time()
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
    window.WINDOW_TITLE = window.DEFAULT_WINDOW_TITLE
    window.SCREEN_REGION_X = window.DEFAULT_SCREEN_REGION_X
    window.SCREEN_REGION_Y = window.DEFAULT_SCREEN_REGION_Y
    window.VM_REGION_OFFSET_X = window.DEFAULT_VM_REGION_OFFSET_X
    window.VM_REGION_OFFSET_Y = window.DEFAULT_VM_REGION_OFFSET_Y
    # udp = VM 内 sender 推帧；auto/window/screen = 宿主机抓窗口的兼容策略。
    prefer = raw.get("prefer")
    if prefer == "udp":
        grabber.prefer = "udp"
    elif prefer in ("auto", "window", "screen", "game_shot"):
        grabber.prefer = prefer
    else:
        grabber.prefer = "screen"
    vm_title = raw.get("vm_title")
    if isinstance(vm_title, str) and vm_title:
        window.set_vm_window(vm_title)
    # 允许在 captureconf.json 里微调虚拟机画面的起点：
    #   vm_offset_x / vm_offset_y（相对 VM 窗口客户区左上角）
    try:
        window.SCREEN_REGION_X = int(raw.get("screen_x", window.SCREEN_REGION_X))
    except Exception:
        pass
    try:
        window.SCREEN_REGION_Y = int(raw.get("screen_y", window.SCREEN_REGION_Y))
    except Exception:
        pass
    try:
        window.VM_REGION_OFFSET_X = int(raw.get("vm_offset_x", window.VM_REGION_OFFSET_X))
    except Exception:
        pass
    try:
        window.VM_REGION_OFFSET_Y = int(raw.get("vm_offset_y", window.VM_REGION_OFFSET_Y))
    except Exception:
        pass
    try:
        cap_fps = int(raw.get("capture_fps", grabber.target_fps))
        if 1 <= cap_fps <= 120:
            grabber.target_fps = cap_fps
            grabber.interval = 1.0 / cap_fps
    except Exception:
        pass
    try:
        stream_fps = int(raw.get("stream_fps", grabber.stream_fps_limit))
        if 1 <= stream_fps <= 120:
            grabber.stream_fps_limit = stream_fps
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
