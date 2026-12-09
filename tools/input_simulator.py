# -*- coding: utf-8 -*-
"""模拟冒险岛客户端：把视频铺满客户区，并叠加鼠标/按键接收数据。

视频放在应用目录即可，按文件名顺序循环播放。也可以在命令行传视频路径。
服务端启动调试模式时会自动打开这个窗体，标题固定为「冒险岛怀旧服」。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk


TITLE = "冒险岛怀旧服"
BASE_URL = "http://127.0.0.1:8765"
DEFAULT_CLIENT_SIZE = (1366, 768)
MIN_PLAY_FPS = 25.0
VIDEO_EXTS = frozenset({
    ".mp4", ".avi", ".mkv", ".mov", ".webm", ".wmv", ".m4v",
})
SIM_PID_FILE = Path(tempfile.gettempdir()) / "maplestoryfarm-simulator.pid"

ACTION_KEYS = {
    "left": "Left", "right": "Right", "up": "Up", "down": "Down",
    "jump": "Alt_L", "attack": "Control_L", "pick": "z",
    "pot8": "8", "pot9": "9", "pot0": "0",
}
LABELS = {
    "left": "左", "right": "右", "up": "上", "down": "下",
    "jump": "跳跃", "attack": "攻击", "pick": "拾取",
    "pot8": "药水 8", "pot9": "药水 9", "pot0": "药水 0",
}
KEYSYM_ACTIONS = {
    "Left": "left", "Right": "right", "Up": "up", "Down": "down",
    "Alt_L": "jump", "Alt_R": "jump",
    "Control_L": "attack", "Control_R": "attack",
    "z": "pick", "Z": "pick",
    "8": "pot8", "9": "pot9", "0": "pot0",
}


def _print_usage():
    print("用法: python tools/input_simulator.py [服务地址] [视频文件...]")
    print("视频直接放在应用目录即可；也可以传 --video 文件路径。")
    print("参数: --fps N 固定播放帧率；--size WxH 客户区尺寸；--native-size 按视频原始尺寸。")


def _parse_args(argv):
    base_url = BASE_URL
    explicit = []
    directories = []
    fps = 0.0
    window_size = DEFAULT_CLIENT_SIZE
    native_size = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            _print_usage()
            raise SystemExit(0)
        if arg == "--base-url" and i + 1 < len(argv):
            base_url = argv[i + 1]
            i += 2
            continue
        if arg in ("--video", "-v") and i + 1 < len(argv):
            explicit.append(Path(argv[i + 1]).expanduser())
            i += 2
            continue
        if arg == "--video-dir" and i + 1 < len(argv):
            directories.append(Path(argv[i + 1]).expanduser())
            i += 2
            continue
        if arg == "--fps" and i + 1 < len(argv):
            try:
                fps = float(argv[i + 1])
            except ValueError:
                fps = 0.0
            i += 2
            continue
        if arg == "--size" and i + 1 < len(argv):
            try:
                width, height = argv[i + 1].lower().split("x", 1)
                window_size = (int(width), int(height))
            except ValueError:
                window_size = DEFAULT_CLIENT_SIZE
            i += 2
            continue
        if arg == "--native-size":
            native_size = True
            i += 1
            continue
        if arg.startswith(("http://", "https://")):
            base_url = arg
        else:
            path = Path(arg).expanduser()
            if path.is_dir():
                directories.append(path)
            else:
                explicit.append(path)
        i += 1
    return base_url.rstrip("/"), explicit, directories, fps, window_size, native_size


def _app_roots(extra_dirs=()):
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    roots.extend([
        Path(__file__).resolve().parent.parent,  # 源码模式的仓库根目录
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent / "dist" / "MapleStoryFarmSimulator",
        Path.cwd(),
    ])
    roots.extend(extra_dirs)
    seen = set()
    unique = []
    for root in roots:
        try:
            key = str(Path(root).resolve()).casefold()
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            unique.append(Path(root))
    return unique


def _discover_videos(explicit=(), extra_dirs=()):
    found = []
    seen = set()

    def add(path):
        try:
            resolved = Path(path).resolve()
        except OSError:
            return
        key = str(resolved).casefold()
        if key in seen:
            return
        if not resolved.is_file() or resolved.suffix.lower() not in VIDEO_EXTS:
            return
        seen.add(key)
        found.append(resolved)

    for path in explicit:
        add(path)

    for root in _app_roots(extra_dirs):
        for folder in (root, root / "videos", root / "sim_videos"):
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
                add(path)
    return found


_FONT_CACHE = {}


def _font(size):
    size = max(10, int(size))
    if size not in _FONT_CACHE:
        font = None
        for candidate in (
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ):
            if Path(candidate).is_file():
                font = ImageFont.truetype(candidate, size)
                break
        if font is None:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
        _FONT_CACHE[size] = font
    return _FONT_CACHE[size]


class VideoSimulator:
    def __init__(self, root, base_url, videos, fps_override=0.0,
                 window_size=DEFAULT_CLIENT_SIZE, native_size=False):
        self.root = root
        self.base_url = base_url
        self.videos = [str(path) for path in videos]
        self.video_index = 0
        self.cap = None
        self.fps = 30.0
        self.fps_override = max(0.0, float(fps_override or 0.0))
        self.window_size = tuple(int(v) for v in window_size)
        self.native_size = bool(native_size)
        self.frame_size = self.window_size
        self.next_tick = time.perf_counter()
        self.photo = None
        self.sized_once = False

        self.mouse_point = None
        self.mouse_source = (1366, 768)
        self.buttons = deque(maxlen=12)
        self.active_buttons = set()

        self.connected = False
        self.event_cursor = 0
        self.retry_pending = False
        self.heartbeat_started = False
        self.poll_started = False

        root.title(TITLE)
        root.configure(background="#000000")
        root.resizable(False, False)
        self.view = tk.Label(root, background="#000000", bd=0,
                             highlightthickness=0)
        self.view.pack(fill="both", expand=True)

        root.bind_all("<KeyPress>", self._key_down)
        root.bind_all("<KeyRelease>", self._key_up)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._save_pid()

        self._open_current()
        root.after(50, self._tick)
        root.after(200, self._register)

    # ---------- 窗口 / 视频 ----------
    def _save_pid(self):
        try:
            SIM_PID_FILE.write_text(str(os.getpid()), encoding="ascii")
        except OSError:
            pass

    def _clear_pid(self):
        try:
            if SIM_PID_FILE.is_file() and SIM_PID_FILE.read_text(
                    encoding="ascii", errors="replace").strip() == str(os.getpid()):
                SIM_PID_FILE.unlink()
        except OSError:
            pass

    def _set_client_size(self, width, height):
        width = max(320, min(4096, int(width)))
        height = max(200, min(2160, int(height)))
        self.frame_size = (width, height)
        if self.sized_once:
            x, y = self.root.winfo_x(), self.root.winfo_y()
        else:
            x = max(0, (self.root.winfo_screenwidth() - width) // 2)
            y = max(0, (self.root.winfo_screenheight() - height) // 3)
            self.sized_once = True
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.update_idletasks()

    def _release_cap(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _open_current(self):
        self._release_cap()
        if not self.videos:
            self._set_client_size(*self.frame_size)
            return False
        for _ in range(len(self.videos)):
            path = self.videos[self.video_index]
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if fps <= 1 or fps > 240:
                    fps = 30.0
                if self.fps_override > 0:
                    fps = self.fps_override
                elif fps < MIN_PLAY_FPS:
                    fps = MIN_PLAY_FPS
                fps = min(240.0, max(1.0, float(fps)))
                if width < 320 or height < 200:
                    width, height = 1366, 768
                if self.native_size:
                    target_size = (width, height)
                else:
                    target_size = self.window_size
                self.cap = cap
                self.fps = float(fps)
                self.next_tick = time.perf_counter()
                self._set_client_size(*target_size)
                print(f"[sim] 播放视频: {path} (源 {width}x{height} -> "
                      f"窗口 {target_size[0]}x{target_size[1]}, {fps:.1f}fps)",
                      flush=True)
                return True
            cap.release()
            self.video_index = (self.video_index + 1) % len(self.videos)
        self._set_client_size(*self.frame_size)
        return False

    def _next_video(self):
        if not self.videos:
            return
        self.video_index = (self.video_index + 1) % len(self.videos)
        self._open_current()

    def _tick(self):
        now = time.perf_counter()
        interval = 1.0 / max(1.0, self.fps)
        if now < self.next_tick:
            delay = max(1, int((self.next_tick - now) * 1000))
            self.root.after(delay, self._tick)
            return
        if now - self.next_tick > interval * 2:
            self.next_tick = now + interval
        else:
            self.next_tick += interval
        if self.cap is None:
            frame = None
        else:
            ok, frame = self.cap.read()
            if not ok:
                self._next_video()
                self.root.after(50, self._tick)
                return
        self._draw(frame)
        self.root.after(1, self._tick)

    # ---------- 叠加层 ----------
    def _draw(self, frame):
        width, height = self.frame_size
        if frame is None:
            image = Image.new("RGBA", (width, height), (0, 0, 0, 255))
        else:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height),
                                   interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).convert("RGBA")

        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        self._draw_buttons(draw, width, height)
        self._draw_mouse(draw, width, height)
        image = Image.alpha_composite(image, overlay).convert("RGB")
        self.photo = ImageTk.PhotoImage(image)
        self.view.configure(image=self.photo)

    def _draw_buttons(self, draw, width, height):
        now = time.monotonic()
        recent = [(name, stamp) for name, stamp in self.buttons
                  if now - stamp <= 6.0][:8]
        if not recent:
            return
        size = max(13, min(22, width // 64))
        font = _font(size)
        line = size + 7
        pad = max(8, width // 160)
        text_width = max(float(draw.textlength(name, font=font))
                         for name, _ in recent)
        box = (pad, pad, int(pad * 2 + text_width + 18),
               int(pad * 2 + line * len(recent)))
        draw.rounded_rectangle(box, radius=6, fill=(0, 0, 0, 165))
        for index, (name, _) in enumerate(recent):
            draw.text((pad + 9, pad + 6 + index * line), name,
                      font=font, fill=(255, 255, 255, 255))

    def _draw_mouse(self, draw, width, height):
        if self.mouse_point is None:
            return
        src_w, src_h = self.mouse_source
        if src_w <= 0 or src_h <= 0:
            return
        x = int(round(self.mouse_point[0] * width / src_w))
        y = int(round(self.mouse_point[1] * height / src_h))
        radius = max(5, min(width, height) // 70)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill=(255, 0, 0, 255), outline=(255, 255, 255, 255),
                     width=2)

    # ---------- 按键 ----------
    def _key_down(self, event):
        action = KEYSYM_ACTIONS.get(event.keysym)
        if not action or action in self.active_buttons:
            return
        self.active_buttons.add(action)
        self.buttons.append((LABELS[action], time.monotonic()))

    def _key_up(self, event):
        action = KEYSYM_ACTIONS.get(event.keysym)
        if action:
            self.active_buttons.discard(action)

    # ---------- 服务连接 / 事件 ----------
    def _request(self, path, payload=None, base_url=None):
        base_url = base_url or self.base_url
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            base_url + path, data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method="POST" if data else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            try:
                result = json.loads(error.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                result = {}
            raise RuntimeError(result.get("error") or f"HTTP {error.code}")
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"连接服务失败: {error}")
        if not isinstance(result, dict):
            raise RuntimeError("服务返回了无效响应")
        if not result.get("ok"):
            raise RuntimeError(result.get("error") or "服务未确认操作")
        return result

    def _run_async(self, work, done):
        def runner():
            try:
                result = work()
            except Exception as error:  # noqa: BLE001
                self.root.after(0, lambda: done(None, error))
            else:
                self.root.after(0, lambda: done(result, None))
        threading.Thread(target=runner, daemon=True).start()

    def _retry_register(self):
        if self.retry_pending:
            return
        self.retry_pending = True
        self.root.after(1000, self._do_retry)

    def _do_retry(self):
        self.retry_pending = False
        self._register()

    def _register(self):
        if self.connected:
            return
        payload = {"hwnd": int(self.root.winfo_id()), "pid": os.getpid()}

        def complete(result, error):
            if error:
                self._retry_register()
                return
            self.connected = True
            self.event_cursor = int(result.get("mouse_cursor") or 0)
            if not self.heartbeat_started:
                self.heartbeat_started = True
                self._heartbeat()
            if not self.poll_started:
                self.poll_started = True
                self._poll_events()

        self._run_async(
            lambda: self._request("/api/input-test/register", payload),
            complete,
        )

    def _heartbeat(self):
        if not self.connected:
            return
        payload = {"hwnd": int(self.root.winfo_id()), "pid": os.getpid()}

        def complete(_result, error):
            if error:
                self._disconnect()
                return
            self.root.after(2500, self._heartbeat)

        self._run_async(
            lambda: self._request("/api/input-test/heartbeat", payload),
            complete,
        )

    def _poll_events(self):
        if not self.connected:
            return
        cursor = self.event_cursor

        def complete(result, error):
            if error:
                self._disconnect()
                return
            for event in result.get("events", []):
                x, y = event.get("x"), event.get("y")
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    self.mouse_point = (float(x), float(y))
                    width = event.get("width") or self.mouse_source[0]
                    height = event.get("height") or self.mouse_source[1]
                    if isinstance(width, (int, float)) and width > 0:
                        self.mouse_source = (float(width), float(height))
            self.event_cursor = int(result.get("cursor") or cursor)
            self.root.after(250, self._poll_events)

        self._run_async(
            lambda: self._request(
                f"/api/input-test/events?after={cursor}",
            ),
            complete,
        )

    def _disconnect(self):
        self.connected = False
        self.heartbeat_started = False
        self.poll_started = False
        self._retry_register()

    def _close(self):
        if self.connected:
            payload = {"hwnd": int(self.root.winfo_id()), "pid": os.getpid()}
            try:
                self._request("/api/input-test/unregister", payload)
            except Exception:  # noqa: BLE001
                pass
        self._release_cap()
        self._clear_pid()
        self.root.destroy()


def main():
    base_url, explicit, directories, fps, window_size, native_size = _parse_args(
        sys.argv[1:]
    )
    videos = _discover_videos(explicit, directories)
    if not videos:
        print("[sim] 应用目录没找到视频，显示黑屏。把 mp4/avi/mkv 放进来即可。",
              flush=True)
    root = tk.Tk()
    VideoSimulator(root, base_url, videos, fps, window_size, native_size)
    root.mainloop()


if __name__ == "__main__":
    main()
