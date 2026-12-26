# -*- coding: utf-8 -*-
"""模拟冒险岛客户端：把视频铺满客户区，并叠加鼠标/按键接收数据。

视频放在应用目录即可，按文件名顺序循环播放。也可以在命令行传视频路径。
服务端启动调试模式时会自动打开这个窗体，标题固定为「mdxs」。
把 YOLO .pt 权重拖进窗口会直接用它标注当前画面，只走模型原始输出。
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageFont, ImageTk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # 源码环境没装时仍可用 O 选择文件
    DND_FILES = None
    TkinterDnD = None


TITLE = "mdxs"
BASE_URL = "http://127.0.0.1:8765"
DEFAULT_CLIENT_SIZE = (1366, 768)
MIN_PLAY_FPS = 25.0
VIDEO_EXTS = frozenset({
    ".mp4", ".avi", ".mkv", ".mov", ".webm", ".wmv", ".m4v",
})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
WEIGHT_EXTS = frozenset({".pt"})
DET_CONF = 0.05
DET_IMGSZ = 640
DET_DEVICE = "cpu"
TRACK_FRAME_SIZE = (750, 500)
TRACK_FRAME_FALLBACK_ROI = (308, 138, 750, 500)


def _frame_dimensions(value):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        width = int(round(float(value[0])))
        height = int(round(float(value[1])))
    except (TypeError, ValueError, OverflowError):
        return None
    if width < 320 or height < 200:
        return None
    return width, height


def _frame_roi(value, canvas_size):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x, y, width, height = (int(round(float(part))) for part in value)
    except (TypeError, ValueError, OverflowError):
        return None
    canvas_w, canvas_h = canvas_size
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        return None
    if x >= canvas_w or y >= canvas_h:
        return None
    width = min(width, canvas_w - x)
    height = min(height, canvas_h - y)
    return x, y, width, height


def load_frame_folder_entries(directory):
    """Read frame images and their saved metadata in playback order.

    ``frames.jsonl`` is the authoritative frame timeline.  When manual
    annotations exist, only annotated images are played, but their original
    timestamps and source metadata are preserved instead of being replaced by
    a synthetic constant-FPS grid.
    """
    directory = Path(directory)
    session = {}
    session_file = directory / "session.json"
    if session_file.is_file():
        try:
            value = json.loads(session_file.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                session = value
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    indexed = []
    index_file = directory / "frames.jsonl"
    if index_file.is_file():
        with index_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    meta = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = meta.get("file")
                if not name:
                    continue
                path = directory / str(name)
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    indexed.append((path, meta))

    manual = None
    manual_file = directory / "manual_annotations.json"
    if manual_file.is_file():
        try:
            value = json.loads(manual_file.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                manual = value
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    if manual is not None:
        wanted = {
            name for name in manual
            if isinstance(name, str)
            and (directory / name).is_file()
            and (directory / name).suffix.lower() in IMAGE_EXTS
        }
        rows = []
        seen = set()
        for path, meta in indexed:
            if path.name in wanted and path.name not in seen:
                rows.append((path, dict(meta)))
                seen.add(path.name)
        for name in sorted(wanted - seen):
            rows.append((directory / name, {"file": name}))

        if rows:
            first_image = cv2.imread(str(rows[0][0]), cv2.IMREAD_COLOR)
            cropped = (
                first_image is not None
                and first_image.shape[1] == TRACK_FRAME_SIZE[0]
                and first_image.shape[0] == TRACK_FRAME_SIZE[1]
            )
            session_size = (
                _frame_dimensions(session.get("source_size"))
                or _frame_dimensions(session.get("record_size"))
                or (TRACK_FRAME_SIZE if cropped else DEFAULT_CLIENT_SIZE)
            )
            declared_roi = session.get("source_roi")
            metas = []
            for path, source_meta in rows:
                meta = dict(source_meta)
                name = path.name
                meta["file"] = name
                meta_size = (_frame_dimensions(meta.get("source_size"))
                             or session_size)
                meta_roi = (_frame_roi(meta.get("source_roi"), meta_size)
                            or _frame_roi(declared_roi, meta_size)
                            or ((308, 116, 750, 500) if cropped
                                else (0, 0, meta_size[0], meta_size[1])))
                point = manual.get(name) or {}
                try:
                    x, y = float(point["x"]), float(point["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                client_x = x + meta_roi[0] if cropped else x
                client_y = y + meta_roi[1] if cropped else y
                meta.update({
                    "manual_gt": {"x": x, "y": y},
                    "manual_gt_client": [client_x, client_y],
                    "source_size": [int(meta_size[0]), int(meta_size[1])],
                    "source_roi": [int(value) for value in meta_roi],
                    "frame_kind": "manual_crop" if cropped else "manual_full",
                })
                metas.append((path, meta))
            if metas:
                return metas, session
        return [], session

    if indexed:
        return indexed, session

    images = sorted(
        (p for p in directory.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.casefold(),
    )
    return [(p, {}) for p in images], session


def build_frame_timeline(metas, fallback_fps):
    """Derive frame start times and effective FPS from saved frame metadata."""
    fallback = min(240.0, max(1.0, float(fallback_fps or 25.0)))
    times = []
    for index, (_, meta) in enumerate(metas):
        value = meta.get("t")
        if value is None:
            value = meta.get("wall_ts")
        try:
            times.append(float(value))
            continue
        except (TypeError, ValueError):
            pass
        if times and meta.get("dt_ms"):
            try:
                times.append(times[-1] + float(meta["dt_ms"]) / 1000.0)
                continue
            except (TypeError, ValueError):
                pass
        if times:
            times.append(times[-1] + 1.0 / fallback)
        else:
            times.append(0.0)

    skipped_gaps = 0
    if times:
        base = times[0]
        times = [max(0.0, value - base) for value in times]
        normal_gaps = [times[i] - times[i - 1]
                       for i in range(1, len(times))
                       if 0 < times[i] - times[i - 1] <= 1.0]
        typical_gap = (statistics.median(normal_gaps) if normal_gaps
                       else 1.0 / fallback)
        max_gap = max(0.25, typical_gap * 3.0)
        for index in range(1, len(times)):
            gap = times[index] - times[index - 1]
            if gap <= 0:
                gap = 0.001
            elif gap > max_gap:
                gap = typical_gap
                skipped_gaps += 1
            times[index] = times[index - 1] + gap
        last_gap = max(0.001, 1.0 / fallback)
        if len(times) >= 2:
            last_gap = max(0.001, times[-1] - times[-2])
        duration = times[-1] + last_gap
    else:
        duration = len(metas) / fallback

    timeline_fps = 0.0
    if len(times) >= 2 and times[-1] > times[0]:
        timeline_fps = (len(times) - 1) / (times[-1] - times[0])
    return times, duration, timeline_fps, skipped_gaps


def _compose_frame_canvas(image, meta, default_size=DEFAULT_CLIENT_SIZE):
    """Place one evidence frame without changing frames that already show the game."""
    if image is None:
        return None
    image_h, image_w = image.shape[:2]
    meta = meta if isinstance(meta, dict) else {}
    declared_size = _frame_dimensions(meta.get("source_size"))

    # 1366x768 取证帧已经是完整游戏画面，不能再按旧版 750x500 ROI 缩放。
    if ((image_w, image_h) == DEFAULT_CLIENT_SIZE
            or ((image_w, image_h) != TRACK_FRAME_SIZE
                and declared_size is not None
                and (image_w, image_h) == declared_size)):
        return image.copy()

    canvas_size = declared_size or _frame_dimensions(default_size)
    if canvas_size is None:
        canvas_size = DEFAULT_CLIENT_SIZE
    canvas_w, canvas_h = canvas_size
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    image_size = (image_w, image_h)
    roi = _frame_roi(meta.get("source_roi"), canvas_size)

    if image_size == TRACK_FRAME_SIZE:
        if roi is None:
            ref_w, ref_h = DEFAULT_CLIENT_SIZE
            scale_x, scale_y = canvas_w / ref_w, canvas_h / ref_h
            fallback_x, fallback_y, fallback_w, fallback_h = TRACK_FRAME_FALLBACK_ROI
            roi = _frame_roi([
                round(fallback_x * scale_x),
                round(fallback_y * scale_y),
                round(fallback_w * scale_x),
                round(fallback_h * scale_y),
            ], canvas_size)
    elif roi is None:
        roi = (0, 0, min(image_w, canvas_w), min(image_h, canvas_h))

    if roi is None:
        return canvas
    x, y, target_w, target_h = roi
    if (target_w, target_h) != image_size:
        patch = cv2.resize(image, (target_w, target_h),
                           interpolation=cv2.INTER_LINEAR)
    else:
        patch = image
    canvas[y:y + target_h, x:x + target_w] = patch
    return canvas


def preload_frame_canvases(metas, frame_size):
    """Decode and compose every recorded frame once before playback starts."""
    canvases = []
    for path, meta in metas:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        canvases.append(
            _compose_frame_canvas(image, meta, frame_size)
            if image is not None else None
        )
    return canvases


DET_COLORS = (
    (60, 220, 60, 255), (60, 140, 255, 255), (255, 180, 40, 255),
    (220, 80, 220, 255), (40, 220, 220, 255), (255, 100, 100, 255),
    (160, 160, 255, 255), (180, 255, 120, 255),
)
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
    print("用法: python tools/input_simulator.py [服务地址] [视频/取证文件夹...]")
    print("启动后默认黑屏。可拖入取证文件夹、视频或 YOLO .pt 权重。")
    print("拖入 .pt 就用它标注当前画面（模型原始输出）；也可传 --weights 路径。")
    print("按键: 空格 暂停/继续，左右 单帧，上下 速度，O 选择文件。")
    print("参数: --fps N 固定播放帧率；--size WxH 客户区尺寸；--native-size 按视频原始尺寸。")
    print("      --status-file PATH 每帧写入当前帧号和人工真值，供真机验收读取。")
    print("      --ack-file PATH 外部抓帧确认后才播放下一帧，避免验收漏帧。")
    print("      --preload 播放前把全部帧解码并组合到内存，避免播放时读盘卡顿。")
    print("      --offline 不向 WebUI 注册输入测试窗口。")
    print("      --start-paused --step-file PATH 由外部脚本逐帧驱动，用于真机验收。")


def _parse_args(argv):
    base_url = BASE_URL
    explicit = []
    directories = []
    fps = 0.0
    window_size = DEFAULT_CLIENT_SIZE
    native_size = False
    weights = None
    status_file = None
    ack_file = None
    preload = False
    offline = False
    start_paused = False
    step_file = None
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
        if arg in ("--weights", "-w") and i + 1 < len(argv):
            weights = Path(argv[i + 1]).expanduser()
            i += 2
            continue
        if arg == "--status-file" and i + 1 < len(argv):
            status_file = Path(argv[i + 1]).expanduser()
            i += 2
            continue
        if arg == "--ack-file" and i + 1 < len(argv):
            ack_file = Path(argv[i + 1]).expanduser()
            i += 2
            continue
        if arg == "--offline":
            offline = True
            i += 1
            continue
        if arg == "--preload":
            preload = True
            i += 1
            continue
        if arg == "--start-paused":
            start_paused = True
            i += 1
            continue
        if arg == "--step-file" and i + 1 < len(argv):
            step_file = Path(argv[i + 1]).expanduser()
            i += 2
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
    return (base_url.rstrip("/"), explicit, directories, fps, window_size,
            native_size, weights, status_file, ack_file, preload, offline,
            start_paused, step_file)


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
        folders = (
            root,
            root / ".tmp" / "videos",
            root / ".tmp" / "sim_videos",
        )
        for folder in folders:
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
        windows_dir = os.environ.get("WINDIR")
        if windows_dir:
            for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
                candidate = Path(windows_dir) / "Fonts" / name
                if candidate.is_file():
                    font = ImageFont.truetype(str(candidate), size)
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
                 window_size=DEFAULT_CLIENT_SIZE, native_size=False,
                 weights=None, status_file=None, ack_file=None, offline=False,
                 start_paused=False, step_file=None, preload=False):
        self.root = root
        self.base_url = base_url
        self.cap = None
        self.fps = 30.0
        self.fps_override = max(0.0, float(fps_override or 0.0))
        self.window_size = tuple(int(v) for v in window_size)
        self.native_size = bool(native_size)
        self.frame_size = self.window_size
        self.next_tick = time.perf_counter()
        self.photo = None
        self.sized_once = False
        self.source_kind = None
        self.source_path = None
        self.frame_paths = []
        self.frame_metas = []
        self.frame_index = 0
        self.current_frame = None
        self.current_meta = None
        self.paused = False
        self.speed = 1.0
        self.frame_times = []
        self.frame_duration = 0.0
        self.drawn_frame_index = -1
        self.drawn_cycle = 0
        self.play_start = time.perf_counter()
        self.play_pos = 0.0
        self.timeline_mode = False

        self.mouse_point = None
        self.mouse_source = (1366, 768)
        self.mask_polygons = []
        self.mask_labels = []
        self.det_model = None
        self.det_names = {}
        self.det_boxes = []
        self.det_polys = []
        self.det_busy = False
        self.det_loading = False
        self.det_error = ""
        self.det_weights = None
        self.status_file = Path(status_file).expanduser() if status_file else None
        self.ack_file = Path(ack_file).expanduser() if ack_file else None
        self.preload = bool(preload)
        self.preloaded_frames = []
        self.playback_cycles = 0
        self.offline = bool(offline)
        self.start_paused = bool(start_paused)
        self.step_file = Path(step_file).expanduser() if step_file else None
        self._last_step_token = None
        self._paused_draw_at = 0.0
        self.paused = self.start_paused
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

        if DND_FILES is not None:
            self.view.drop_target_register(DND_FILES)
            self.view.dnd_bind("<<Drop>>", self._on_drop)
        root.bind_all("<KeyPress>", self._key_down)
        root.bind_all("<KeyRelease>", self._key_up)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._save_pid()

        if videos:
            self.load_paths([Path(path) for path in videos])
        else:
            self._set_client_size(*self.frame_size)
        if weights is not None:
            self._load_weights(weights)
        root.after(50, self._tick)
        if not self.offline:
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

    def _clear_media(self):
        self._release_cap()
        self.source_kind = None
        self.source_path = None
        self.frame_paths = []
        self.frame_metas = []
        self.frame_index = 0
        self.playback_cycles = 0
        self.current_frame = None
        self.current_meta = None
        self.paused = False
        self.mask_polygons = []
        self.mask_labels = []
        self.det_boxes = []
        self.det_polys = []
        self.frame_times = []
        self.frame_duration = 0.0
        self.drawn_frame_index = -1
        self.drawn_cycle = 0
        self.play_pos = 0.0
        self.timeline_mode = False
        self.preloaded_frames = []

    def _on_drop(self, event):
        try:
            raw = getattr(event, "data", "") or ""
            parts = re.findall(r'\{([^}]*)\}|"([^"]*)"|(\S+)', raw)
            paths = [Path((a or b or c)).expanduser() for a, b, c in parts]
            weights = [p for p in paths if p.suffix.lower() in WEIGHT_EXTS]
            if weights:
                self.root.after(0, lambda path=weights[-1]: self._load_weights(path))
                return
            self.root.after(0, lambda paths=paths: self.load_paths(paths))
        except Exception as error:  # noqa: BLE001
            print("[sim] 拖放解析失败: " + str(error), flush=True)

    def _load_weights(self, path):
        path = Path(path).expanduser()
        if not path.is_file():
            print("[sim] 权重文件不存在: " + str(path), flush=True)
            return
        self.det_weights = path
        self.det_loading = True
        self.det_error = ""
        self.det_boxes = []
        self.det_polys = []
        print("[sim] 加载权重: " + str(path), flush=True)

        def work():
            from ultralytics import YOLO
            model = YOLO(str(path))
            # 先跑一张空图，把首帧编译的耗时放在加载阶段，别卡住播放。
            model.predict(np.zeros((DET_IMGSZ, DET_IMGSZ, 3), np.uint8),
                          imgsz=DET_IMGSZ, conf=DET_CONF,
                          device=DET_DEVICE, verbose=False)
            return model

        def done(model, error):
            self.det_loading = False
            if error:
                self.det_error = f"{type(error).__name__}: {error}"
                self.det_model = None
                print("[sim] 权重加载失败: " + self.det_error, flush=True)
                return
            self.det_model = model
            self.det_names = dict(getattr(model, "names", {}) or {})
            print("[sim] 权重就绪，开始标注: " + path.name, flush=True)

        self._run_async(work, done)

    def _queue_detect(self, frame):
        if self.det_model is None or self.det_busy or frame is None:
            return
        if self.paused and (self.det_boxes or self.det_polys):
            return
        self.det_busy = True
        sample = frame.copy()
        height, width = sample.shape[:2]

        def work():
            result = self.det_model.predict(
                sample, imgsz=DET_IMGSZ, conf=DET_CONF,
                device=DET_DEVICE, verbose=False)[0]
            boxes = []
            for box in (getattr(result, "boxes", None) or []):
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2,
                              float(box.conf[0]), int(box.cls[0])))
            polygons = []
            masks = getattr(result, "masks", None)
            if masks is not None and len(masks):
                for polygon in masks.xyn:
                    points = [(float(p[0]) * width, float(p[1]) * height)
                              for p in polygon]
                    if len(points) >= 3:
                        polygons.append(points)
            return boxes, polygons, dict(getattr(result, "names", {}) or {})

        def done(payload, error):
            self.det_busy = False
            if error:
                self.det_error = f"{type(error).__name__}: {error}"
                self.det_boxes, self.det_polys = [], []
                print("[sim] 权重推理失败: " + self.det_error, flush=True)
                return
            boxes, polygons, names = payload
            self.det_boxes, self.det_polys = boxes, polygons
            if names:
                self.det_names = names

        self._run_async(work, done)

    def load_paths(self, paths):
        for path in paths:
            path = Path(path).expanduser()
            if path.is_dir() and self._load_frame_folder(path):
                return True
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                return self._load_video(path)
        print("[sim] 拖入的内容不是取证文件夹或支持的视频", flush=True)
        return False

    def _load_video(self, path):
        self._clear_media()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return False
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
            width, height = self.window_size
        target_size = (width, height) if self.native_size else self.window_size
        self.cap = cap
        self.fps = float(fps)
        self.source_kind = "video"
        self.source_path = str(path)
        self.next_tick = time.perf_counter()
        self._set_client_size(*target_size)
        print("[sim] 播放视频: " + str(path) + " (" + str(width) + "x" + str(height)
              + " -> " + str(target_size[0]) + "x" + str(target_size[1])
              + ", " + format(fps, ".1f") + "fps)", flush=True)
        return True

    def _load_frame_folder(self, directory):
        metas, session = load_frame_folder_entries(directory)
        if not metas:
            return False

        first_meta = metas[0][1]
        fallback_fps = float(
            first_meta.get("fps")
            or session.get("record_fps")
            or session.get("avg_record_fps")
            or 25.0
        )
        fps = self.fps_override or fallback_fps
        fps = min(240.0, max(1.0, fps))
        times, timeline_duration, timeline_fps, skipped_gaps = (
            build_frame_timeline(metas, fallback_fps)
        )

        self._clear_media()
        self.frame_times = times
        self.frame_duration = timeline_duration
        self.source_kind = "frames"
        self.source_path = str(directory)
        self.frame_paths = [p for p, _ in metas]
        self.frame_metas = [m for _, m in metas]
        self.frame_index = 0
        self.fps = float(fps if self.fps_override else (timeline_fps or fps))
        self.timeline_mode = not bool(self.fps_override)
        self.next_tick = time.perf_counter()
        self.play_start = time.perf_counter()
        self.play_pos = 0.0
        self._set_client_size(*self.frame_size)
        if self.preload:
            self.preloaded_frames = preload_frame_canvases(
                metas, self.frame_size)
        self._load_frame_at(0)
        self.paused = self.start_paused
        self._write_status()
        gap_note = "，跳过 " + str(skipped_gaps) + " 处时间空洞" if skipped_gaps else ""
        print("[sim] 播放取证文件夹: " + str(directory) + " ("
              + str(len(self.frame_paths)) + " 帧, " + format(self.fps, ".1f") + "fps"
              + gap_note + ")",
              flush=True)
        return True

    def _load_frame_at(self, index):
        if not self.frame_paths:
            self.current_frame = None
            self.current_meta = None
            self._write_status()
            return
        total = len(self.frame_paths)
        new_index = int(index) % total
        if total > 1 and self.frame_index == total - 1 and new_index == 0:
            self.playback_cycles += 1
        self.frame_index = new_index
        self.drawn_frame_index = -1
        path = self.frame_paths[self.frame_index]
        meta = self.frame_metas[self.frame_index]
        if (self.preloaded_frames
                and self.frame_index < len(self.preloaded_frames)):
            self.current_frame = self.preloaded_frames[self.frame_index]
            self.current_meta = meta
            self._write_status()
            return
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self.current_frame = None
            self.current_meta = meta
            self._write_status()
            return
        self.current_frame = _compose_frame_canvas(
            image, meta, self.frame_size)
        self.current_meta = meta
        self._write_status()

    def _write_status(self):
        if self.status_file is None:
            return
        meta = self.current_meta if isinstance(self.current_meta, dict) else {}
        frame_file = ""
        if self.frame_paths and self.frame_index < len(self.frame_paths):
            frame_file = self.frame_paths[self.frame_index].name
        payload = {
            "schema": "maplestoryfarm.simulator-status/1",
            "pid": os.getpid(),
            "source_kind": self.source_kind,
            "source_path": self.source_path,
            "frame_index": int(self.frame_index),
            "frame_file": frame_file,
            "frame_total": len(self.frame_paths),
            "cycle": int(self.playback_cycles),
            "drawn_frame_index": int(self.drawn_frame_index),
            "drawn_cycle": int(self.drawn_cycle),
            "fps": float(self.fps),
            "paused": bool(self.paused),
            "frame_size": [int(self.frame_size[0]), int(self.frame_size[1])],
            "manual_gt": meta.get("manual_gt"),
            "manual_gt_client": meta.get("manual_gt_client"),
            "source_size": meta.get("source_size"),
            "source_roi": meta.get("source_roi"),
            "frame_kind": meta.get("frame_kind"),
            "wall": time.time(),
            "mono": time.perf_counter(),
        }
        try:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.status_file.with_name(
                self.status_file.name + "." + str(os.getpid()) + ".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False),
                                 encoding="utf-8")
            replaced = False
            for _ in range(40):
                try:
                    os.replace(temporary, self.status_file)
                    replaced = True
                    break
                except OSError:
                    time.sleep(0.001)
            if not replaced:
                # A validator polling this file can briefly keep the replace
                # target busy on Windows. The status payload is tiny and the
                # reader tolerates partial JSON, so fall back to an in-place
                # write instead of leaving the frame and reader out of sync.
                try:
                    self.status_file.write_text(
                        json.dumps(payload, ensure_ascii=False),
                        encoding="utf-8")
                finally:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
        except OSError:
            pass

    def _tick_timeline(self, now):
        if not self.frame_times:
            return
        pos = (now - self.play_start) * max(0.1, self.speed)
        if pos >= self.frame_duration:
            if (self.ack_file is not None
                    and not self._frame_acknowledged(
                        self.frame_index, self.playback_cycles)):
                return
            self.play_start = now
            self.play_pos = 0.0
            target = 0
            rebase = False
        else:
            self.play_pos = pos
            target = self.frame_index
            while (target + 1 < len(self.frame_times)
                   and self.frame_times[target + 1] <= pos):
                target += 1
            rebase = False
            if self.ack_file is not None and target > self.frame_index:
                if not self._frame_acknowledged(
                        self.frame_index, self.playback_cycles):
                    return
                if target > self.frame_index + 1:
                    target = self.frame_index + 1
                    rebase = True
        if target != self.frame_index:
            self._load_frame_at(target)
            self._draw(self.current_frame)
            if rebase:
                self.play_pos = self.frame_times[target]
                self.play_start = now - self.play_pos / max(
                    0.1, self.speed)

    def _frame_acknowledged(self, index, cycle):
        if self.ack_file is None:
            return True
        try:
            raw = self.ack_file.read_text(
                encoding="ascii", errors="replace").strip()
            ack_cycle, ack_index = raw.split(",", 1)
            return (int(ack_cycle) == int(cycle)
                    and int(ack_index) == int(index))
        except (OSError, ValueError):
            return False

    def _tick(self):
        now = time.perf_counter()
        if (self.source_kind == "frames" and self.timeline_mode
                and not self.paused and self.frame_times):
            self._tick_timeline(now)
            self.root.after(5, self._tick)
            return
        interval = 1.0 / max(1.0, self.fps * max(0.1, self.speed))
        if now < self.next_tick:
            delay = max(1, int((self.next_tick - now) * 1000))
            self.root.after(delay, self._tick)
            return
        if now - self.next_tick > interval * 2:
            self.next_tick = now + interval
        else:
            self.next_tick += interval
        if self.source_kind is None:
            self._draw(None)
            self.root.after(50, self._tick)
            return
        if self.paused:
            changed = self._apply_step_file()
            now_paused = time.monotonic()
            if changed or self._paused_draw_at == 0.0:
                self._draw(self.current_frame)
                self._paused_draw_at = now_paused
            self.root.after(10, self._tick)
            return
        if self.source_kind == "frames":
            self._load_frame_at(self.frame_index + 1)
            self._draw(self.current_frame)
            self.root.after(1, self._tick)
            return
        if self.cap is None or not self.cap.isOpened():
            self._draw(None)
            self.root.after(50, self._tick)
            return
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        self.current_frame = frame if ok else None
        self._draw(frame)
        self.root.after(1, self._tick)

    # ---------- 叠加层 ----------
    def _apply_step_file(self):
        if self.step_file is None or not self.step_file.is_file():
            return False
        try:
            token = self.step_file.read_text(encoding="ascii", errors="replace").strip()
            if not token or token == self._last_step_token:
                return False
        except (OSError, ValueError):
            return False
        if token in ("play", "pause"):
            self._last_step_token = token
            if token == "play":
                self.paused = False
                self.play_start = (time.perf_counter()
                                   - self.play_pos / max(0.1, self.speed))
                self.next_tick = time.perf_counter()
                return True
            if not self.paused:
                if self.timeline_mode and self.frame_times:
                    self.play_pos = min(
                        self.frame_duration,
                        (time.perf_counter() - self.play_start) * self.speed,
                    )
                self.paused = True
                self.next_tick = time.perf_counter()
            return False
        try:
            index = int(token)
        except ValueError:
            return False
        self._last_step_token = token
        self._load_frame_at(index)
        return True

    def _draw(self, frame):
        width, height = self.frame_size
        if frame is None:
            image = Image.new("RGBA", (width, height), (0, 0, 0, 255))
        else:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height),
                                   interpolation=cv2.INTER_LINEAR)
            self._queue_detect(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).convert("RGBA")

        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if frame is None:
            self._draw_hint(draw, width, height)
        self._draw_masks(draw, width, height)
        self._draw_detections(draw, width, height)
        self._draw_buttons(draw, width, height)
        self._draw_mouse(draw, width, height)
        self._draw_status(draw, width, height)
        image = Image.alpha_composite(image, overlay).convert("RGB")
        self.photo = ImageTk.PhotoImage(image)
        self.view.configure(image=self.photo)
        if self.source_kind == "frames" and frame is not None:
            self.drawn_frame_index = int(self.frame_index)
            self.drawn_cycle = int(self.playback_cycles)
        else:
            self.drawn_frame_index = -1
            self.drawn_cycle = int(self.playback_cycles)
        self._write_status()

    def _draw_hint(self, draw, width, height):
        font = _font(max(18, width // 42))
        text = ("拖入取证文件夹或视频开始播放" if DND_FILES is not None
                else "拖放功能未加载，请按 O 选择取证文件夹")
        box = draw.textbbox((0, 0), text, font=font)
        x = (width - (box[2] - box[0])) // 2
        y = (height - (box[3] - box[1])) // 2
        draw.text((x, y), text, font=font, fill=(190, 190, 190, 255))
        sub = ("空格 暂停 · 左右 单帧 · 上下 速度 · O 选择文件"
               if DND_FILES is not None
               else "请重新运行 start.bat 安装拖放依赖，再重新打开模拟器")
        font2 = _font(max(12, width // 80))
        box2 = draw.textbbox((0, 0), sub, font=font2)
        draw.text(((width - (box2[2] - box2[0])) // 2, y + 42), sub,
                  font=font2, fill=(130, 130, 130, 255))
        sub2 = ("拖入 YOLO .pt 权重即可在画面上标注"
                if DND_FILES is not None
                else "O 键可选择视频或取证文件夹")
        draw.text(((width - draw.textlength(sub2, font=font2)) // 2, y + 70),
                  sub2, font=font2, fill=(130, 130, 130, 255))

    def _draw_status(self, draw, width, height):
        if self.source_kind is None and self.det_weights is None:
            return
        if self.source_kind is None:
            label = ""
        elif self.source_kind == "frames":
            total = len(self.frame_paths)
            if self.timeline_mode:
                label = ("取证 " + str(self.frame_index + 1) + "/" + str(total)
                         + "  t=" + format(self.play_pos, ".2f") + "/"
                         + format(self.frame_duration, ".2f") + "s"
                         + "  " + format(self.fps, ".1f") + "fps"
                         + "  " + format(self.speed, ".2f") + "x")
            else:
                label = ("取证 " + str(self.frame_index + 1) + "/" + str(total)
                         + "  " + format(self.fps * self.speed, ".1f") + "fps")
        else:
            label = "视频  " + format(self.fps * self.speed, ".1f") + "fps"
        if self.paused:
            label += "  暂停"
        if self.det_weights is not None:
            if self.det_loading:
                label += "  权重加载中…"
            elif self.det_error:
                label += "  权重报错"
            else:
                label += ("  标注 " + self.det_weights.name + " "
                          + str(len(self.det_boxes)) + "框")
        font = _font(max(11, width // 110))
        pad = 8
        box = draw.textbbox((0, 0), label, font=font)
        x, y = pad, height - pad - (box[3] - box[1])
        draw.rectangle((x - 5, y - 4, x + box[2] + 5, y + box[3] + 4),
                       fill=(0, 0, 0, 170))
        draw.text((x, y), label, font=font, fill=(220, 220, 220, 255))

    def _draw_detections(self, draw, width, height):
        if not self.det_boxes and not self.det_polys:
            return
        for polygon in self.det_polys:
            pts = [(int(round(x)), int(round(y))) for x, y in polygon]
            if len(pts) >= 3:
                draw.line(pts + [pts[0]], fill=(0, 220, 220, 255),
                          width=max(2, min(width, height) // 300))
        font = _font(max(10, width // 110))
        for x1, y1, x2, y2, conf, cls in self.det_boxes:
            color = DET_COLORS[cls % len(DET_COLORS)]
            draw.rectangle((int(x1), int(y1), int(x2), int(y2)),
                           outline=color, width=2)
            name = self.det_names.get(cls, "class" + str(cls))
            label = f"{name} {conf:.2f}"
            box = draw.textbbox((0, 0), label, font=font)
            tw, th = box[2] - box[0], box[3] - box[1]
            tx = min(max(2, int(x1)), max(2, width - tw - 6))
            ty = max(2, int(y1) - th - 6)
            draw.rectangle((tx - 3, ty - 3, tx + tw + 3, ty + th + 3),
                           fill=(0, 0, 0, 180))
            draw.text((tx, ty), label, font=font, fill=color)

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
        radius = max(12, min(width, height) // 40)
        thick = max(3, radius // 5)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     outline=(255, 40, 40, 255), width=thick)
        dot = max(4, radius // 4)
        draw.ellipse((x - dot, y - dot, x + dot, y + dot),
                     fill=(255, 40, 40, 255), outline=(255, 255, 255, 255),
                     width=2)
        gap = radius + 5
        arm = max(8, radius // 2)
        draw.line((x - gap - arm, y, x - gap, y), fill=(255, 40, 40, 255),
                  width=thick)
        draw.line((x + gap, y, x + gap + arm, y), fill=(255, 40, 40, 255),
                  width=thick)
        draw.line((x, y - gap - arm, x, y - gap), fill=(255, 40, 40, 255),
                  width=thick)
        draw.line((x, y + gap, x, y + gap + arm), fill=(255, 40, 40, 255),
                  width=thick)
        label = "(" + str(int(round(self.mouse_point[0]))) + ", "
        label += str(int(round(self.mouse_point[1]))) + ")"
        font = _font(max(11, width // 110))
        box = draw.textbbox((0, 0), label, font=font)
        text_w = box[2] - box[0]
        text_h = box[3] - box[1]
        tx = min(max(4, x + radius + 8), width - text_w - 8)
        ty = max(4, y - radius - text_h - 8)
        draw.rectangle((tx - 4, ty - 3, tx + text_w + 4, ty + text_h + 3),
                       fill=(0, 0, 0, 180))
        draw.text((tx, ty), label, font=font, fill=(255, 220, 220, 255))

    def _draw_masks(self, draw, width, height):
        if not self.mask_polygons:
            return
        src_w, src_h = self.mouse_source
        if src_w <= 0 or src_h <= 0:
            return
        sx, sy = width / src_w, height / src_h
        line_w = max(2, min(width, height) // 320)
        for index, poly in enumerate(self.mask_polygons):
            pts = [(int(round(x * sx)), int(round(y * sy))) for x, y in poly]
            if len(pts) < 3:
                continue
            cls = 0
            conf = 0.0
            label = self.mask_labels[index] if index < len(self.mask_labels) else None
            if isinstance(label, (list, tuple)) and len(label) >= 2:
                try:
                    cls, conf = int(label[0]), float(label[1])
                except (TypeError, ValueError):
                    cls, conf = 0, 0.0
            colors = {
                0: ((255, 80, 255, 255), (255, 80, 255, 50)),
                1: ((70, 230, 120, 255), (70, 230, 120, 45)),
                2: ((255, 170, 60, 255), (255, 170, 60, 45)),
            }
            color, fill = colors.get(cls, ((200, 200, 200, 255),
                                           (200, 200, 200, 40)))
            names = {0: "white", 1: "vortex", 2: "bg"}
            draw.polygon(pts, fill=fill)
            draw.line(pts + [pts[0]], fill=color, width=line_w, joint="curve")
            x, y = pts[0]
            tag = names.get(cls, "class" + str(cls)) + " " + format(conf, ".2f")
            font = _font(max(10, width // 130))
            box = draw.textbbox((0, 0), tag, font=font)
            draw.rectangle((x, max(0, y - box[3] - 6),
                            x + box[2] + 6, max(0, y - box[1] - 6)),
                           fill=(0, 0, 0, 170))
            draw.text((x + 3, max(0, y - box[3] - 3)), tag, font=font,
                      fill=(235, 255, 235, 255))

    # ---------- 按键 ----------
    def _key_down(self, event):
        if event.keysym == "space":
            if self.source_kind == "frames" and self.timeline_mode:
                if not self.paused:
                    self.play_pos = min(
                        self.frame_duration,
                        (time.perf_counter() - self.play_start) * self.speed,
                    )
                else:
                    self.play_start = (time.perf_counter()
                                       - self.play_pos / max(0.1, self.speed))
            self.paused = not self.paused
            self.next_tick = time.perf_counter()
            return "break"
        if event.keysym == "Left":
            self.paused = True
            if self.source_kind == "frames":
                self._load_frame_at(self.frame_index - 1)
                if self.timeline_mode and self.frame_times:
                    self.play_pos = self.frame_times[self.frame_index]
                    self.play_start = (time.perf_counter()
                                       - self.play_pos / max(0.1, self.speed))
            elif self.source_kind == "video" and self.cap is not None:
                pos = max(0.0, self.cap.get(cv2.CAP_PROP_POS_MSEC) - 1000.0 / 30.0)
                self.cap.set(cv2.CAP_PROP_POS_MSEC, pos)
                ok, frame = self.cap.read()
                self.current_frame = frame if ok else None
            self._draw(self.current_frame)
            return "break"
        if event.keysym == "Right":
            self.paused = True
            if self.source_kind == "frames":
                self._load_frame_at(self.frame_index + 1)
                if self.timeline_mode and self.frame_times:
                    self.play_pos = self.frame_times[self.frame_index]
                    self.play_start = (time.perf_counter()
                                       - self.play_pos / max(0.1, self.speed))
            elif self.source_kind == "video" and self.cap is not None:
                ok, frame = self.cap.read()
                self.current_frame = frame if ok else None
            self._draw(self.current_frame)
            return "break"
        if event.keysym == "Up":
            self.speed = min(4.0, self.speed + 0.25)
            if self.source_kind == "frames" and self.timeline_mode:
                self.play_start = (time.perf_counter()
                                   - self.play_pos / max(0.1, self.speed))
            return "break"
        if event.keysym == "Down":
            self.speed = max(0.25, self.speed - 0.25)
            if self.source_kind == "frames" and self.timeline_mode:
                self.play_start = (time.perf_counter()
                                   - self.play_pos / max(0.1, self.speed))
            return "break"
        if event.keysym in ("o", "O"):
            self._open_picker()
            return "break"
        action = KEYSYM_ACTIONS.get(event.keysym)
        if not action or action in self.active_buttons:
            return
        self.active_buttons.add(action)
        self.buttons.append((LABELS[action], time.monotonic()))

    def _key_up(self, event):
        if event.keysym in ("space", "Left", "Right", "Up", "Down", "o", "O"):
            return
        action = KEYSYM_ACTIONS.get(event.keysym)
        if action:
            self.active_buttons.discard(action)

    def _open_picker(self):
        path = filedialog.askopenfilename(
            title="选择视频或取证目录",
            filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.m4v"),
                       ("所有文件", "*.*")],
        )
        if path:
            self.load_paths([Path(path)])
            return
        directory = filedialog.askdirectory(title="选择取证文件夹")
        if directory:
            self.load_paths([Path(directory)])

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
                self.root.after(0, lambda error=error: done(None, error))
            else:
                self.root.after(0, lambda result=result: done(result, None))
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

    def _update_source_size(self, event):
        width = event.get("width") or self.mouse_source[0]
        height = event.get("height") or self.mouse_source[1]
        if isinstance(width, (int, float)) and width > 0:
            self.mouse_source = (float(width), float(height))

    def _apply_mouse_point(self, event):
        x, y = event.get("x"), event.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            self.mouse_point = (float(x), float(y))
        self._update_source_size(event)

    def _apply_seg_mask(self, event):
        data = event.get("data") or event
        polygons = []
        for poly in data.get("polys") or []:
            pts = []
            for point in poly:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                try:
                    pts.append((float(point[0]), float(point[1])))
                except (TypeError, ValueError):
                    continue
            if len(pts) >= 3:
                polygons.append(pts)
        self.mask_polygons = polygons
        labels = data.get("labels") or []
        self.mask_labels = labels if isinstance(labels, list) else []
        self._update_source_size(event)

    def _poll_events(self):
        if not self.connected:
            return
        cursor = self.event_cursor

        def complete(result, error):
            if error:
                self._disconnect()
                return
            for event in result.get("events", []):
                kind = (event.get("data") or {}).get("kind") or event.get("kind") or "point"
                if kind == "seg-mask":
                    self._apply_seg_mask(event)
                else:
                    self._apply_mouse_point(event)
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
    (base_url, explicit, directories, fps, window_size, native_size,
     weights, status_file, ack_file, preload, offline,
     start_paused, step_file) = _parse_args(sys.argv[1:])
    initial = []
    for path in list(explicit) + list(directories):
        if path.exists():
            initial.append(path)
        else:
            print("[sim] 忽略不存在的路径: " + str(path), flush=True)
    if not initial:
        print("[sim] 默认黑屏。把取证文件夹或视频拖进窗口即可。", flush=True)
    root = TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    VideoSimulator(root, base_url, initial, fps, window_size, native_size,
                   weights=weights, status_file=status_file, ack_file=ack_file,
                   offline=offline,
                   start_paused=start_paused, step_file=step_file,
                   preload=preload)
    root.mainloop()


if __name__ == "__main__":
    main()
