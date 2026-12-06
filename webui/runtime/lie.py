# -*- coding: utf-8 -*-
"""测谎仪自动接管：全屏找 start.png -> 自动跑 best_ft3.pt + 鼠标跟随。

只在「测谎开始画面」出现时接管鼠标，平时不碰画面、不发按键。识别模板就是
lie_detector_assets/start.png 这一张，其它素材图不参与。追踪复用
lie_detector/track_core.py 的 YoloTracker（白团/漩涡匀速跟踪），鼠标用 150Hz
临界阻尼弹簧平滑跟随目标。
"""
import ctypes
import ctypes.wintypes
import importlib.util
import json
import os
import threading
import time
from collections import deque

import cv2
import mss
import numpy as np

from capture import screen, window
from infra import jsonstore
from infra import paths as apppaths
from runtime import botrun
from vision import detector


ROOT = apppaths.RES_DIR.parent
WEIGHTS = ROOT / "lie_detector" / "best_ft3.pt"
TRACK_CORE = ROOT / "lie_detector" / "track_core.py"
TEMPLATE = ROOT / "lie_detector_assets" / "start.png"
LOG_FILE = apppaths.DATA_DIR / "lie.log"
CONF_FILE = apppaths.data_file("lieconf.json")

DET_THRESH = 0.82
DET_SCALES = (0.65, 0.80, 1.00, 1.25, 1.50, 1.75)
WATCH_INTERVAL = 0.30
CONFIRM_HITS = 2
COOLDOWN_S = 6.0
TRACK_W, TRACK_H = 750, 500
TRACK_IMGSZ = 640
TRACK_CONF = 0.10
TRACK_FPS = 60.0
AUTO_STOP_LOST_S = 6.0
VK_F12 = 0x7B
DEBUG_DIR = apppaths.DATA_DIR / "lie_debug"
DEBUG_FRAMES = 30


def _load_cfg():
    try:
        raw = json.loads(CONF_FILE.read_text("utf-8"))
    except Exception:
        raw = {}
    return {"auto": bool(raw.get("auto", True)),
            "pause_detect": bool(raw.get("pause_detect", True))}


_state_lock = threading.Lock()
_state = {
    "auto": False,
    "pause_detect": True,
    "running": False,
    "stage": "idle",
    "error": "",
    "last_score": 0.0,
    "last_box": None,
    "last_seen": None,
    "last_start": None,
    "last_stop": None,
    "cooldown_until": 0.0,
    "fps": 0.0,
    "pos": None,
    "tracker_state": "",
    "roi": None,
    "bot_was_on": False,
    "detector_was_on": False,
}
_state.update(_load_cfg())

_log_lock = threading.Lock()
_log_lines = deque(maxlen=80)
_watch_thread = None
_track_thread = None
_stop_track = threading.Event()
_start_lock = threading.Lock()
_model = None
_model_lock = threading.Lock()
_tpl = None
_debug_frames = deque(maxlen=DEBUG_FRAMES)


def _log(msg):
    line = "[" + time.strftime("%Y-%m-%d %H:%M:%S") + "] " + str(msg)
    with _log_lock:
        _log_lines.append(line)
        try:
            if LOG_FILE.exists() and LOG_FILE.stat().st_size > 1_000_000:
                LOG_FILE.replace(LOG_FILE.with_suffix(".old.log"))
            with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as f:
                f.write(line + "\n")
        except Exception:
            pass
    try:
        print("[lie] " + str(msg), flush=True)
    except Exception:
        pass


def recent_log():
    with _log_lock:
        return list(_log_lines)


def clear_log():
    with _log_lock:
        _log_lines.clear()
    try:
        LOG_FILE.write_text("", encoding="utf-8")
    except Exception:
        pass


def _dump_debug_frames(reason):
    """失败/丢失时把最近几帧图和当前帧一起落盘，方便定位是哪一帧开始出问题。"""
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        out = DEBUG_DIR / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        with _log_lock:
            frames = list(_debug_frames)
        for i, frame in enumerate(frames, 1):
            cv2.imwrite(str(out / f"frame-{i:03d}.jpg"), frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        _log(f"{reason}：已保存最近 {len(frames)} 帧取证图 -> {out}")
    except Exception as e:
        _log(f"取证图保存失败：{type(e).__name__}: {e}")


def save_cfg():
    try:
        jsonstore.write_json(CONF_FILE, {
            "auto": _state["auto"],
            "pause_detect": _state["pause_detect"]}, indent=None)
    except Exception:
        pass


def set_config(patch):
    with _state_lock:
        for key in ("auto", "pause_detect"):
            if key in patch:
                _state[key] = bool(patch[key])
        auto, pause = _state["auto"], _state["pause_detect"]
    save_cfg()
    _log("配置更新 auto=" + str(auto) + " pause_detect=" + str(pause))
    return status()


def status():
    with _state_lock:
        d = {k: v for k, v in _state.items()
             if k not in ("bot_was_on", "detector_was_on")}
    d["log"] = recent_log()
    d["log_file"] = str(LOG_FILE)
    d["weights_ok"] = WEIGHTS.exists()
    d["template_ok"] = TEMPLATE.exists()
    return d


def _load_template():
    global _tpl
    if _tpl is None:
        img = cv2.imread(str(TEMPLATE), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError("读不到模板 " + str(TEMPLATE))
        _tpl = img
    return _tpl


def _match_start(frame):
    tpl = _load_template()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    th, tw = tpl.shape[:2]
    best_score, best_box = 0.0, None
    for scale in DET_SCALES:
        w, h = int(tw * scale), int(th * scale)
        if w < 16 or h < 16 or w > gray.shape[1] or h > gray.shape[0]:
            continue
        resized = cv2.resize(tpl, (w, h),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        res = cv2.matchTemplate(gray, resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best_score:
            best_score, best_box = score, [loc[0], loc[1], w, h]
    return best_score, best_box


def _key_pressed(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class _SmoothMouse:
    def __init__(self, ox, oy, sx, sy, hz=150.0, tau=0.07):
        self.ox, self.oy = ox, oy
        self.sx, self.sy = sx, sy
        self.dt = 1.0 / hz
        c = 2.0 / tau
        self.k = (c / 2.0) ** 2
        self.c = c
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        self.x = (pt.x - ox) / max(sx, 1e-6)
        self.y = (pt.y - oy) / max(sy, 1e-6)
        self.vx = self.vy = 0.0
        self.tx, self.ty = self.x, self.y
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lie-mouse")
        self._thread.start()

    def set_target(self, x, y):
        self.tx, self.ty = float(x), float(y)

    def _loop(self):
        while not self._stop.is_set():
            ax = self.k * (self.tx - self.x) - self.c * self.vx
            ay = self.k * (self.ty - self.y) - self.c * self.vy
            self.vx += ax * self.dt
            self.vy += ay * self.dt
            self.x += self.vx * self.dt
            self.y += self.vy * self.dt
            ctypes.windll.user32.SetCursorPos(
                int(round(self.ox + self.x * self.sx)),
                int(round(self.oy + self.y * self.sy)))
            self._stop.wait(self.dt)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=0.5)


def _abs_box_from_client(box, frame_shape):
    hwnd = window.find_window()
    if not hwnd:
        return None
    region = window.client_region(hwnd)
    if not region:
        return None
    h, w = frame_shape[:2]
    if not w or not h:
        return None
    sx, sy = region["width"] / w, region["height"] / h
    x, y, bw, bh = box
    return [region["left"] + x * sx, region["top"] + y * sy, bw * sx, bh * sy]


def _roi_from_abs_box(abs_box, mon):
    x, y, bw, bh = abs_box
    cx, cy = x + bw / 2, y + bh / 2
    w = min(TRACK_W, mon["width"])
    h = min(TRACK_H, mon["height"])
    left = max(mon["left"], min(int(round(cx - w / 2)), mon["left"] + mon["width"] - w))
    top = max(mon["top"], min(int(round(cy - h / 2)), mon["top"] + mon["height"] - h))
    return {"left": left, "top": top, "width": int(w), "height": int(h)}


def _load_track_core():
    spec = importlib.util.spec_from_file_location("lie_track_core", str(TRACK_CORE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_model():
    global _model
    with _model_lock:
        if _model is None:
            if not WEIGHTS.exists():
                raise RuntimeError("权重不存在 " + str(WEIGHTS))
            from ultralytics import YOLO
            _model = YOLO(str(WEIGHTS))
        return _model


def _suspend_bot_and_detector():
    with _state_lock:
        try:
            cfg, _ = botrun.game_bot.snapshot()
        except Exception:
            cfg = {}
        _state["bot_was_on"] = bool(cfg.get("on"))
        if _state["bot_was_on"]:
            botrun.game_bot.set_on(False)
            _log("已暂停挂机（鼠标跟随期间不能按键）")
        _state["detector_was_on"] = bool(detector.det_state["enabled"])
        if _state["pause_detect"] and _state["detector_was_on"]:
            with detector.det_lock:
                detector.det_state["enabled"] = False
                detector.det_state["annotated"] = None
                detector.det_state["base"] = None
                detector.det_state["counts"] = {}
                detector.det_state["lock"] = None
                detector.det_state["lock_box"] = None
                detector.det_state["shown"] = {}
            detector.tracker.reset()
            _log("已暂停怪物识别（给测谎模型让出算力）")


def _restore_detector():
    with _state_lock:
        was = _state["detector_was_on"]
    if was:
        with detector.det_lock:
            detector.det_state["enabled"] = True
            detector.det_state["next_infer"] = 0.0
        _log("已恢复怪物识别")


def _track_loop(abs_box):
    mover = None
    sct = None
    try:
        with _state_lock:
            _state["stage"] = "loading"
        core = _load_track_core()
        model = _load_model()
        _log("测谎模型已加载 " + WEIGHTS.name)
        sct = mss.mss()
        mon = sct.monitors[0]
        roi = (_roi_from_abs_box(abs_box, mon) if abs_box
               else {"left": mon["left"], "top": mon["top"],
                     "width": mon["width"], "height": mon["height"]})
        sx = roi["width"] / TRACK_W
        sy = roi["height"] / TRACK_H
        mover = _SmoothMouse(roi["left"], roi["top"], sx, sy)
        trk = core.YoloTracker(fps=TRACK_FPS)
        with _state_lock:
            _state["stage"] = "tracking"
            _state["roi"] = [roi["left"], roi["top"], roi["width"], roi["height"]]
        _log("鼠标跟随已启动 roi=" + str(roi["left"]) + "," + str(roi["top"]) + " "
             + str(roi["width"]) + "x" + str(roi["height"]) + "（F12 或面板停止）")
        period = 1.0 / TRACK_FPS
        nxt = time.perf_counter()
        prev = nxt
        fps = TRACK_FPS
        t_stat, n_frame, n_det = time.time(), 0, 0
        lost_since = None
        while not _stop_track.is_set():
            if _key_pressed(VK_F12):
                _log("F12 按下，停止测谎")
                break
            now = time.perf_counter()
            if now < nxt:
                _stop_track.wait(min(nxt - now, 0.25))
                continue
            nxt = max(nxt + period, now)
            raw = sct.grab(roi)
            frame = np.asarray(raw)[:, :, :3]
            if frame.shape[1] != TRACK_W or frame.shape[0] != TRACK_H:
                frame = cv2.resize(frame, (TRACK_W, TRACK_H))
            with _log_lock:
                _debug_frames.append(frame.copy())
            res = model.predict(frame, imgsz=TRACK_IMGSZ, conf=TRACK_CONF,
                                verbose=False, device="cpu")[0]
            dets = []
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                dets.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1,
                             float(b.conf[0]), int(b.cls[0])))
            st = trk.update(dets)
            now = time.perf_counter()
            dt = max(1e-3, now - prev)
            prev = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
            trk.fps = fps
            if trk.pos is not None:
                mover.set_target(trk.pos[0], trk.pos[1])
            with _state_lock:
                _state["fps"] = round(fps, 1)
                _state["pos"] = ([round(float(trk.pos[0]), 1),
                                  round(float(trk.pos[1]), 1)]
                                 if trk.pos is not None else None)
                _state["tracker_state"] = st
            n_frame += 1
            n_det += len(dets)
            if time.time() - t_stat >= 2.0:
                _log("跟踪 " + str(st) + " pos=" + str(_state["pos"])
                     + " det=" + format(n_det / max(1, n_frame), ".1f") + "/帧")
                t_stat, n_frame, n_det = time.time(), 0, 0
            if st == "lost":
                if lost_since is None:
                    lost_since = time.time()
                    _dump_debug_frames("目标丢失")
                elif time.time() - lost_since >= AUTO_STOP_LOST_S:
                    _log("目标连续丢失，自动停止")
                    _dump_debug_frames("自动停止前")
                    break
            else:
                lost_since = None
    except Exception as e:
        msg = type(e).__name__ + ": " + str(e)
        _dump_debug_frames("测谎失败")
        with _state_lock:
            _state["error"] = msg
            _state["stage"] = "error"
        _log("测谎失败：" + msg)
    finally:
        if mover:
            mover.stop()
        if sct:
            sct.close()
        with _state_lock:
            _state["running"] = False
            _state["stage"] = "error" if _state["stage"] == "error" else "idle"
            _state["pos"] = None
            _state["fps"] = 0.0
            _state["tracker_state"] = ""
            _state["roi"] = None
            _state["last_stop"] = time.time()
            _state["cooldown_until"] = time.time() + COOLDOWN_S
        _restore_detector()
        _log("测谎已停止（挂机保持关闭，需要时手动重开）")


def start_tracker(reason="手动启动", abs_box=None):
    global _track_thread
    with _start_lock:
        if os.environ.get("MAPLE_HEADLESS") == "1":
            return {"ok": False, "msg": "无头自测不接管鼠标"}
        with _state_lock:
            if _state["running"]:
                return {"ok": False, "msg": "测谎已经在运行"}
            _state["running"] = True
            _state["stage"] = "loading"
            _state["error"] = ""
            _state["last_start"] = time.time()
        _stop_track.clear()
        _log(reason + "：启动测谎 box=" + str(abs_box))
        _suspend_bot_and_detector()
        th = threading.Thread(target=_track_loop, args=(abs_box,),
                              daemon=True, name="lie-track")
        _track_thread = th
        th.start()
        return {"ok": True, "running": True}


def stop_tracker(reason="前端停止"):
    with _state_lock:
        running = _state["running"]
        if running:
            _state["stage"] = "stopping"
    if running:
        _stop_track.set()
        _log(reason + "：请求停止测谎")
    return {"ok": True, "running": running}


def _watch_loop():
    hits = 0
    last_err = ""
    while True:
        try:
            with _state_lock:
                auto, running = _state["auto"], _state["running"]
                stage = "watching" if auto and not running else (
                    "idle" if not running else _state["stage"])
                if stage != _state["stage"]:
                    _state["stage"] = stage
                cool = time.time() < _state["cooldown_until"]
            if not auto or running or cool:
                hits = 0
                time.sleep(WATCH_INTERVAL)
                continue
            if not screen.grabber.window_found:
                time.sleep(WATCH_INTERVAL)
                continue
            frame = screen.grabber.snapshot()
            score, box = _match_start(frame)
            with _state_lock:
                _state["last_score"] = round(float(score), 3)
                _state["last_box"] = box
            if score >= DET_THRESH:
                hits += 1
                _state["last_seen"] = time.time()
                if hits >= CONFIRM_HITS:
                    hits = 0
                    abs_box = _abs_box_from_client(box, frame.shape)
                    _log("检测到测谎开始画面 score=" + format(score, ".3f")
                         + " box=" + str(box))
                    start_tracker("自动触发", abs_box)
            else:
                hits = 0
            if last_err:
                last_err = ""
                with _state_lock:
                    _state["error"] = ""
        except Exception as e:
            msg = type(e).__name__ + ": " + str(e)
            if msg != last_err:
                last_err = msg
                with _state_lock:
                    _state["error"] = msg
                _log("开始画面检测失败：" + msg)
            hits = 0
            time.sleep(1.0)


def start():
    global _watch_thread
    if os.environ.get("MAPLE_HEADLESS") == "1":
        return
    if _watch_thread and _watch_thread.is_alive():
        return
    _watch_thread = threading.Thread(target=_watch_loop, daemon=True, name="lie-watch")
    _watch_thread.start()
