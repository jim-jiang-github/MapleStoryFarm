# -*- coding: utf-8 -*-
"""测谎仪自动接管：进入测谎模式 -> 等白色图形 -> 跟踪 + 鼠标跟随。

start.png 命中就进入测谎模式并立即开始逐帧取证；白色图形出现才是真正开始跟踪、
接管鼠标的时间点。debug 模式检测到开始信号时同样立即开录。目标选择使用
webui/runtime/lie_viterbi.py 的在线 Viterbi 多候选连续轨迹，与 12 个验证视频共用同一套
代价规则；鼠标用 150Hz 拟人响应模型跟随目标。
webui/runtime/lie_track_core.py 的 YoloTracker 只保留旋转和分割掩码辅助元数据。
调试模式和真实模式使用同一条鼠标控制线程；Esc 单向释放鼠标，跟踪和取证继续。
调试模式用同一份权重直接检测高置信 white_shape，作为真正开始条件。
"""
import ctypes
import ctypes.wintypes
import json
import math
import os
import threading
import time
import types
from collections import deque
from pathlib import Path

import cv2
import mss
import numpy as np

from capture import screen, window
from infra import jsonstore
from infra import model_catalog, yolo_compat
from infra import paths as apppaths
from runtime import botrun
from runtime import lie_live_fusion
from runtime import lie_reticle
from runtime import priority
from runtime import push_service
from runtime.lie_mouse import HumanMouseController, TargetInterpolator
from runtime.lie_viterbi import START as VITERBI_START
from vision import detector


ROOT = apppaths.RES_DIR.parent
# 测谎模型目录由 model.json 自动发现；运行中不允许切模型，避免跟踪途中换权重。
LIE_MODES = {}
DEFAULT_LIE_MODE = "cpu"
WEIGHTS = Path(apppaths.model_dir("lie_detector/cpu/best.xml"))


def _normalise_lie_mode(value):
    value = str(value or "").strip()
    return value if value in LIE_MODES else DEFAULT_LIE_MODE


def refresh_models(force=False):
    """从测谎模型描述文件重建模式表，并同步当前选中的模型。"""
    global LIE_MODES, DEFAULT_LIE_MODE, WEIGHTS
    entries = model_catalog.discover("lie_detector", refresh=force)
    modes = model_catalog.as_modes(entries)
    for cfg in modes.values():
        if cfg["imgsz"] is None:
            cfg["imgsz"] = 640
    if modes:
        preferred = _state.get("model_mode") if "_state" in globals() else None
        default = model_catalog.default_id(entries, preferred=preferred or "cpu")
        if default not in modes:
            default = next(iter(modes))
        DEFAULT_LIE_MODE = default
    else:
        DEFAULT_LIE_MODE = "cpu"
    LIE_MODES = modes
    if "_state" in globals() and LIE_MODES and _state.get("model_mode") not in LIE_MODES:
        _state["model_mode"] = DEFAULT_LIE_MODE
    if LIE_MODES:
        WEIGHTS = model_catalog.runtime_path(LIE_MODES[DEFAULT_LIE_MODE])
    return LIE_MODES


TRACK_CORE = apppaths.RES_DIR / "runtime" / "lie_track_core.py"
END_TEMPLATE = ROOT / "assets" / "lie_detector" / "end.png"
TEMPLATE = ROOT / "assets" / "lie_detector" / "start.png"
FAIL_TEMPLATE = ROOT / "assets" / "lie_detector" / "die_failed.png"
ALARM_FILE = ROOT / "assets" / "lie_detector" / "alarm.wav"
LOG_FILE = apppaths.lie_log_file()
CONF_FILE = apppaths.data_file("lieconf.json")
# 成功/失败次数按角色保存：换账号后看到的是自己的计数。
STATS_FILE = apppaths.data_file("liestats.json")

DET_THRESH = 0.82
DET_SCALES = (0.65, 0.80, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00)
SHAPE_START_CONF = 0.35           # white_shape 逐帧置信度会大幅波动；低阈值配合连续确认避免漏掉开始
SHAPE_CONFIRM_HITS = 2            # 低阈值下要求连续两帧命中，避免单帧误检
LIVE_DET_CONF = 0.005            # 实时多候选推理与验证视频保持一致
# 640 alone keeps inference under the 15-21 fps frame interval. The 960
# pass adds ~40 ms per frame and caused real-hardware cursor lag; its
# standalone detection recall is also worse on hard sessions.
LIVE_MULTI_SCALES = ()
LIVE_STREAM_PARAMS = {
    "beam": 80,
    "alpha": 0.65,
    "gain": 0.20,
    "beta": 0.85,
    "gate": 70.0,
    "maxjump": 60.0,
    "limit": 24,
    "dedup": 10.0,
    "min_conf": 0.005,
    "wc": 2.0,
    "wp": 0.005,
    "ws": 0.02,
    "wv": 0.05,
    "wbg": 8.0,
    "bg_sigma": 10.0,
    "bg_thr": 0.5,
    "cluster_radius": 16.0,
    "regap": 0.92,
    "quant": 8.0,
    "coast": 1.6,
    "cross": 0.7,
    "w_jump": 0.0075,
    "jump_conf_bg_cap": 6.0,
    "jump_conf_bg_thr": 0.4,
    "jump_conf_bg_min": 60.0,
    # Reject weak detections that would teleport the committed trajectory.
    "low_conf_thr": 0.08,
    "low_conf_radius": 35.0,
    "low_conf_move": 35.0,
    "jump_free": 3.0,
    "commit_gate": 100.0,
    "commit_gate_max": 101.0,
    # Confirmed alternate trajectories recover the target after a coasting
    # segment without allowing one-frame false detections to steal the track.
    "tentative_min_hits": 3,
    "tentative_max_misses": 3,
    "tentative_max_age": 14,
    "tentative_gate": 45.0,
    "tentative_sep": 30.0,
    "tentative_conf": 0.005,
    "tentative_min_conf_sum": 0.0,
    "tentative_min_bg": 85.0,
    "tentative_max_mean_resid": 30.0,
    "tentative_bonus": 5.0,
    "tentative_pool": 24,
    "tentative_main_radius": 24.0,
    "tentative_clear_conf": 0.5,
    "tentative_weak_support_conf": 0.15,
    "tentative_unsupported_frames": 5,
    "tentative_unsupported_max": 12,
    "tentative_strong_unsupported_frames": 3,
    "tentative_strong_conf_sum": 2.0,
    "tentative_strong_mean_conf": 0.52,
    "tentative_strong_min_bg": 60.0,
    "tentative_early_conf_sum": 3.5,
    "tentative_early_mean_conf": 0.6,
    "tentative_early_min_bg": 60.0,
    "tentative_early_margin": 0.1,
    "tentative_urgent_conf_sum": 2.5,
    "tentative_urgent_mean_conf": 0.6,
    "tentative_urgent_min_bg": 100.0,
    # Let a fresh, better-scoring state replace a coasting committed track.
    "commit_release_age": 1,
    "commit_release_gap": 1.0,
    "tentative_fast_hits": 2,
    "tentative_fast_conf_sum": 1.0,
    "tentative_fast_mean_conf": 0.55,
    "tentative_fast_min_bg": 30.0,
    "tentative_fast_top_age": 2,
    "tentative_fast_support_conf": 0.6,
    "tentative_fast_support_bg": 20.0,
    "tentative_fast_bg_gap": 15.0,
    "tentative_reset_commit": True,
}
SHAPE_START_AREA_MIN = 2500.0
SHAPE_START_AREA_MAX = 120000.0
START_CLEAR_THRESH = 0.70       # 低于这个分才算开始对话框真的消失
START_WAIT_TIMEOUT_S = 15.0     # 等开始对话框消失的最长时间
SHAPE_WAIT_TIMEOUT_S = 15.0     # 进入测谎模式后等白色图形出现的最长时间
WATCH_INTERVAL = 0.30
CONFIRM_HITS = 2
COOLDOWN_S = 6.0
TRACK_W, TRACK_H = 750, 500           # YOLO/模板跟踪使用的中心裁剪尺寸
RECORD_W, RECORD_H = 1366, 768        # 测谎取证图片保存为完整游戏区域
# 探测窗内部图案区：左上角 (308, 116)，右下角 (1058, 616)，即 750x500。
# 坐标以 1366x768 游戏客户区为基准，其他分辨率按比例缩放。
GAME_LIE_ROI = (308, 116, 1058, 616)
END_MATCH_THRESH = 0.86        # end.png 匹配阈值，低了会把开始对话框认成结束
END_CONFIRM_HITS = 2           # 连续命中这么多次才点确认
END_ORANGE_MIN = 40            # 没有橙色确认按钮就不算结束对话框
END_CONFIRM_RETRY_S = 0.5       # 点确认后隔多久复查弹框是否真的消失
FAIL_MATCH_THRESH = 0.90       # die_failed.png 匹配阈值
FAIL_FULL_MIN_W = 1000         # 整屏失败模板的最小宽度
FAIL_FULL_MIN_H = 600          # 整屏失败模板的最小高度
FAIL_INFO_DIFF_MAX = 8.0       # 有效区域允许的平均像素误差
# 游戏手型光标会随机移动；调试模拟器还会叠加红色准星和白色状态文字。
# 这些亮色小图案不属于失败画面特征，匹配前从帧和模板中一起排除。
FAIL_LIGHT_V_MIN = 150
FAIL_LIGHT_S_MAX = 70
FAIL_RED_S_MIN = 100
FAIL_RED_V_MIN = 100
FAIL_VOLATILE_DILATE = 15
FAIL_MIN_VALID_RATIO = 0.50    # 排除动态图案后至少要保留一半模板像素
FAIL_CONFIRM_HITS = 2          # 连续命中这么多次才判定失败
FAIL_YELLOW_MIN = 80           # 失败图下半部的黄色名字最少像素数
AUTO_STOP_LOST_S = 6.0
VK_ESCAPE = 0x1B
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12          # Alt
VK_LWIN = 0x5B
VK_RWIN = 0x5C
WH_KEYBOARD_LL = 13
HC_ACTION = 0
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_KEYUP = 0x0101
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012
WM_HOTKEY = 0x0312
PM_NOREMOVE = 0x0000
PM_REMOVE = 0x0001
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
RELEASE_HOTKEY_ID = 0x4D53

DEFAULT_RELEASE_HOTKEY = "Ctrl+Alt+F12"
_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Win")
_MODIFIER_VK = {"Ctrl": VK_CONTROL, "Alt": VK_MENU,
                "Shift": VK_SHIFT, "Win": VK_LWIN}
_RELEASE_MODIFIER_ALIASES = {
    "ctrl": "Ctrl", "control": "Ctrl", "alt": "Alt", "shift": "Shift",
    "win": "Win", "meta": "Win", "super": "Win",
}
_RELEASE_KEY_ALIASES = {
    "esc": "Esc", "escape": "Esc",
    "backspace": "Backspace", "tab": "Tab", "enter": "Enter", "space": "Space",
    "insert": "Insert", "delete": "Delete", "home": "Home", "end": "End",
    "pageup": "PageUp", "pgup": "PageUp", "pagedown": "PageDown", "pgdn": "PageDown",
    "up": "Up", "down": "Down", "left": "Left", "right": "Right",
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
    **{chr(code): chr(code) for code in range(ord("A"), ord("Z") + 1)},
    **{str(digit): str(digit) for digit in range(10)},
}
_RELEASE_KEY_VK = {
    "Esc": VK_ESCAPE, "Backspace": 0x08, "Tab": 0x09, "Enter": 0x0D,
    "Shift": VK_SHIFT, "Ctrl": VK_CONTROL, "Alt": VK_MENU,
    "Space": 0x20, "PageUp": 0x21, "PageDown": 0x22, "End": 0x23,
    "Home": 0x24, "Left": 0x25, "Up": 0x26, "Right": 0x27, "Down": 0x28,
    "Insert": 0x2D, "Delete": 0x2E, "Win": VK_LWIN,
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    **{chr(code): ord(chr(code)) for code in range(ord("A"), ord("Z") + 1)},
    **{str(digit): ord(str(digit)) for digit in range(10)},
}


def format_release_hotkey(modifiers, key):
    parts = [name for name in _MODIFIER_ORDER if name in modifiers]
    parts.append(key)
    return "+".join(parts)


def parse_release_hotkey(value):
    raw = str(value or "").strip().replace(" ", "")
    if not raw:
        return None
    modifiers = set()
    key = None
    for part in raw.split("+"):
        if not part:
            return None
        lowered = part.lower()
        if lowered in _RELEASE_MODIFIER_ALIASES:
            modifiers.add(_RELEASE_MODIFIER_ALIASES[lowered])
            continue
        canonical = _RELEASE_KEY_ALIASES.get(lowered)
        if canonical is None or canonical in _RELEASE_MODIFIER_ALIASES.values():
            return None
        if key is not None:
            return None
        key = canonical
    if key is None:
        return None
    return {"modifiers": frozenset(modifiers), "vk": _RELEASE_KEY_VK[key],
            "label": format_release_hotkey(modifiers, key)}


def normalise_release_hotkey(value):
    parsed = parse_release_hotkey(value)
    return parsed["label"] if parsed else DEFAULT_RELEASE_HOTKEY
DEBUG_DIR = apppaths.debug_dir()
DEBUG_JPEG_QUALITY = 92
DEBUG_RECORD_FPS = 25       # 取证保存帧率上限；实际帧率按每帧真实写盘时间统计


def _load_cfg():
    try:
        raw = json.loads(CONF_FILE.read_text("utf-8"))
    except Exception:
        raw = {}
    return {"auto": bool(raw.get("auto", False)),
            "save_frames": bool(raw.get("save_frames", False)),
            "stop_bot_on_fail": bool(raw.get("stop_bot_on_fail", True)),
            "alarm": bool(raw.get("alarm", True)),
            "release_hotkey": normalise_release_hotkey(raw.get("release_hotkey")),
            "model_mode": _normalise_lie_mode(raw.get("model_mode"))}


_stats_lock = threading.Lock()


def _load_stats():
    raw = jsonstore.read_json(STATS_FILE, {}) or {}
    if not isinstance(raw, dict):
        raw = {}
    result = {}
    for key in ("success", "failure"):
        try:
            result[key] = max(0, int(raw.get(key, 0)))
        except (TypeError, ValueError):
            result[key] = 0
    return result


_stats = _load_stats()


def _save_stats():
    try:
        jsonstore.write_json(STATS_FILE, dict(_stats), indent=None)
    except OSError:
        # 计数只是展示数据，写盘失败不能影响测谎主流程。
        pass


def _record_outcome(result):
    """成功/失败各加一；手动停止和中途取消不计入。"""
    if result not in ("success", "failure"):
        return dict(_stats)
    with _stats_lock:
        _stats[result] = _stats.get(result, 0) + 1
        _save_stats()
    return dict(_stats)


def _debug_replay_active():
    """调试回放以图片帧为输入，不能再次生成过程取证帧。"""
    return screen.grabber.debug_frames is not None or screen.grabber.mode == "debug_frames"


def _save_frames_allowed():
    return bool(_state.get("save_frames", False))


_alarm_lock = threading.Lock()
_alarm_stop = threading.Event()
_alarm_beep_thread = None
_alarm_on = False


def _alarm_beep_loop():
    """没有 wav 时的兜底报警，保持循环直到 stop_alarm()。"""
    try:
        import winsound
    except ImportError:
        return
    while not _alarm_stop.wait(0.8):
        try:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            return


def play_alarm():
    """自动检测到测谎后循环播放报警音，直到 stop_alarm()。"""
    global _alarm_beep_thread, _alarm_on
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        _log("报警音未启动：无头模式")
        return
    if not bool(_state.get("alarm", True)):
        _log("报警音未启动：配置 alarm=0")
        return
    try:
        import winsound
    except ImportError:
        _log("报警音未启动：当前环境没有 winsound")
        return
    with _alarm_lock:
        _alarm_stop.clear()
        if ALARM_FILE.is_file():
            try:
                winsound.PlaySound(
                    str(ALARM_FILE),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                _alarm_on = True
                _log("报警音已启动：wav=" + ALARM_FILE.name)
                return
            except Exception as e:
                _log("报警音 wav 启动失败：" + type(e).__name__ + ": " + str(e)
                     + "，改用系统提示音")
        if _alarm_beep_thread is None or not _alarm_beep_thread.is_alive():
            _alarm_beep_thread = threading.Thread(
                target=_alarm_beep_loop, daemon=True, name="lie-alarm-beep"
            )
            _alarm_beep_thread.start()
        _alarm_on = True
        _log("报警音已启动：系统提示音循环")


def stop_alarm():
    """测谎结束、失败或手动停止时调用，停止循环报警。"""
    global _alarm_beep_thread, _alarm_on
    try:
        import winsound
    except ImportError:
        return
    with _alarm_lock:
        was_on = _alarm_on
        _alarm_stop.set()
        try:
            winsound.PlaySound(None, 0)
        except Exception:
            pass
        _alarm_beep_thread = None
        _alarm_on = False
    if was_on:
        _log("报警音已停止")


_state_lock = threading.Lock()
_restore_lock = threading.Lock()
_wait_shape_box = None
_state = {
    "auto": False,
    "save_frames": False,
    "stop_bot_on_fail": True,
    "alarm": True,
    "release_hotkey": DEFAULT_RELEASE_HOTKEY,
    "model_mode": DEFAULT_LIE_MODE,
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
    "roi_frame": None,
    "mouse_control": "inactive",
    "mouse_enabled": False,
    "mouse_actual": None,
    "mouse_target": None,
    "mouse_set_ok": 0,
    "mouse_error": "",
    "bot_was_on": False,
    "auto_supply_was_on": False,
    "pick_was_on": False,
    "detector_was_on": False,
    "forced": False,
    "ui_notices": [],
}
_state.update(_load_cfg())


def _push_ui_notice(text):
    """给 WebUI 推送一次性提示，保留最近几条避免轮询间漏掉。"""
    with _state_lock:
        notices = list(_state.get("ui_notices") or [])
        last_seq = int(notices[-1].get("seq") or 0) if notices else 0
        notices.append({
            "seq": max(time.time_ns(), last_seq + 1),
            "text": str(text),
            "time": time.time(),
        })
        _state["ui_notices"] = notices[-8:]
refresh_models()

_log_lock = threading.Lock()
_log_lines = deque(maxlen=80)
_SESSION_LOG_FILE = None
from infra.worker import Worker

_watch_thread = Worker("lie-watch")
_preload_thread = Worker("lie-preload")
_track_thread = None
_stop_track = threading.Event()
_movers = set()                 # 所有还活着的鼠标跟随线程；停止时必须全部收掉
_movers_lock = threading.Lock()
_mouse_release_lock = threading.Lock()
_mouse_release_requested = False
_escape_watch_thread = None
_escape_watch_stop = threading.Event()
_escape_hook_callback = None
_escape_hook_user32 = None
_escape_event_lock = threading.Lock()
_escape_event_state = {"seq": 0, "time": 0.0, "last_mono": 0.0}
_background_resource_suspend = None
_background_resource_resume = None
_background_resource_state = {
    "suspended": False,
    "resources": [],
    "error": "",
}


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", ctypes.wintypes.DWORD),
        ("scanCode", ctypes.wintypes.DWORD),
        ("flags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


_HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t,
    ctypes.c_int,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
)
_start_lock = threading.Lock()
_model = None
_models = {}
_model_devices = {}
_model_lock = threading.Lock()
_bench_lock = threading.Lock()
_preload_state = {
    "started": False,
    "done": False,
    "ready": False,
    "elapsed_ms": 0.0,
    "error": "",
}


def invalidate_model():
    """Drop cached lie detectors and refresh the active model path after import."""
    global _model, WEIGHTS
    refresh_models(force=True)
    with _model_lock:
        _model = None
        _models.clear()
        _model_devices.clear()
        WEIGHTS = _model_path()
_tpl = None
_start_detector = None           # 由启动层注入；默认走 start.png 模板
_frame_lock = threading.Lock()
# 每一帧先编码成 JPEG 放进内存，测谎结束后一次性批量写盘。
# 热路径里不碰磁盘，避免 imwrite 把 8fps 的跟进拖慢。
_debug_frames = []                 # [bytes, ...] 每帧一张 JPEG
_debug_meta = []                   # 每帧对应的跟踪状态/检测信息
_debug_events = []                 # 丢失、自动停止等关键事件
_last_frame_wall = [0.0]           # 上一帧写盘的 wall clock，用来算真实帧间隔
_debug_session = {"id": "", "start": 0.0, "reason": "", "result": "",
                  "saved_frames": 0}


def _log(msg):
    line = "[" + time.strftime("%Y-%m-%d %H:%M:%S") + "] " + str(msg)
    with _log_lock:
        _log_lines.append(line)
        targets = [Path(LOG_FILE)]
        if _SESSION_LOG_FILE is not None and Path(_SESSION_LOG_FILE) != targets[0]:
            targets.append(Path(_SESSION_LOG_FILE))
        for target in targets:
            try:
                if target == Path(LOG_FILE) and target.exists() \
                        and target.stat().st_size > 1_000_000:
                    target.replace(target.with_suffix(".old.log"))
                with open(target, "a", encoding="utf-8", errors="replace") as f:
                    f.write(line + "\n")
            except Exception:
                pass
    try:
        print("[lie] " + str(msg), flush=True)
    except Exception:
        pass


def active_log_file():
    """当前日志文件：测谎进行中返回本局取证目录里的日志。"""
    with _log_lock:
        return _SESSION_LOG_FILE or LOG_FILE


def _close_session_log():
    global _SESSION_LOG_FILE
    with _log_lock:
        _SESSION_LOG_FILE = None


def recent_log():
    with _log_lock:
        return list(_log_lines)


def clear_log():
    with _log_lock:
        _log_lines.clear()
    try:
        Path(LOG_FILE).write_text("", encoding="utf-8")
    except Exception:
        pass


def _begin_debug_session(reason):
    """一局测谎开始：清空上一局缓冲，并立即建好本局的取证目录。"""
    global _SESSION_LOG_FILE
    save_frames = _save_frames_allowed()
    sid = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    out = DEBUG_DIR / sid
    session_log = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        session_log = out / "lie.log"
        if save_frames:
            (out / "frames.jsonl").write_text("", encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        _log(f"创建取证目录失败：{type(e).__name__}: {e}")
    with _frame_lock:
        _debug_frames.clear()
        _debug_meta.clear()
        _debug_events.clear()
        _last_frame_wall[0] = 0.0
        _debug_session.update(id=sid, start=time.time(),
                              start_reason=str(reason), result="running",
                              dir=str(out) if session_log is not None else "",
                              log_file=str(session_log) if session_log is not None else "",
                              live=True, saved_frames=0,
                              save_frames=save_frames)
    with _log_lock:
        _SESSION_LOG_FILE = session_log


def _set_debug_session_info(**kw):
    with _frame_lock:
        _debug_session.update(kw)


def _debug_event(reason):
    """只把关键事件记进内存，不写盘。"""
    with _frame_lock:
        _debug_events.append({
            "t": round(time.time() - float(_debug_session["start"] or time.time()), 3),
            "event": str(reason),
        })


def _record_frame(frame, meta, raw_frame=None):
    """把一帧编码成 JPEG 实时写盘；旧行为是内存缓存，结束后批量写。

    测谎取证保存完整游戏区域，统一成 1366x768。编码仍放在实时线程里，
    但只处理取证副本，不改变 YOLO 识别使用的中心裁剪。
    """
    if not _save_frames_allowed():
        return
    try:
        out = raw_frame if raw_frame is not None else frame
        ok, enc = cv2.imencode(".jpg", out,
                               [int(cv2.IMWRITE_JPEG_QUALITY), DEBUG_JPEG_QUALITY])
        if not ok:
            return
        with _frame_lock:
            # 实时写盘时 _debug_frames 一直是空的；帧号必须跟 _debug_meta 走，
            # 否则每帧都会覆盖 frame-000001.jpg。
            idx = len(_debug_meta) + 1
            m = dict(meta)
            m["idx"] = idx
            wall = time.time()
            started = float(_debug_session["start"] or wall)
            m["wall_ts"] = round(wall, 6)
            m["t"] = round(wall - started, 4)
            m["t_ms"] = int(round((wall - started) * 1000))
            prev_wall = _last_frame_wall[0]
            dt_ms = round((wall - prev_wall) * 1000, 3) if prev_wall else None
            _last_frame_wall[0] = wall
            if dt_ms is not None and dt_ms > 0:
                m["dt_ms"] = dt_ms
                m["ema_fps"] = m.get("fps")
                m["fps"] = round(1000.0 / dt_ms, 2)
            else:
                m["dt_ms"] = None
            m["file"] = f"frame-{idx:06d}.jpg"
            _debug_meta.append(m)
            live = bool(_debug_session.get("live"))
            out_dir = Path(_debug_session.get("dir") or "")
            data = enc.tobytes()
        if live and out_dir:
            (out_dir / m["file"]).write_bytes(data)
            with (out_dir / "frames.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(m, ensure_ascii=False) + chr(10))
        else:
            with _frame_lock:
                _debug_frames.append(data)
    except Exception:
        # 取证失败绝不能影响追踪/鼠标跟随
        pass


def _flush_debug_session(result, reason):
    """测谎结束后补齐 session.json；帧和 frames.jsonl 已经实时落盘。"""
    try:
        with _frame_lock:
            _debug_session["result"] = str(result)
            frames = list(_debug_frames)
            metas = list(_debug_meta)
            events = list(_debug_events)
            session = dict(_debug_session)
            live = bool(session.get("live"))
            _debug_frames.clear()
            _debug_meta.clear()
            _debug_events.clear()
        if not session.get("save_frames", False):
            return
        if not live and not frames:
            return
        out = DEBUG_DIR / (session["id"] or time.strftime("%Y%m%d-%H%M%S"))
        out.mkdir(parents=True, exist_ok=True)
        if not live:
            for i, data in enumerate(frames, 1):
                (out / f"frame-{i:06d}.jpg").write_bytes(data)
            with (out / "frames.jsonl").open("w", encoding="utf-8") as f:
                for m in metas:
                    item = dict(m)
                    item["file"] = f"frame-{int(item.get('idx', 0)):06d}.jpg"
                    f.write(json.dumps(item, ensure_ascii=False) + chr(10))
        summary = dict(session)
        duration = 0.0
        if metas:
            try:
                first = metas[0].get("t")
                if first is None:
                    first = metas[0].get("wall_ts", 0.0)
                last = metas[-1].get("t")
                if last is None:
                    last = metas[-1].get("wall_ts", 0.0)
                duration = max(0.0, float(last) - float(first))
            except (TypeError, ValueError):
                duration = 0.0
        summary.update(result=str(result), reason=str(reason), frames=len(metas),
                       log_file=str(session.get("log_file") or ""),
                       events=events,
                       duration=round(duration, 3),
                       avg_record_fps=(round((len(metas) - 1) / duration, 2)
                                       if duration > 0 else None))
        if summary.get("avg_record_fps") is not None:
            summary["record_fps"] = summary["avg_record_fps"]
        (out / "session.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + chr(10),
            encoding="utf-8")
        with _frame_lock:
            _debug_session["saved_frames"] = len(metas)
        _log(f"{reason}：本局共 {len(metas)} 帧取证图 -> {out}")
    except Exception as e:
        _log(f"批量保存取证图失败：{type(e).__name__}: {e}")


def save_cfg():
    try:
        jsonstore.write_json(CONF_FILE, {
            "auto": _state["auto"],
            "save_frames": _state["save_frames"],
            "stop_bot_on_fail": _state["stop_bot_on_fail"],
            "alarm": _state["alarm"],
            "release_hotkey": _state["release_hotkey"],
            "model_mode": _state["model_mode"]}, indent=None)
    except Exception:
        pass


def set_config(patch):
    disable_auto = False
    parsed_hotkey = None
    if "release_hotkey" in patch:
        parsed_hotkey = parse_release_hotkey(patch.get("release_hotkey"))
        if parsed_hotkey is None:
            result = status()
            result["error"] = "release hotkey is invalid"
            return result
    if "model_mode" in patch:
        refresh_models()
        requested = _normalise_lie_mode(patch.get("model_mode"))
        if str(patch.get("model_mode") or "").strip() not in LIE_MODES:
            return {**status(), "error": "未知的测谎模型模式"}
        with _state_lock:
            if _state.get("bench_running"):
                return {**status(), "error": "帧率检测进行中，稍后再切换模型"}
            blocked = _state["running"] and requested != _state["model_mode"]
            changed = requested != _state["model_mode"]
        if blocked:
            result = status()
            result["error"] = "测谎运行中不能切换模型"
            return result
        if changed:
            with _model_lock:
                _model = None
                _models.clear()
                _model_devices.clear()
            with _state_lock:
                _state["model_mode"] = requested
    with _state_lock:
        for key in ("auto", "save_frames", "stop_bot_on_fail", "alarm"):
            if key in patch:
                _state[key] = bool(patch[key])
        if parsed_hotkey is not None:
            _state["release_hotkey"] = parsed_hotkey["label"]
        disable_auto = "auto" in patch and not bool(patch["auto"])
        auto = _state["auto"]
        save = _state["save_frames"]
        stop_bot = _state["stop_bot_on_fail"]
        # 用户重新操作测谎开关时，旧失败信息已经没有意义；留着会让
        # 面板显示旧错误，前端也可能把它当成这次请求失败。
        if not _state["running"]:
            _state["error"] = ""
            _state["stage"] = "watching" if auto else "idle"
    save_cfg()
    _log("配置更新 auto=" + str(auto) + " save_frames=" + str(save)
         + " stop_bot_on_fail=" + str(stop_bot)
         + " alarm=" + str(_state["alarm"])
         + " model_mode=" + str(_state["model_mode"]))
    if disable_auto:
        stop_tracker("自动监听已关闭")
    return status()


def status():
    refresh_models()
    with _state_lock:
        d = {k: v for k, v in _state.items()
             if k not in ("bot_was_on", "auto_supply_was_on", "pick_was_on",
                          "detector_was_on")}
    with _frame_lock:
        d["debug_session_id"] = str(_debug_session.get("id") or "")
        d["debug_dir"] = str(_debug_session.get("dir") or "")
        d["debug_frames"] = (len(_debug_meta)
                             if _debug_session.get("live")
                             else int(_debug_session.get("saved_frames") or 0))
        d["debug_live"] = bool(_debug_session.get("live"))
        d["session_log_file"] = str(_debug_session.get("log_file") or "")
    d["save_frames_effective"] = bool(d.get("save_frames"))
    d["log"] = recent_log()
    d["log_file"] = str(LOG_FILE)
    mode = _model_mode()
    active_path = _model_path(mode)
    d["model_mode"] = mode
    d["model_modes"] = [
        {"key": key, "label": cfg["label"], "device": cfg["device"],
         "description": cfg.get("description", ""), "runtime": cfg["runtime"],
         "imgsz": cfg.get("imgsz")}
        for key, cfg in LIE_MODES.items()
    ]
    d["model_path"] = str(active_path)
    d["weights_ok"] = active_path.exists()
    d["weights"] = active_path.name
    d["template_ok"] = TEMPLATE.exists()
    d["preloaded"] = bool(_preload_state["ready"])
    d["preload_started"] = bool(_preload_state["started"])
    d["preload_done"] = bool(_preload_state["done"])
    d["preload_error"] = str(_preload_state["error"] or "")
    d["preload_elapsed_ms"] = float(_preload_state["elapsed_ms"] or 0.0)
    with _state_lock:
        d["background_resources_suspended"] = bool(
            _background_resource_state["suspended"])
        d["background_resources_stopped"] = list(
            _background_resource_state["resources"])
        d["background_resource_error"] = str(
            _background_resource_state["error"] or "")
    with _stats_lock:
        d["stats"] = dict(_stats)
    return d


def preload_status():
    """启动加载页使用的测谎预热状态快照。"""
    return {
        "started": bool(_preload_state["started"]),
        "done": bool(_preload_state["done"]),
        "preloaded": bool(_preload_state["ready"]),
        "elapsed_ms": round(float(_preload_state["elapsed_ms"] or 0.0)),
        "error": str(_preload_state["error"] or ""),
    }


def reload_profile():
    global LOG_FILE, CONF_FILE, DEBUG_DIR, STATS_FILE
    LOG_FILE = apppaths.lie_log_file()
    _close_session_log()
    CONF_FILE = apppaths.data_file("lieconf.json")
    STATS_FILE = apppaths.data_file("liestats.json")
    DEBUG_DIR = apppaths.debug_dir()
    cfg = _load_cfg()
    profile_stats = _load_stats()
    with _stats_lock:
        _stats.clear()
        _stats.update(profile_stats)
    invalidate_model()
    with _state_lock:
        _state.update(cfg)
        _state.update(
            stage="watching" if cfg["auto"] else "idle",
            error="",
            last_score=0.0,
            last_box=None,
            last_seen=None,
            last_start=None,
            last_stop=None,
            cooldown_until=0.0,
            fps=0.0,
            pos=None,
            tracker_state="",
            roi=None,
            roi_frame=None,
            mouse_control="inactive",
            mouse_enabled=False,
            mouse_actual=None,
            mouse_target=None,
            mouse_set_ok=0,
            mouse_error="",
            bot_was_on=False,
            auto_supply_was_on=False,
            pick_was_on=False,
            detector_was_on=False,
        )
    with _log_lock:
        _log_lines.clear()
    with _frame_lock:
        _debug_frames.clear()
        _debug_meta.clear()
        _debug_events.clear()
        _debug_session.update(id="", start=0.0, start_reason="", result="",
                              dir="", log_file="", live=False, saved_frames=0)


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


def set_start_detector(detector):
    """注入开始条件检测器，签名与 _match_start 一致：frame -> (score, box)。"""
    global _start_detector
    _start_detector = detector


def use_shape_start_detector():
    """调试模式：用权重里的 white_shape 直接判断测谎框是否弹出。"""
    set_start_detector(_detect_lie_shape_start)


def _detect_lie_shape_start(frame):
    """在调试帧里找中央区域的高置信白色目标，避免依赖完整 start.png。"""
    core = _load_track_core()
    model = _load_model()
    result = _predict_lie(core, frame, core.MODEL_CONF)
    height, width = frame.shape[:2]
    best_score, best_box = 0.0, None
    for det in core.detections_from_result(result):
        cx, cy, w, h, conf, cls = det[:6]
        if int(cls) != 0 or float(conf) < SHAPE_START_CONF:
            continue
        area = float(w) * float(h)
        if not SHAPE_START_AREA_MIN <= area <= SHAPE_START_AREA_MAX:
            continue
        if not (width * 0.25 <= cx <= width * 0.75
                and height * 0.20 <= cy <= height * 0.75):
            continue
        score = float(conf)
        if score > best_score:
            best_score = score
            best_box = [int(round(cx - w / 2)), int(round(cy - h / 2)),
                        int(round(w)), int(round(h))]
    return best_score, best_box


def _detect_white_blob_shape(frame):
    """模型漏检时的白图形兜底：中央区域的大块近白连通域。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return 0.0, None
    h, w = frame.shape[:2]
    if h < 80 or w < 80:
        return 0.0, None
    x0, x1 = int(w * 0.18), int(w * 0.82)
    y0, y1 = int(h * 0.15), int(h * 0.70)
    roi = frame[y0:y1, x0:x1]
    b, g, r = cv2.split(roi)
    white = ((r >= 238) & (g >= 238) & (b >= 238)).astype(np.uint8)
    count, _, stats, cents = cv2.connectedComponentsWithStats(white, 8)
    best_score, best_box = 0.0, None
    for i in range(1, count):
        area = int(stats[i, 4])
        bw, bh = int(stats[i, 2]), int(stats[i, 3])
        if area < 1000 or area > SHAPE_START_AREA_MAX:
            continue
        if min(bw, bh) < 30:
            continue
        fill = area / float(max(1, bw * bh))
        if fill < 0.35:
            continue
        cx = x0 + float(cents[i, 0])
        cy = y0 + float(cents[i, 1])
        score = min(0.85, 0.5 + 0.35 * fill + min(area, 12000) / 120000.0)
        if score > best_score:
            best_score = score
            best_box = [int(round(cx - bw / 2)), int(round(cy - bh / 2)),
                        bw, bh]
    return best_score, best_box


def _detect_start_with_source(frame):
    """返回 (score, box, source)；模型漏检时用完整开始对话框模板兜底。"""
    shape_score, shape_box = 0.0, None
    if _start_detector is not None:
        shape_score, shape_box = _start_detector(frame)
        if shape_score >= DET_THRESH:
            return shape_score, shape_box, "shape"
    try:
        tpl_score, tpl_box = _match_start(frame)
    except Exception:
        tpl_score, tpl_box = 0.0, None
    if tpl_score >= DET_THRESH:
        return tpl_score, tpl_box, "template"
    if shape_score >= tpl_score:
        return shape_score, shape_box, "shape"
    return tpl_score, tpl_box, "template"


def _detect_start(frame):
    score, box, _source = _detect_start_with_source(frame)
    return score, box


def _start_confirm_hits(source=None):
    """模型/模板低阈值命中都要求连续确认，避免单帧误触发。"""
    if source == "shape":
        return SHAPE_CONFIRM_HITS
    if source == "template":
        return CONFIRM_HITS
    if _start_detector is not None or _debug_replay_active():
        return 1
    return CONFIRM_HITS


def _key_pressed(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _release_hotkey_mod_flags(hotkey):
    flags = MOD_NOREPEAT
    modifiers = set(hotkey.get("modifiers") or ())
    if "Alt" in modifiers:
        flags |= MOD_ALT
    if "Ctrl" in modifiers:
        flags |= MOD_CONTROL
    if "Shift" in modifiers:
        flags |= MOD_SHIFT
    if "Win" in modifiers:
        flags |= MOD_WIN
    return flags


def _release_hotkey_signature(hotkey):
    return hotkey["vk"], _release_hotkey_mod_flags(hotkey)


def _register_release_hotkey(user32, hotkey):
    """Register one process-wide hotkey and return its signature and error."""
    signature = _release_hotkey_signature(hotkey)
    ok = bool(user32.RegisterHotKey(
        None, RELEASE_HOTKEY_ID, signature[1], signature[0]))
    if ok:
        return True, signature, ""
    err = ctypes.get_last_error()
    detail = (str(ctypes.WinError(err)) if err
              else "快捷键可能已被其他程序占用")
    return False, signature, detail


def _handle_system_hotkey_message(wparam, hotkey=None):
    """Handle a thread-targeted WM_HOTKEY without touching the keyboard hook."""
    if int(wparam) != RELEASE_HOTKEY_ID:
        return False
    hotkey = hotkey or _configured_release_hotkey()
    _record_escape_event()
    release_mouse(hotkey["label"])
    return True


_release_hotkey_lock = threading.Lock()
_release_modifiers_down = set()


def _configured_release_hotkey():
    with _state_lock:
        raw = _state.get("release_hotkey", DEFAULT_RELEASE_HOTKEY)
    return parse_release_hotkey(raw) or parse_release_hotkey(DEFAULT_RELEASE_HOTKEY)


def _sync_release_modifier(vk_code, down):
    if vk_code not in _MODIFIER_VK.values():
        return
    with _release_hotkey_lock:
        if down:
            _release_modifiers_down.add(vk_code)
        else:
            _release_modifiers_down.discard(vk_code)


def _release_modifiers_ready(hotkey):
    required = [(_MODIFIER_VK[name] if name in _MODIFIER_VK
                 else VK_RWIN) for name in hotkey["modifiers"]]
    if not required:
        return True
    with _release_hotkey_lock:
        down = set(_release_modifiers_down)
    return all(vk in down or _key_pressed(vk) for vk in required)


def _release_hotkey_pressed():
    hotkey = _configured_release_hotkey()
    return _key_pressed(hotkey["vk"]) and _release_modifiers_ready(hotkey)


def _publish_mouse_point(x, y, width, height):
    """把当前跟踪坐标交给模拟器画标记；失败不影响测谎本身。"""
    try:
        from web.routes.input_test import record_mouse_event
        record_mouse_event({"x": x, "y": y, "kind": "lie-track"}, width, height)
    except Exception:
        pass


_seg_mask_publisher = None
_seg_mask_publish_at = [0.0]
SEG_MASK_PUBLISH_INTERVAL = 0.1


def set_seg_mask_publisher(publisher):
    """由启动装配层注入分割轮廓调试出口。"""
    global _seg_mask_publisher
    _seg_mask_publisher = publisher


def publish_locked_contour_to_input_test(polygon, frame_roi, source_shape,
                                         cls, conf):
    """把锁定的轮廓发布给模拟器；轮廓形状固定，只更新位置和旋转。"""
    now = time.time()
    if now - _seg_mask_publish_at[0] < SEG_MASK_PUBLISH_INTERVAL:
        return
    _seg_mask_publish_at[0] = now
    pts = np.asarray(polygon).reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return
    pts = cv2.approxPolyDP(pts, 1.5, True).reshape(-1, 2)
    if len(pts) > 80:
        pick = np.linspace(0, len(pts) - 1, 80).astype(int)
        pts = pts[pick]
    gx = frame_roi[0] + pts[:, 0] * frame_roi[2] / TRACK_W
    gy = frame_roi[1] + pts[:, 1] * frame_roi[3] / TRACK_H
    polygon = [[round(float(x), 1), round(float(y), 1)]
               for x, y in zip(gx, gy)]
    try:
        from web.routes.input_test import record_mouse_event
        record_mouse_event({
            "x": polygon[0][0], "y": polygon[0][1],
            "kind": "seg-mask", "polys": [polygon],
            "labels": [[int(cls), round(float(conf), 3)]],
        }, source_shape[1], source_shape[0])
    except Exception:
        pass


class _MaskContourLock:
    """首次高置信捕获后冻结轮廓，后续只做刚体变换（仅分割权重会触发）。"""

    def __init__(self):
        self.canonical_polygon = None
        self.local_polygon = None
        self.origin_angle = 0.0
        self.base_area = 0.0
        self.frames = 0
        self.cls = 0
        self.conf = 0.0

    @property
    def locked(self):
        return self.local_polygon is not None

    def capture(self, result, dets, track_pos):
        masks = getattr(result, "masks", None)
        if masks is None or not len(masks) or track_pos is None:
            return False
        candidates = []
        for index, det in enumerate(dets):
            mask_index = int(det[8]) if len(det) > 8 else index
            if mask_index >= len(masks.xy) or det[5] != 0 or det[4] < 0.50:
                continue
            dist = ((det[0] - track_pos[0]) ** 2
                    + (det[1] - track_pos[1]) ** 2) ** 0.5
            if dist > 55.0:
                continue
            poly = np.asarray(masks.xy[mask_index]).reshape(-1, 2).astype(np.float32)
            if len(poly) < 3:
                continue
            candidates.append((det[4] - dist / 200.0, det, poly))
        if not candidates:
            return False
        _score, det, poly = max(candidates, key=lambda item: item[0])
        self.canonical_polygon = poly.copy()
        self.local_polygon = poly - np.array([det[0], det[1]], dtype=np.float32)
        self.origin_angle = float(det[6]) if len(det) > 6 else 0.0
        self.base_area = max(1.0, cv2.contourArea(
            self.canonical_polygon.reshape(-1, 1, 2)))
        self.frames = 0
        self.cls = int(det[5])
        self.conf = float(det[4])
        return True

    def match_candidate(self, result, dets, predicted_pos, frame):
        """按冻结轮廓找同一图形；class 可随透明度变化，轮廓保持稳定。"""
        masks = getattr(result, "masks", None)
        if (self.canonical_polygon is None or masks is None
                or predicted_pos is None or frame is None):
            return None
        canonical = self.canonical_polygon.reshape(-1, 1, 2).astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best = None
        for index, det in enumerate(dets):
            mask_index = int(det[8]) if len(det) > 8 else index
            if mask_index >= len(masks.xy):
                continue
            if int(det[5]) not in (0, 1) or det[4] < 0.40:
                continue
            poly = np.asarray(masks.xy[mask_index]).reshape(-1, 2).astype(np.float32)
            area = cv2.contourArea(poly.reshape(-1, 1, 2))
            if area < 100.0:
                continue
            area_penalty = abs(math.log(area / self.base_area))
            if area_penalty > 0.70:
                continue
            dist = math.hypot(det[0] - predicted_pos[0],
                              det[1] - predicted_pos[1])
            if dist > 150.0:
                continue
            shape = float(cv2.matchShapes(
                canonical, poly.reshape(-1, 1, 2).astype(np.float32),
                cv2.CONTOURS_MATCH_I1, 0.0))
            if shape > 0.30:
                continue
            inside = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillPoly(inside, [poly.astype(np.int32).reshape(-1, 1, 2)], 255)
            values = gray[inside > 0]
            if values.size == 0:
                continue
            mean_gray = float(values.mean())
            bright_ratio = float((values > 210).mean())
            if mean_gray < 180.0 and bright_ratio < 0.25:
                continue
            score = (2.0 * shape + dist / 180.0
                     + 0.25 * area_penalty - 0.15 * float(det[4]))
            if best is None or score < best[0]:
                best = (score, det)
        return best[1] if best is not None else None

    def polygon_at(self, pos, angle):
        if self.local_polygon is None or pos is None:
            return None
        delta = 0.0
        if angle is not None:
            delta = (float(angle) - self.origin_angle + math.pi / 2) % math.pi
            delta -= math.pi / 2
        c, s = math.cos(delta), math.sin(delta)
        x = self.local_polygon[:, 0]
        y = self.local_polygon[:, 1]
        rotated = np.column_stack((x * c - y * s, x * s + y * c))
        return rotated + np.array([pos[0], pos[1]], dtype=np.float32)


def _coast_locked(tracker):
    """锁定轮廓后按匀速运动外推，透明阶段不重新抓背景目标。"""
    tracker.pos = (tracker.pos[0] + tracker.vel[0],
                   tracker.pos[1] + tracker.vel[1])
    tracker.coast += 1
    tracker.state = "COAST"
    return "coast"


def _publish_locked_contour(lock, track_pos, angle, frame_roi, source_shape):
    if _seg_mask_publisher is None or not lock.locked:
        return
    polygon = lock.polygon_at(track_pos, angle)
    if polygon is not None:
        _seg_mask_publisher(polygon, frame_roi, source_shape,
                            lock.cls, lock.conf)


def _input_sender():
    return getattr(botrun.game_bot, "sender", None)


def _hardware_mouse():
    """只在全局选择 CH9329 时返回已打开的硬件鼠标。"""
    sender = _input_sender()
    if sender is None or getattr(sender, "active_route", lambda: "")() != "hid":
        return None
    hid = getattr(sender, "hid", None)
    alive = getattr(hid, "alive", False) if hid is not None else False
    try:
        alive = bool(alive() if callable(alive) else alive)
    except Exception:  # noqa: BLE001
        alive = False
    return hid if alive else None


def _primary_screen_size():
    user32 = ctypes.windll.user32
    return max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))


def _mouse_output_log(route=None):
    """记录界面选择、实际输出路线和硬件可用状态。"""
    sender = _input_sender()
    selected = getattr(sender, "mode", "unknown")
    if route is None:
        route = (sender.active_route() if sender is not None
                 and hasattr(sender, "active_route") else "unknown")
    hid = _hardware_mouse()
    hw = ("CH9329可用(" + str(getattr(hid, "port", "?")) + ")"
          if hid is not None else "CH9329不可用")
    try:
        admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        admin = None
    return ("selected=" + str(selected) + " route=" + str(route) + " " + hw
            + " service_admin=" + str(admin))


def _mouse_status_text(status):
    return ("route=" + str(status.get("route"))
            + " state=" + str(status.get("state"))
            + " enabled=" + str(status.get("enabled"))
            + " set=" + str(status.get("set_ok")) + "/" + str(status.get("set_calls"))
            + " actual=" + str(status.get("actual"))
            + " target=" + str(status.get("target"))
            + " moved=" + str(status.get("moved_pixels"))
            + " err=" + str(status.get("last_error") or "-"))


HID_MOUSE_HZ = 60.0


class _SmoothMouse:
    """Human-like cursor controller. Esc and the WebUI release button pause it once."""

    def __init__(self, ox, oy, sx, sy, hz=150.0, tau=0.07,
                 initial_target=None):
        self.ox, self.oy = ox, oy
        self.sx, self.sy = sx, sy
        self._mapping_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._target_lock = threading.Lock()
        self._base_hz = max(1.0, float(hz))
        self.sender = _input_sender()
        if self.sender is None or not hasattr(self.sender, "mouse_move_abs"):
            raise RuntimeError("全局键鼠出口尚未初始化")
        self.route = self.sender.active_route()
        self.hid = _hardware_mouse()
        self._screen_w, self._screen_h = _primary_screen_size()
        self._physics_hz = self._rate_for_route(self.route)
        self.dt = 1.0 / self._physics_hz
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.GetCursorPos.argtypes = [ctypes.POINTER(ctypes.wintypes.POINT)]
        self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._user32.GetAsyncKeyState.restype = ctypes.c_short
        released = _mouse_release_was_requested()
        pt = self._read_cursor() or ctypes.wintypes.POINT(0, 0)
        self.start_pos = (pt.x, pt.y)
        self.x = (pt.x - ox) / max(sx, 1e-6)
        self.y = (pt.y - oy) / max(sy, 1e-6)
        if initial_target is None:
            self.tx, self.ty = self.x, self.y
        else:
            self.tx, self.ty = float(initial_target[0]), float(initial_target[1])

        self._initial_snap = False
        if initial_target is not None and not released:
            snap_x = int(round(ox + self.tx * sx))
            snap_y = int(round(oy + self.ty * sy))
            try:
                self.sender.mouse_move_abs(
                    snap_x, snap_y, self._screen_w, self._screen_h)
            except Exception as e:  # noqa: BLE001
                _log("启动初始落点失败：" + type(e).__name__ + ": " + str(e)
                     + "；改为平滑移动到目标 " + _mouse_output_log(self.route))
            else:
                self._initial_snap = True
                self.x, self.y = self.tx, self.ty
                snap_pt = ctypes.wintypes.POINT()
                snap_pt.x, snap_pt.y = snap_x, snap_y
                pt = snap_pt
                _log("启动初始落点已就绪 " + str((snap_x, snap_y))
                     + " " + _mouse_output_log(self.route))

        self._target = TargetInterpolator(self.tx, self.ty)
        self._mouse = HumanMouseController(
            self.x, self.y, TRACK_W, TRACK_H, hz=self._physics_hz,
            initial_target=(self.tx, self.ty),
            preset=("hid" if self.route == "hid" else None),
        )
        self.last_set = (pt.x, pt.y)
        self.enabled = not released
        self._set_calls = 0
        self._set_ok = 0
        self._resume_count = 0
        self._last_set_at = 0.0
        self._status = {
            "route": self.route,
            "state": "starting" if self.enabled else "paused",
            "enabled": self.enabled,
            "actual": self.start_pos,
            "target": self.start_pos,
            "last_set": self.start_pos,
            "set_calls": 0,
            "set_ok": 0,
            "resume_count": 0,
            "moved_pixels": 0.0,
            "last_error": "",
            "last_set_at": 0.0,
        }
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._hid_snap = False
        self._reported_start = False
        self._reported_fail = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name="lie-mouse")
        self._thread.start()
        with _movers_lock:
            _movers.add(self)
        if _mouse_release_was_requested():
            self.enabled = False
            self._set_status(state="paused", enabled=False)
        initial_log = ""
        if initial_target is not None:
            initial_log = (" 开始检测框已作为初始跟随点 "
                           + str(tuple(round(float(v), 1)
                                       for v in initial_target)))
            if self._initial_snap:
                initial_log += " 启动已直接落点"
        _log("鼠标跟随线程启动 " + _mouse_output_log(self.route)
             + " start=" + str(self.start_pos)
             + " roi_scale=" + str((round(sx, 4), round(sy, 4)))
             + initial_log)

    def _rate_for_route(self, route):
        if route == "hid":
            return min(self._base_hz, HID_MOUSE_HZ)
        return self._base_hz

    def _switch_route(self, route):
        if route == self.route:
            return
        old_hz = self._physics_hz
        self.route = route
        self.hid = _hardware_mouse()
        self._physics_hz = self._rate_for_route(route)
        self.dt = 1.0 / self._physics_hz
        if abs(self._physics_hz - old_hz) < 1e-6:
            return
        old = self._mouse
        self._mouse = HumanMouseController(
            self.x, self.y, TRACK_W, TRACK_H, hz=self._physics_hz,
            initial_target=(self.tx, self.ty),
            preset=("hid" if self.route == "hid" else None),
        )
        self._mouse.vx, self._mouse.vy = old.vx, old.vy
        self._mouse._noise_x, self._mouse._noise_y = (
            old._noise_x, old._noise_y)

    def _read_cursor(self):
        pt = ctypes.wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(pt)):
            return None
        return pt

    def _set_status(self, **changes):
        with self._status_lock:
            self._status.update(changes)

    def control_status(self):
        with self._status_lock:
            return dict(self._status)

    def set_target(self, x, y):
        target_x, target_y = float(x), float(y)
        with self._target_lock:
            self.tx, self.ty = target_x, target_y
        if self.route != "hid":
            self._target.update(target_x, target_y)
            return
        if not self.enabled or _mouse_release_was_requested():
            return
        if self.sender.active_route() != "hid":
            return
        with self._target_lock:
            self._hid_snap = True
        self._wake.set()

    def snap_to(self, x, y):
        """Immediately move to the first acquired target on the selected input route."""
        if not self.enabled or _mouse_release_was_requested():
            return False
        target_x = max(0.0, min(float(TRACK_W), float(x)))
        target_y = max(0.0, min(float(TRACK_H), float(y)))
        route_switched = None
        with self._send_lock:
            with self._target_lock:
                self.tx, self.ty = target_x, target_y
            active_route = self.sender.active_route()
            if active_route != self.route:
                self._switch_route(active_route)
                route_switched = active_route
            with self._mapping_lock:
                ox, oy, sx, sy = self.ox, self.oy, self.sx, self.sy
            snap_x = int(round(ox + target_x * sx))
            snap_y = int(round(oy + target_y * sy))
            try:
                self.sender.mouse_move_abs(
                    snap_x, snap_y, self._screen_w, self._screen_h)
            except Exception as e:  # noqa: BLE001
                _log("第一帧目标瞬间落点失败：" + type(e).__name__ + ": " + str(e)
                     + "；改为平滑移动到目标 " + _mouse_output_log(self.route))
                return False
            self.x, self.y = target_x, target_y
            self._target = TargetInterpolator(target_x, target_y)
            self._mouse.snap_to(target_x, target_y)
            self.last_set = (snap_x, snap_y)
            self._set_calls += 1
            self._set_ok += 1
        if route_switched is not None:
            self._set_status(route=route_switched)
        moved = math.hypot(snap_x - self.start_pos[0],
                           snap_y - self.start_pos[1])
        self._set_status(state="controlled", enabled=True,
                         actual=(snap_x, snap_y), target=(snap_x, snap_y),
                         last_set=(snap_x, snap_y),
                         set_calls=self._set_calls, set_ok=self._set_ok,
                         moved_pixels=round(moved, 1), last_error="")
        _log("第一帧目标瞬间落点 target=" + str((round(target_x, 1), round(target_y, 1)))
             + " screen=" + str((snap_x, snap_y))
             + " " + _mouse_output_log(self.route))
        return True

    def set_mapping(self, ox, oy, sx, sy):
        with self._mapping_lock:
            self.ox, self.oy = float(ox), float(oy)
            self.sx, self.sy = float(sx), float(sy)

    def pause(self, actual=None):
        """Permanently yield mouse control for this tracking session."""
        if actual is None:
            actual = self.last_set
        self.enabled = False
        self._set_status(state="paused", enabled=False,
                         actual=actual, last_error="")

    def _loop(self):
        while not self._stop.is_set():
            self._wake.clear()
            loop_started = time.perf_counter()
            pt = self._read_cursor()
            actual = (pt.x, pt.y) if pt is not None else self.last_set

            # 独立监听线程之外的兜底：即使监听线程没启动，鼠标发送线程
            # 也能在收到 ESC 时立刻停止输出，避免重载场景下继续抢鼠标。
            if self.enabled and _release_hotkey_pressed():
                hotkey = _configured_release_hotkey()
                _record_escape_event()
                release_mouse(hotkey["label"])

            if not self.enabled:
                self._set_status(state="paused", enabled=False, actual=actual)
                elapsed = time.perf_counter() - loop_started
                self._stop.wait(max(0.0, self.dt - elapsed))
                continue

            message = ""
            route_switched = None
            target = None
            moved = False
            with self._send_lock:
                target_x, target_y = self._target.value()
                snap_requested = False
                if self.route == "hid":
                    with self._target_lock:
                        target_x, target_y = self.tx, self.ty
                        snap_requested = self._hid_snap
                        self._hid_snap = False
                if snap_requested:
                    target_x = max(0.0, min(float(TRACK_W), target_x))
                    target_y = max(0.0, min(float(TRACK_H), target_y))
                    self._mouse.snap_to(target_x, target_y)
                    self.x, self.y = target_x, target_y
                else:
                    self.x, self.y = self._mouse.step(target_x, target_y)
                with self._mapping_lock:
                    ox, oy, sx, sy = self.ox, self.oy, self.sx, self.sy
                if self._stop.is_set():
                    break
                active_route = self.sender.active_route()
                if active_route != self.route:
                    self._switch_route(active_route)
                    route_switched = active_route
                target = (int(round(ox + self.x * sx)),
                          int(round(oy + self.y * sy)))
                if self.route == "hid" and target == self.last_set:
                    moved = True
                else:
                    self._set_calls += 1
                    try:
                        self.sender.mouse_move_abs(
                            target[0], target[1], self._screen_w, self._screen_h)
                        moved = True
                        self._last_set_at = time.perf_counter()
                        self._set_ok += 1
                        self.last_set = target
                    except Exception as e:  # noqa: BLE001
                        message = type(e).__name__ + ": " + str(e)
            if route_switched is not None:
                self._set_status(route=route_switched)
                _log("测谎鼠标出口已切换 " + _mouse_output_log(route_switched))
            if moved:
                moved = math.hypot(actual[0] - self.start_pos[0],
                                   actual[1] - self.start_pos[1])
                self._set_status(state="controlled", enabled=True, actual=actual,
                                 target=target, last_set=target,
                                 set_calls=self._set_calls, set_ok=self._set_ok,
                                 last_set_at=self._last_set_at,
                                 moved_pixels=round(moved, 1), last_error="")
                if not self._reported_start:
                    self._reported_start = True
                    _log("鼠标移动指令已发出：actual=" + str(actual)
                         + " target=" + str(target) + " "
                         + _mouse_output_log(self.route))
            else:
                if not message:
                    err = ctypes.get_last_error()
                    message = (str(ctypes.WinError(err)) if err
                               else "全局鼠标移动失败")
                self._set_status(state="set_failed", enabled=True, actual=actual,
                                 target=target, set_calls=self._set_calls,
                                 set_ok=self._set_ok, last_error=message)
                if not self._reported_fail:
                    self._reported_fail = True
                    _log("鼠标移动指令失败：actual=" + str(actual)
                         + " target=" + str(target) + " err=" + message
                         + " " + _mouse_output_log(self.route))
            elapsed = time.perf_counter() - loop_started
            self._wake.wait(max(0.0, self.dt - elapsed))

    def stop(self):
        self._stop.set()
        wake = getattr(self, "_wake", None)
        if wake is not None:
            wake.set()
        # 必须真的等线程退出；daemon 线程 join 超时后还会继续改鼠标。
        deadline = time.monotonic() + 2.0
        while self._thread.is_alive() and time.monotonic() < deadline:
            self._thread.join(0.05)
        if not self._thread.is_alive():
            with _movers_lock:
                _movers.discard(self)


def _mouse_release_was_requested():
    with _mouse_release_lock:
        return _mouse_release_requested


def release_mouse(reason="手动释放鼠标"):
    """Stop sending mouse movement for the current tracking session."""
    global _mouse_release_requested
    with _mouse_release_lock:
        _mouse_release_requested = True
    with _movers_lock:
        movers = list(_movers)
    for mover in movers:
        try:
            mover.pause()
        except Exception:  # noqa: BLE001
            pass
    with _state_lock:
        running = bool(_state["running"])
        was_paused = _state["mouse_control"] == "paused"
        if running:
            _state["mouse_control"] = "paused"
            _state["mouse_enabled"] = False
    if running and not was_paused:
        _log(reason + "：鼠标已释放，测谎跟踪和取证继续")
    if running:
        return {"ok": True, "mouse_control": "paused"}
    if movers:
        return {"ok": True, "mouse_control": "paused", "msg": "残留鼠标控制已停止"}
    return {"ok": False, "mouse_control": "inactive", "msg": "测谎未运行"}


def _escape_watch_step(was_down):
    """Process one release-hotkey polling edge; exported for unit tests."""
    hotkey = _configured_release_hotkey()
    is_down = _key_pressed(hotkey["vk"]) and _release_modifiers_ready(hotkey)
    if is_down and not was_down:
        _record_escape_event()
        release_mouse(hotkey["label"])
    return is_down


def _record_escape_event():
    """记录一次全局 Esc，供 WebUI 触发测谎按钮的视觉提示。"""
    now = time.monotonic()
    with _escape_event_lock:
        # 低级钩子和状态轮询可能同时看到同一次按键，合并 60ms 内的重复通知。
        if now - _escape_event_state["last_mono"] < 0.06:
            return
        _escape_event_state["last_mono"] = now
        _escape_event_state["seq"] += 1
        _escape_event_state["time"] = time.time()


def escape_event():
    """返回最近一次全局 Esc 事件；WebUI 用 seq 判断是否有新按键。"""
    with _escape_event_lock:
        return {
            "seq": int(_escape_event_state["seq"]),
            "time": float(_escape_event_state["time"]),
        }


def _handle_escape_key_event(wparam, vk_code):
    """低级键盘钩子的纯事件入口，便于不操作真实键盘做回归测试。"""
    if wparam in (WM_KEYDOWN, WM_SYSKEYDOWN):
        _sync_release_modifier(vk_code, True)
    elif wparam in (WM_KEYUP, WM_SYSKEYUP):
        _sync_release_modifier(vk_code, False)
        return
    if wparam not in (WM_KEYDOWN, WM_SYSKEYDOWN):
        return
    hotkey = _configured_release_hotkey()
    if vk_code == hotkey["vk"] and _release_modifiers_ready(hotkey):
        _record_escape_event()
        release_mouse(hotkey["label"])


def _escape_keyboard_proc(n_code, wparam, lparam):
    """全局监听 Esc。低级钩子不会阻塞游戏页面继续收到这个按键。"""
    try:
        if n_code == HC_ACTION and lparam:
            info = ctypes.cast(
                lparam, ctypes.POINTER(_KBDLLHOOKSTRUCT)
            ).contents
            _handle_escape_key_event(wparam, info.vkCode)
    except Exception as exc:  # noqa: BLE001
        _log("Esc 键盘钩子处理失败：" + type(exc).__name__ + ": " + str(exc))
    user32 = _escape_hook_user32 or ctypes.windll.user32
    return user32.CallNextHookEx(None, n_code, wparam, lparam)


def _escape_watch_loop():
    """Prefer a Windows global hotkey; keep hook and polling as fallbacks."""
    global _escape_hook_callback, _escape_hook_user32
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    _escape_hook_user32 = user32
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.SetWindowsHookExW.argtypes = [
        ctypes.c_int, _HOOKPROC, ctypes.c_void_p, ctypes.wintypes.DWORD,
    ]
    user32.SetWindowsHookExW.restype = ctypes.c_void_p
    user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
    user32.UnhookWindowsHookEx.restype = ctypes.wintypes.BOOL
    user32.CallNextHookEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.wintypes.WPARAM,
        ctypes.wintypes.LPARAM,
    ]
    user32.CallNextHookEx.restype = ctypes.c_ssize_t
    user32.RegisterHotKey.argtypes = [
        ctypes.wintypes.HWND,
        ctypes.c_int,
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
    ]
    user32.RegisterHotKey.restype = ctypes.wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [ctypes.wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = ctypes.wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(ctypes.wintypes.MSG),
        ctypes.wintypes.HWND,
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
        ctypes.wintypes.UINT,
    ]
    user32.PeekMessageW.restype = ctypes.wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(ctypes.wintypes.MSG)]
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(ctypes.wintypes.MSG)]
    user32.DispatchMessageW.restype = ctypes.c_ssize_t
    kernel32.GetModuleHandleW.argtypes = [ctypes.wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p

    callback = _HOOKPROC(_escape_keyboard_proc)
    _escape_hook_callback = callback
    hook = user32.SetWindowsHookExW(
        WH_KEYBOARD_LL, callback, kernel32.GetModuleHandleW(None), 0
    )
    if hook:
        _log("系统键盘事件监听已启动")
    else:
        _log("系统键盘事件监听启动失败，改用状态轮询：" +
             str(ctypes.WinError(ctypes.get_last_error())))

    message = ctypes.wintypes.MSG()
    # Ensure this worker thread owns a message queue before RegisterHotKey.
    user32.PeekMessageW(
        ctypes.byref(message), None, 0, 0, PM_NOREMOVE
    )
    registered_signature = None
    registered_hotkey = None
    failed_signature = None

    def unregister_system_hotkey():
        nonlocal registered_signature, registered_hotkey
        if registered_signature is not None:
            user32.UnregisterHotKey(None, RELEASE_HOTKEY_ID)
            registered_signature = None
            registered_hotkey = None

    def ensure_system_hotkey(force=False):
        nonlocal registered_signature, registered_hotkey, failed_signature
        hotkey = _configured_release_hotkey()
        signature = _release_hotkey_signature(hotkey)
        if signature == registered_signature:
            return
        if registered_signature is not None:
            unregister_system_hotkey()
        if not force and signature == failed_signature:
            return
        ok, registered, error = _register_release_hotkey(user32, hotkey)
        if ok:
            registered_signature = registered
            registered_hotkey = hotkey
            failed_signature = None
            _log("系统全局释放快捷键已注册：" + hotkey["label"])
            return
        failed_signature = signature
        _log("系统全局释放快捷键注册失败：" + hotkey["label"] + "，"
             + error + "，改用键盘钩子和状态轮询")

    ensure_system_hotkey(force=True)
    was_down = False
    last_hotkey_check = time.monotonic()
    try:
        while not _escape_watch_stop.is_set():
            if hook or registered_signature is not None:
                while user32.PeekMessageW(
                    ctypes.byref(message), None, 0, 0, PM_REMOVE
                ):
                    if message.message == WM_QUIT:
                        _escape_watch_stop.set()
                        break
                    if message.message == WM_HOTKEY:
                        try:
                            _handle_system_hotkey_message(
                                message.wParam, registered_hotkey)
                        except Exception as exc:  # noqa: BLE001
                            _log("系统全局释放快捷键处理失败："
                                 + type(exc).__name__ + ": " + str(exc))
                        continue
                    user32.TranslateMessage(ctypes.byref(message))
                    user32.DispatchMessageW(ctypes.byref(message))
            if _escape_watch_stop.is_set():
                break
            now = time.monotonic()
            if now - last_hotkey_check >= 0.2:
                try:
                    ensure_system_hotkey()
                except Exception as exc:  # noqa: BLE001
                    _log("系统全局释放快捷键更新失败："
                         + type(exc).__name__ + ": " + str(exc))
                last_hotkey_check = now
            try:
                was_down = _escape_watch_step(was_down)
            except Exception as exc:  # noqa: BLE001
                _log("快捷键释放监听失败：" + type(exc).__name__ + ": " + str(exc))
                was_down = False
                _escape_watch_stop.wait(0.5)
            else:
                _escape_watch_stop.wait(0.01)
    finally:
        unregister_system_hotkey()
        if hook:
            user32.UnhookWindowsHookEx(hook)
        _escape_hook_callback = None
        _escape_hook_user32 = None


def _stop_all_movers():
    """停掉所有残留的鼠标跟随线程，避免测谎结束后鼠标还被控制。"""
    with _movers_lock:
        movers = list(_movers)
    for mover in movers:
        try:
            mover.stop()
        except Exception:  # noqa: BLE001
            pass


def _prepare_record_crop(crop):
    """取证副本固定为完整游戏区域 1366x768。"""
    if crop.shape[1] == RECORD_W and crop.shape[0] == RECORD_H:
        return crop
    interpolation = (cv2.INTER_AREA
                     if crop.shape[1] >= RECORD_W
                     and crop.shape[0] >= RECORD_H
                     else cv2.INTER_LINEAR)
    return cv2.resize(crop, (RECORD_W, RECORD_H),
                      interpolation=interpolation)
def stop_for_profile_switch():
    from infra.profile_service import ProfileSwitchBusy

    with _start_lock:
        with _restore_lock:
            with _state_lock:
                _state["bot_was_on"] = False
                _state["auto_supply_was_on"] = False
        stop_tracker("切换角色：自动停止测谎")
        track_thread = _track_thread
        if track_thread is not None and track_thread.is_alive():
            track_thread.join(timeout=2.0)
        with _movers_lock:
            movers = list(_movers)
        for mover in movers:
            mover.stop()
        movers_alive = any(mover._thread.is_alive() for mover in movers)
        if (track_thread is not None and track_thread.is_alive()) or movers_alive:
            raise ProfileSwitchBusy("测谎接管尚未完全停止，请稍后再切换")


class _FrameRecorder(threading.Thread):
    """按预览帧率取证，和 YOLO 推理循环解耦。

    之前每推理一次才存一帧，所以保存帧率被模型限制在 ~7fps。这里直接读
    grabber 的最新预览帧，按固定节奏写盘；检测框/轨迹来自最近一次推理结果，
    中间帧复用同一份跟踪元数据。
    """

    def __init__(self, latest_meta, roi_ref, source_shape, stop_event):
        super().__init__(daemon=True, name="lie-record")
        self.latest_meta = latest_meta
        self.roi_ref = roi_ref
        self.source_shape = source_shape
        self.stop_event = stop_event
        self.last_stamp = 0.0
        self.ema = 0.0
        self.prev_wall = 0.0
        self.last_info = 0.0

    def run(self):
        interval = 1.0 / float(DEBUG_RECORD_FPS)
        while not self.stop_event.is_set():
            t0 = time.perf_counter()
            stamp = screen.grabber.stamp()
            if stamp <= self.last_stamp or not self.latest_meta:
                self.stop_event.wait(0.005)
                continue
            self.last_stamp = stamp
            frame = screen.grabber.snapshot()
            if frame.shape[:2] != self.source_shape[:2]:
                self.stop_event.wait(0.02)
                continue
            x, y, w, h = self.roi_ref.get("value", (0, 0, frame.shape[1], frame.shape[0]))
            crop = frame[int(y):int(y + h), int(x):int(x + w)]
            if crop.size == 0:
                self.stop_event.wait(0.02)
                continue
            crop = _prepare_record_crop(crop)
            now = time.perf_counter()
            wall = time.time()
            if self.prev_wall:
                real_dt = max(1e-3, wall - self.prev_wall)
                real_fps = 1.0 / real_dt
                self.ema = (real_fps if self.ema <= 0
                            else 0.9 * self.ema + 0.1 * real_fps)
            self.prev_wall = wall
            meta = dict(self.latest_meta)
            meta["fps"] = round(self.ema, 2)          # 平滑后的真实保存帧率
            meta["infer_fps"] = self.latest_meta.get("infer_fps", 0.0)
            _record_frame(crop, meta)
            if now - self.last_info >= 2.0:
                self.last_info = now
                _set_debug_session_info(record_fps=round(self.ema, 1))
            spare = interval - (time.perf_counter() - t0)
            if spare > 0:
                self.stop_event.wait(spare)


def _frame_screen_region(_frame, fallback=None):
    prefer = screen.grabber.prefer
    if prefer == "screen":
        region = window.screen_region()
    elif prefer in ("game_shot", "window", "auto"):
        region = window.game_client_region()
    else:
        region = None
    return region or fallback


def _abs_box_from_client(box, frame_shape):
    region = _frame_screen_region(frame_shape)
    if not region:
        return None
    h, w = frame_shape[:2]
    if not w or not h:
        return None
    sx, sy = region["width"] / w, region["height"] / h
    x, y, bw, bh = box
    return [region["left"] + x * sx, region["top"] + y * sy, bw * sx, bh * sy]


def _centered_frame_roi(frame_shape, bounds, center):
    """Return a centered 3:2 crop inside frame-coordinate bounds."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = bounds
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    available_w, available_h = x2 - x1, y2 - y1
    scale = min(1.0, available_w / TRACK_W, available_h / TRACK_H)
    crop_w = max(1, min(available_w, int(round(TRACK_W * scale))))
    crop_h = max(1, min(available_h, int(round(TRACK_H * scale))))
    cx = max(x1, min(x2, float(center[0])))
    cy = max(y1, min(y2, float(center[1])))
    left = max(x1, min(int(round(cx - crop_w / 2)), x2 - crop_w))
    top = max(y1, min(int(round(cy - crop_h / 2)), y2 - crop_h))
    return left, top, crop_w, crop_h


def _tracking_frame_roi(frame, abs_box, screen_region):
    h, w = frame.shape[:2]
    prefer = screen.grabber.prefer
    if prefer in ("game_shot", "window", "auto"):
        x1, y1, x2, y2 = GAME_LIE_ROI
        sx, sy = w / RECORD_W, h / RECORD_H
        bounds = (int(round(x1 * sx)), int(round(y1 * sy)),
                  int(round(x2 * sx)), int(round(y2 * sy)))
        center = ((bounds[0] + bounds[2]) / 2,
                  (bounds[1] + bounds[3]) / 2)
    elif abs_box and screen_region:
        center = (
            (abs_box[0] + abs_box[2] / 2 - screen_region["left"])
            * w / screen_region["width"],
            (abs_box[1] + abs_box[3] / 2 - screen_region["top"])
            * h / screen_region["height"],
        )
        bounds = (0, 0, w, h)
    else:
        bounds = (0, 0, w, h)
        center = (w / 2, h / 2)
    return _centered_frame_roi(frame.shape, bounds, center)


def _screen_roi_from_frame(frame_roi, frame_shape, screen_region):
    x, y, width, height = frame_roi
    frame_h, frame_w = frame_shape[:2]
    sx = screen_region["width"] / frame_w
    sy = screen_region["height"] / frame_h
    return {
        "left": screen_region["left"] + x * sx,
        "top": screen_region["top"] + y * sy,
        "width": width * sx,
        "height": height * sy,
    }


def _track_target_from_frame_box(box, frame_roi):
    """把开始检测框中心映射为 750x500 跟踪坐标。"""
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        bx, by, bw, bh = (float(part) for part in box[:4])
        x, y, width, height = (float(part) for part in frame_roi)
    except (TypeError, ValueError, OverflowError):
        return None
    if bw <= 0 or bh <= 0 or width <= 0 or height <= 0:
        return None
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    tx = (cx - x) * TRACK_W / width
    ty = (cy - y) * TRACK_H / height
    return (max(0.0, min(float(TRACK_W), tx)),
            max(0.0, min(float(TRACK_H), ty)))


def _tracking_capture(source_frame, abs_box, fallback_region):
    screen_region = _frame_screen_region(source_frame, fallback_region)
    if not screen_region:
        raise RuntimeError("无法将预览画面映射到屏幕区域")
    frame_roi = _tracking_frame_roi(source_frame, abs_box, screen_region)
    x, y, width, height = frame_roi
    crop = source_frame[y:y + height, x:x + width]
    if crop.size == 0:
        raise RuntimeError("测谎跟踪 ROI 为空")
    model_frame = _resize_tracking_frame(crop)
    screen_roi = _screen_roi_from_frame(frame_roi, source_frame.shape, screen_region)
    return model_frame, frame_roi, screen_roi


def _resize_tracking_frame(crop):
    if crop.shape[1] != TRACK_W or crop.shape[0] != TRACK_H:
        interpolation = (cv2.INTER_AREA if crop.shape[1] >= TRACK_W
                         and crop.shape[0] >= TRACK_H else cv2.INTER_LINEAR)
        return cv2.resize(crop, (TRACK_W, TRACK_H),
                          interpolation=interpolation)
    return crop.copy()


_tracking_frame_source = None


def set_tracking_frame_source(source):
    """注入测谎抓帧源；默认按当前画面来源选择。"""
    global _tracking_frame_source
    _tracking_frame_source = source or _default_tracking_frame_source


def use_game_window_tracking_source():
    """调试模式使用这条：和真实 game_shot 模式共用同一个抓帧实现。"""
    set_tracking_frame_source(_tracking_frame_from_game_window)


def _tracking_frame_from_snapshot(frame_roi, source_shape, _fallback, _sct):
    x, y, width, height = frame_roi
    source = screen.grabber.snapshot()
    if source.shape[:2] != source_shape[:2]:
        raise RuntimeError("测谎截图尺寸发生变化，请重新启动测谎")
    return source[y:y + height, x:x + width].copy()


def _tracking_frame_from_game_window(frame_roi, _source_shape, _fallback, _sct):
    # 优先复用抓屏线程已经在更新的共享帧，保证测谎看到的内容和预览/取证一致，
    # 避免测谎线程和抓屏线程同时对 DirectX 窗口做 BitBlt 时拿到旧帧或黑帧。
    source = screen.grabber.snapshot()
    if source is not None and getattr(source, "ndim", 0) == 3:
        x, y, width, height = [int(v) for v in frame_roi]
        if (x >= 0 and y >= 0 and x + width <= source.shape[1]
                and y + height <= source.shape[0]):
            crop = source[y:y + height, x:x + width]
            if crop.size and int(crop[::8, ::8].max()) >= 8:
                return crop.copy()
    hwnd = window.find_game_window()
    if not hwnd:
        raise RuntimeError("未找到游戏窗口，无法截取测谎区域")
    return screen.grab_window(hwnd, frame_roi)


def _tracking_frame_from_screen(frame_roi, source_shape, fallback_region, sct):
    region = _frame_screen_region(None, fallback_region)
    if not region:
        raise RuntimeError("无法将测谎区域映射到屏幕")
    mapped = _screen_roi_from_frame(frame_roi, source_shape, region)
    capture_region = {
        "left": int(round(mapped["left"])),
        "top": int(round(mapped["top"])),
        "width": max(1, int(round(mapped["width"]))),
        "height": max(1, int(round(mapped["height"]))),
    }
    return np.asarray(sct.grab(capture_region))[:, :, :3].copy()


def _default_tracking_frame_source(frame_roi, source_shape, fallback_region, sct):
    mode = screen.grabber.mode
    prefer = screen.grabber.prefer
    if mode == "debug_frames":
        return _tracking_frame_from_snapshot(
            frame_roi, source_shape, fallback_region, sct)
    if prefer == "game_shot":
        return _tracking_frame_from_game_window(
            frame_roi, source_shape, fallback_region, sct)
    if prefer in ("screen", "window"):
        return _tracking_frame_from_screen(
            frame_roi, source_shape, fallback_region, sct)
    return _tracking_frame_from_snapshot(
        frame_roi, source_shape, fallback_region, sct)


def _capture_tracking_frame(frame_roi, source_shape, fallback_region, sct):
    crop = (_tracking_frame_source or _default_tracking_frame_source)(
        frame_roi, source_shape, fallback_region, sct)
    if crop.size == 0:
        raise RuntimeError("测谎跟踪 ROI 为空")
    return _resize_tracking_frame(crop)


def _wait_start_dialog_gone(frame_roi, source_shape, fallback_region, sct):
    """等开始说明图消失，期间不创建鼠标跟随线程。"""
    t0 = time.time()
    while not _stop_track.is_set():
        frame = _capture_tracking_frame(
            frame_roi, source_shape, fallback_region, sct)
        full_frame = _as_bgr(screen.grabber.snapshot())
        if full_frame is not None and _match_fail_screen_frame(full_frame):
            return "fail"
        if frame is not None and min(frame.shape[:2]) >= 120:
            score, _ = _match_start(frame)
            if score < START_CLEAR_THRESH:
                return "gone"
        if time.time() - t0 >= START_WAIT_TIMEOUT_S:
            return "timeout"
        time.sleep(0.1)
    return "stopped"


def _wait_lie_shape(frame_roi, source_shape, fallback_region, sct):
    """进入测谎模式后等白色图形；它出现才是真正的开始时间点。"""
    global _wait_shape_box
    _wait_shape_box = None
    t0 = time.time()
    while not _stop_track.is_set():
        frame = _capture_tracking_frame(
            frame_roi, source_shape, fallback_region, sct)
        score, box = _detect_lie_shape_start(frame)
        source = "model"
        if score <= 0:
            score, box = _detect_white_blob_shape(frame)
            source = "blob"
        if score > 0:
            if box is not None:
                fh, fw = frame.shape[:2]
                sx = frame_roi[2] / float(max(1, fw))
                sy = frame_roi[3] / float(max(1, fh))
                _wait_shape_box = [
                    frame_roi[0] + box[0] * sx,
                    frame_roi[1] + box[1] * sy,
                    box[2] * sx,
                    box[3] * sy,
                ]
            _log("白色图形出现 score=" + format(score, ".3f")
                 + " source=" + source)
            return "found"
        full_frame = _as_bgr(screen.grabber.snapshot())
        if full_frame is not None and _match_fail_screen_frame(full_frame):
            return "fail"
        if time.time() - t0 >= SHAPE_WAIT_TIMEOUT_S:
            return "timeout"
        time.sleep(0.1)
    return "stopped"


def _load_track_core():
    """直接执行打包内的追踪源码，避免在只读资源目录写 __pycache__。"""
    source = Path(TRACK_CORE).read_text(encoding="utf-8")
    mod = types.ModuleType("lie_track_core")
    mod.__file__ = str(TRACK_CORE)
    mod.__spec__ = None
    exec(compile(source, str(TRACK_CORE), "exec"), mod.__dict__)
    return mod


def _model_mode():
    mode = _state.get("model_mode", DEFAULT_LIE_MODE)
    if mode not in LIE_MODES:
        refresh_models()
    return mode if mode in LIE_MODES else DEFAULT_LIE_MODE


def _model_path(mode=None):
    mode = mode or _model_mode()
    if mode not in LIE_MODES:
        refresh_models()
    if not LIE_MODES:
        return WEIGHTS
    if mode not in LIE_MODES:
        mode = DEFAULT_LIE_MODE
    return model_catalog.runtime_path(LIE_MODES[mode])


def resolve_model_device(mode=None):
    """返回当前测谎模式可用的推理设备；缺依赖时给出可照做的报错。"""
    mode = mode or _model_mode()
    if mode in _model_devices:
        return _model_devices[mode]
    if mode not in LIE_MODES:
        refresh_models()
    if not LIE_MODES:
        raise RuntimeError("没有可用的测谎模型，请导入模型资源包")
    if mode not in LIE_MODES:
        mode = DEFAULT_LIE_MODE
    dev = LIE_MODES[mode]["device"]
    if dev == "dml":
        try:
            import torch_directml
            dev = torch_directml.device()
        except Exception as e:  # noqa: BLE001  驱动/版本不兼容也要报清楚
            raise RuntimeError("测谎 AMD 显卡模式需要 torch-directml，请安装后重启服务") from e
    elif dev == "0":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("测谎英伟达显卡模式需要 CUDA 版 PyTorch 和 NVIDIA 显卡驱动")
    elif dev == "xpu":
        try:
            import openvino as ov
            if not any(name.startswith("GPU") for name in ov.Core().available_devices):
                raise RuntimeError("没有可用的 Intel GPU")
        except ImportError as e:
            raise RuntimeError("测谎英特尔 GPU 模式需要 OpenVINO GPU 插件") from e
        except RuntimeError:
            raise
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("测谎英特尔 GPU 模式初始化失败：" + str(e)) from e
    _model_devices[mode] = dev
    return dev


def _load_model_for_mode(mode):
    global WEIGHTS
    mode = _normalise_lie_mode(mode)
    if mode not in LIE_MODES:
        refresh_models()
    with _model_lock:
        if mode not in _models:
            path = _model_path(mode)
            WEIGHTS = path
            if not path.exists():
                raise RuntimeError("测谎模型不存在 " + str(path))
            resolve_model_device(mode)
            yolo_compat.enable_xml_openvino_support()
            from ultralytics import YOLO
            try:
                _models[mode] = YOLO(str(path), task="detect")
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(
                    f"测谎模型加载失败（{LIE_MODES[mode]['label']}）："
                    f"{type(e).__name__}: {e}"
                ) from e
        return _models[mode]


def _load_model():
    global _model
    mode = _model_mode()
    _model = _load_model_for_mode(mode)
    return _model


def _preload_runtime():
    """后台加载测谎主权重、做首帧暖机，并预热在线融合模型。"""
    t0 = time.perf_counter()
    try:
        if _preload_thread.stopping.is_set():
            return
        # ultralytics 首次导入会持有模块锁。两个后台线程同时加载不同任务
        # （detect 与 segment）会触发 Python 的 _DeadlockError，因此等怪物
        # YOLO 的启动预热结束后再加载测谎权重。正常服务里最多多等几秒。
        while (detector.det_state.get("preload_started")
               and not detector.det_state.get("preload_done")):
            if _preload_thread.stopping.wait(0.05):
                return
        model = _load_model()
        mode = _model_mode()
        cfg = LIE_MODES.get(mode, {})
        model.predict(
            np.zeros((640, 640, 3), dtype=np.uint8),
            imgsz=cfg.get("imgsz") or (640, 640),
            conf=0.25,
            verbose=False,
            device=resolve_model_device(mode),
        )
        if _preload_thread.stopping.is_set():
            return
        # 服务预加载不改进程级 PyTorch 线程数，避免影响仍在运行的怪物 YOLO。
        # 真正进入测谎时 preload_models() 仍会按原流程配置推理线程。
        lie_live_fusion.preload_models(configure_cpu=False)
        lie_live_fusion.warm_up_models()
        _preload_state.update(
            ready=True,
            error="",
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        _log(f"测谎权重已在后台预热（{_model_path(mode).name}）")
    except Exception as e:  # noqa: BLE001 预热失败不能阻止服务启动
        _preload_state.update(
            ready=False,
            error=f"{type(e).__name__}: {e}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        _log("测谎权重预热失败：" + _preload_state["error"])
    finally:
        _preload_state["done"] = True


def _predict_lie(core, frame, conf):
    model = _load_model()
    cfg = LIE_MODES.get(_model_mode(), {})
    imgsz = cfg.get("imgsz") or core.MODEL_IMGSZ
    return model.predict(frame, imgsz=imgsz, conf=conf, verbose=False,
                         device=resolve_model_device())[0]


def _predict_live_primary(core, frame, conf):
    """Return the raw result plus live selector candidates for one frame."""
    result = _predict_lie(core, frame, conf)
    detections = core.detections_from_result(result)
    selector_detections = _live_selector_detections(
        core, frame, conf, detections)
    return result, detections, selector_detections


def _merge_live_detections(groups, radius=10.0):
    """Merge same-class live detections from multiple model scales."""
    merged = []
    for dets in groups:
        for det in dets:
            if len(det) < 6:
                continue
            cx, cy, width, height = (float(value) for value in det[:4])
            conf, cls = float(det[4]), int(det[5])
            angle = float(det[6]) if len(det) > 6 else 0.0
            aniso = float(det[7]) if len(det) > 7 else 0.0
            mask_index = int(det[8]) if len(det) > 8 else -1
            found = None
            for row in merged:
                if row[5] == cls and math.hypot(cx - row[0], cy - row[1]) <= radius:
                    found = row
                    break
            if found is None:
                merged.append([cx, cy, width, height, conf, cls,
                               angle, aniso, mask_index])
                continue
            x1 = min(found[0] - found[2] / 2.0, cx - width / 2.0)
            y1 = min(found[1] - found[3] / 2.0, cy - height / 2.0)
            x2 = max(found[0] + found[2] / 2.0, cx + width / 2.0)
            y2 = max(found[1] + found[3] / 2.0, cy + height / 2.0)
            if conf > found[4]:
                found[6], found[7], found[8] = angle, aniso, mask_index
            found[0], found[1] = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            found[2], found[3] = x2 - x1, y2 - y1
            found[4] = min(1.0, max(found[4], conf)
                           + 0.25 * min(found[4], conf))
    merged.sort(key=lambda row: -row[4])
    return [tuple(row) for row in merged]


def _live_selector_detections(core, frame, conf, primary_dets):
    """Return selector candidates; PyTorch weights use 640+960 live scales."""
    model = _load_model()
    cfg = LIE_MODES.get(_model_mode(), {})
    configured = cfg.get("imgsz") or (core.MODEL_IMGSZ, core.MODEL_IMGSZ)
    primary_scale = int(configured[0])
    if cfg.get("runtime") != "pytorch" or primary_scale != 640:
        return primary_dets
    groups = [primary_dets]
    try:
        for imgsz in LIVE_MULTI_SCALES:
            if imgsz == primary_scale:
                continue
            result = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False,
                                   device=resolve_model_device())[0]
            groups.append(core.detections_from_result(result))
    except Exception:  # noqa: BLE001 - live tracking falls back to the primary scale
        return primary_dets
    return _merge_live_detections(groups)


def _benchmark_frame():
    """取一帧与真实测谎同尺寸的画面；没有抓屏时退回合成图，保证纯推理可比。"""
    frame = screen.grabber.snapshot()
    if frame is None or not getattr(frame, "size", 0):
        rng = np.random.default_rng(0)
        return (rng.integers(20, 120, (TRACK_H, TRACK_W, 3),
                             dtype=np.uint8), "synthetic")
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = GAME_LIE_ROI
    sx, sy = w / RECORD_W, h / RECORD_H
    crop = frame[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
    if crop.size == 0:
        crop = frame
    if crop.shape[:2] != (TRACK_H, TRACK_W):
        crop = cv2.resize(crop, (TRACK_W, TRACK_H),
                          interpolation=cv2.INTER_AREA)
    return crop, "game"


def benchmark_model(mode=None, seconds=10.0):
    """采集若干秒的真实推理耗时，给出平均帧率与波动（P5~P95）。"""
    with _state_lock:
        if _state["running"]:
            return {"ok": False, "error": "测谎运行中不能测帧率"}
        if _state.get("bench_running"):
            return {"ok": False, "error": "帧率检测正在进行中"}
    if not _bench_lock.acquire(blocking=False):
        return {"ok": False, "error": "帧率检测正在进行中"}
    try:
        mode = _normalise_lie_mode(mode or _model_mode())
        seconds = max(3.0, min(10.0, float(seconds or 10.0)))
        with _state_lock:
            _state["bench_running"] = True
        _suspend_bot_and_detector()
        try:
            core = _load_track_core()
            model = _load_model_for_mode(mode)
            dev = resolve_model_device(mode)
            cfg = LIE_MODES.get(mode, {})
            imgsz = cfg.get("imgsz") or core.MODEL_IMGSZ
            frame, source = _benchmark_frame()
            # 预热两次，排除首次加载/显存分配的一次性开销。
            for _ in range(2):
                model.predict(frame, imgsz=imgsz, conf=LIVE_DET_CONF,
                              verbose=False, device=dev)[0]
            dts = []
            t_end = time.perf_counter() + seconds
            while time.perf_counter() < t_end:
                t0 = time.perf_counter()
                model.predict(frame, imgsz=imgsz, conf=LIVE_DET_CONF,
                              verbose=False, device=dev)[0]
                dts.append((time.perf_counter() - t0) * 1000.0)
            if not dts:
                return {"ok": False, "error": "没有采集到有效推理帧"}
            arr = np.asarray(dts, dtype=float)
            total_s = float(arr.sum() / 1000.0)
            avg_ms = float(arr.mean())
            p05_ms, p95_ms = (float(v) for v in np.percentile(arr, [5, 95]))
            p05_fps = 1000.0 / p95_ms
            p95_fps = 1000.0 / p05_ms
            return {
                "ok": True,
                "mode": mode,
                "label": cfg.get("label") or mode,
                "device": str(dev),
                "seconds": round(total_s, 2),
                "frames": len(dts),
                "avg_fps": round(len(dts) / total_s, 1),
                "avg_ms": round(avg_ms, 1),
                "min_fps": round(1000.0 / float(arr.max()), 1),
                "max_fps": round(1000.0 / float(arr.min()), 1),
                "p05_fps": round(p05_fps, 1),
                "p95_fps": round(p95_fps, 1),
                "fluctuation_fps": round(max(0.0, (p95_fps - p05_fps) / 2.0), 1),
                "std_ms": round(float(arr.std()), 1),
                "frame_source": source,
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"帧率检测失败：{type(e).__name__}: {e}"}
        finally:
            _restore_bot_and_detector()
            priority.release("lie")
    finally:
        with _state_lock:
            _state["bench_running"] = False
        _bench_lock.release()


def set_background_resource_control(suspend, resume):
    """Inject the application-service suspend/resume pair from server wiring."""
    global _background_resource_suspend, _background_resource_resume
    _background_resource_suspend = suspend if callable(suspend) else None
    _background_resource_resume = resume if callable(resume) else None


def _suspend_background_resources():
    with _state_lock:
        if _background_resource_state["suspended"]:
            return list(_background_resource_state["resources"])
    callback = _background_resource_suspend
    if callback is None:
        return []
    try:
        resources = list(callback() or [])
    except Exception as e:  # noqa: BLE001 部分资源可能已经停止，仍需继续测谎并恢复
        resources = []
        error = f"{type(e).__name__}: {e}"
        _log("停止后台服务时出现错误：" + error)
    else:
        error = ""
    with _state_lock:
        _background_resource_state.update(
            suspended=True, resources=resources, error=error)
    if resources:
        _log("已停止后台线程：" + ", ".join(resources))
    return resources


def _resume_background_resources():
    with _state_lock:
        if not _background_resource_state["suspended"]:
            return []
    callback = _background_resource_resume
    error = ""
    resumed = []
    if callback is not None:
        try:
            resumed = list(callback() or [])
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
            _log("恢复后台服务时出现错误：" + error)
    with _state_lock:
        if error:
            _background_resource_state["error"] = error
        else:
            _background_resource_state.update(
                suspended=False, resources=[], error="")
    if resumed:
        _log("已恢复后台线程：" + ", ".join(resumed))
    return resumed


def _suspend_bot_and_detector(suspend_services=True):
    with _state_lock:
        try:
            cfg, _ = botrun.game_bot.snapshot()
        except Exception:
            cfg = {}
        _state["bot_was_on"] = bool(cfg.get("on"))
        if _state["bot_was_on"]:
            botrun.game_bot.set_on(False, source="lie:pause")
            _log("已暂停挂机（鼠标跟随期间不能按键）")
        _state["auto_supply_was_on"] = bool(cfg.get("auto_supplies"))
        if _state["auto_supply_was_on"]:
            botrun.game_bot.set_auto_supplies(False)
            _log("已暂停自动补给（鼠标跟随期间不能按键）")
        _state["pick_was_on"] = bool(cfg.get("pick"))
        _state["detector_was_on"] = bool(detector.det_state["enabled"])
        if _state["detector_was_on"]:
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
        priority.acquire("lie", 100)
    # _state_lock 是不可重入锁，而 _suspend_background_resources 自己也会
    # 取这把锁。必须在释放锁后再停后台资源，否则挂机/检测帧率会永远卡在
    # “已暂停怪物识别”之后，恢复代码也永远执行不到。
    if suspend_services:
        _suspend_background_resources()


def _restore_bot_and_detector(restore_bot=True):
    with _restore_lock:
        _restore_bot_and_detector_locked(restore_bot)


def _resume_monster_detector() -> bool:
    """Resume YOLO once, independently of the slower post-run cleanup."""
    with _state_lock:
        was_det = bool(_state["detector_was_on"])
        already_on = bool(detector.det_state["enabled"])
    if not was_det or already_on:
        return False
    detector.ensure_enabled()
    _log("已恢复怪物识别")
    return True


def _restore_bot_and_detector_locked(restore_bot):
    with _state_lock:
        was_bot = _state["bot_was_on"]
        was_supply = _state["auto_supply_was_on"]
        was_pick = _state["pick_was_on"]
    _resume_background_resources()
    _resume_monster_detector()
    if was_supply and restore_bot:
        botrun.game_bot.set_auto_supplies(True)
        _log("已恢复自动补给")
    if was_bot and restore_bot:
        # 测谎结束后把挂机切回测谎前的状态（测谎开始前是开的就继续开）。
        botrun.game_bot.set_on(True, source="lie:resume")
        _log("已恢复挂机")
        if not was_supply:
            # 开启挂机会默认带出自动补给；测谎前它是关着的就关回去。
            botrun.game_bot.set_auto_supplies(False)
    if restore_bot and (was_bot or was_supply):
        # 两个总开关打开时都会把拾取一起打开，这里再还原测谎前的拾取状态。
        cfg, _ = botrun.game_bot.snapshot()
        if cfg.get("pick") != was_pick:
            botrun.game_bot.update_cfg({"pick": was_pick}, save=False)


def _stop_farm_scripts():
    """测谎失败后停掉 WebUI 里所有会自动按键的任务。"""
    try:
        cfg, _ = botrun.game_bot.snapshot()
        if cfg.get("on"):
            botrun.game_bot.set_on(False, source="lie:pause")
        if cfg.get("auto_supplies"):
            botrun.game_bot.set_auto_supplies(False)
        botrun.game_bot.release_all()
        _log("已停止自动打怪和自动补给并释放按键")
    except Exception as e:                                  # noqa: BLE001
        _log("停止自动打怪失败：" + type(e).__name__ + ": " + str(e))
    try:
        from navui import feature as navfeature
        if not getattr(navfeature, "available", False) or navfeature.navdbg is None:
            return
        dbg = navfeature.navdbg.dbg
        with dbg.lock:
            if (getattr(dbg, "auto_run", False) or getattr(dbg, "mode", "idle") != "idle"
                    or getattr(dbg, "_auto_next", False)):
                dbg._halt("测谎失败，停止挂机脚本")
                dbg.auto_run = False
                dbg._auto_next = False
                dbg.settle_deadline = 0.0
                dbg.settle_until = 0.0
                _log("已停止自动寻路并释放按键")
    except Exception as e:                                  # noqa: BLE001
        _log("停止自动寻路失败：" + type(e).__name__ + ": " + str(e))


# ---------------- 结束对话框：识别 end.png 并点掉确认按钮 ----------------
_end_tpl_cache = None


# 读入 end.png，按需要转灰度；读不到返回 None。
def _end_template(gray=True):
    global _end_tpl_cache
    if _end_tpl_cache is None:
        tpl = cv2.imread(str(END_TEMPLATE))
        if tpl is None:
            return None
        _end_tpl_cache = tpl
    if gray:
        return cv2.cvtColor(_end_tpl_cache, cv2.COLOR_BGR2GRAY)
    return _end_tpl_cache


# 全屏找结束对话框。命中返回 (确认按钮绝对坐标, 匹配分)，否则 None。
def _match_end_dialog_frame(img):
    tpl_color = _end_template(gray=False)
    if tpl_color is None:
        return None
    tpl_gray = cv2.cvtColor(tpl_color, cv2.COLOR_BGR2GRAY)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best = None
    # DPI 缩放会让对话框在屏幕上变大/变小，多试几档模板缩放。
    for scale in (1.0, 0.667, 0.8, 1.25, 1.5):
        th = max(24, int(tpl_gray.shape[0] * scale))
        tw = max(24, int(tpl_gray.shape[1] * scale))
        if th >= g.shape[0] or tw >= g.shape[1]:
            continue
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        t = cv2.resize(tpl_gray, (tw, th), interpolation=interp)
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            best = (score, loc, tw, th)
    if best is None or best[0] < END_MATCH_THRESH:
        return None
    score, (x, y), tw, th = best
    sub = img[y:y + th, x:x + tw]
    # 确认按钮是右下角的橙色高亮块：在模板右下 40% 区域内找同色像素质心。
    qy, qx = int(th * 0.6), int(tw * 0.6)
    roi_btn = sub[qy:, qx:]
    b, gr, r = (roi_btn[:, :, 0].astype(int),
                roi_btn[:, :, 1].astype(int),
                roi_btn[:, :, 2].astype(int))
    mask = (r > 140) & (r - b > 40) & (gr > 90)
    ys, xs = np.where(mask)
    if len(xs) < END_ORANGE_MIN:      # 没有橙色确认按钮，基本就是误匹配
        return None
    cx = x + qx + int(xs.mean())
    cy = y + qy + int(ys.mean())
    return (cx, cy), score


def _match_end_dialog(sct, mon):
    img = np.asarray(sct.grab(mon))[:, :, :3]
    return _match_end_dialog_frame(img)


def _frame_to_screen_point(x, y, frame):
    """把识别帧里的点换算回屏幕绝对坐标，用来点结束对话框。"""
    region = _frame_screen_region(frame)
    if not region or frame is None:
        return int(x), int(y)
    h, w = frame.shape[:2]
    if not w or not h:
        return int(x), int(y)
    return (int(round(region["left"] + x * region["width"] / w)),
            int(round(region["top"] + y * region["height"] / h)))


# ---------------- 失败画面：识别 die_failed.png ----------------
_fail_tpl_cache = None


def _as_bgr(img):
    """统一成三通道 BGR，供失败模板匹配使用。"""
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr[:, :, :3]


def _fail_volatile_mask(img):
    """标记会移动或不固定的亮色图案，匹配时从帧和模板中一起排除。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    light = ((hsv[:, :, 2] >= FAIL_LIGHT_V_MIN)
             & (hsv[:, :, 1] <= FAIL_LIGHT_S_MAX))
    red = (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
           & (hsv[:, :, 1] >= FAIL_RED_S_MIN)
           & (hsv[:, :, 2] >= FAIL_RED_V_MIN))
    mask = (light | red).astype(np.uint8)
    kernel = np.ones((FAIL_VOLATILE_DILATE, FAIL_VOLATILE_DILATE), np.uint8)
    return cv2.dilate(mask, kernel)


def _load_fail_template():
    global _fail_tpl_cache
    if _fail_tpl_cache is None:
        raw = cv2.imread(str(FAIL_TEMPLATE), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError("读不到失败模板 " + str(FAIL_TEMPLATE))
        if raw.ndim == 2:
            tpl = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            mask = np.full(raw.shape, 255, np.uint8)
        else:
            tpl = _as_bgr(raw).copy()
            if raw.shape[2] == 4:
                mask = raw[:, :, 3].copy()
            else:
                mask = np.full(raw.shape[:2], 255, np.uint8)
        if int(mask.max()) <= 1:
            mask = (mask * 255).astype(np.uint8)
        _fail_tpl_cache = (tpl, mask, _fail_volatile_mask(tpl))
    return _fail_tpl_cache


def _masked_fail_score(img, tpl, mask):
    """同尺寸时直接算带遮罩归一化相关，避免整幅 matchTemplate 的开销。"""
    valid = mask > 0
    if int(valid.sum()) < int(mask.size * FAIL_MIN_VALID_RATIO):
        return None
    if img.shape[:2] == tpl.shape[:2]:
        a = tpl[valid].astype(np.int64)
        b = img[valid].astype(np.int64)
        denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
        if denom <= 0:
            return None
        return float((a * b).sum()) / denom
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCORR_NORMED, mask=mask)
    score = float(res.max())
    return score if math.isfinite(score) else None


def _match_full_fail_frame(img, tpl, mask, tpl_volatile):
    """整屏模板：只比较 PNG alpha 标记为有效且不是动态亮色图案的像素。"""
    h, w = img.shape[:2]
    th, tw = tpl.shape[:2]
    if abs(tw / float(th) - w / float(h)) > 0.06:
        return None
    if (tw, th) != (w, h):
        interp = cv2.INTER_AREA if tw > w or th > h else cv2.INTER_LINEAR
        tpl = cv2.resize(tpl, (w, h), interpolation=interp)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        tpl_volatile = cv2.resize(tpl_volatile, (w, h),
                                  interpolation=cv2.INTER_NEAREST)
    img_volatile = _fail_volatile_mask(img)
    effective = np.where((mask > 0) & (img_volatile == 0)
                         & (tpl_volatile == 0), 255, 0).astype(np.uint8)
    score = _masked_fail_score(img, tpl, effective)
    if score is None or score < FAIL_MATCH_THRESH:
        return None
    # 大面积黑底本身容易得到高分，再用有效区域内的亮像素误差复核。
    probe = (effective > 0) & (tpl.max(axis=2) > 18)
    if bool(probe.any()):
        mean_diff = float(cv2.absdiff(img, tpl).mean(axis=2)[probe].mean())
        if mean_diff > FAIL_INFO_DIFF_MAX:
            return None
    return round(score, 3)


def _match_small_fail_frame(img, tpl):
    """兼容旧的小图模板，保留多尺度匹配和黄色文字检查。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
    th0, tw0 = tg.shape
    best = None
    for scale in DET_SCALES:
        th, tw = int(th0 * scale), int(tw0 * scale)
        if th >= g.shape[0] or tw >= g.shape[1]:
            continue
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        t = cv2.resize(tg, (tw, th), interpolation=interp)
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            best = (float(score), loc, tw, th)
    if best is None or best[0] < FAIL_MATCH_THRESH:
        return None
    score, (x, y), tw, th = best
    sub = img[y:y + th, x:x + tw]
    hsv = cv2.cvtColor(sub[int(th * 0.55):], cv2.COLOR_BGR2HSV)
    yellow = ((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 36)
              & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 140))
    need = max(FAIL_YELLOW_MIN, int(tw * th * 0.0012))
    if int(yellow.sum()) < need:
        return None
    return round(score, 3)


def _match_fail_screen_frame(img):
    """当前完整游戏帧是不是失败画面，返回匹配分，否则 None。"""
    try:
        img = _as_bgr(img)
        if img is None or min(img.shape[:2]) < 120:
            return None
        tpl, mask, tpl_volatile = _load_fail_template()
        th, tw = tpl.shape[:2]
        if tw >= FAIL_FULL_MIN_W and th >= FAIL_FULL_MIN_H:
            return _match_full_fail_frame(img, tpl, mask, tpl_volatile)
        return _match_small_fail_frame(img, tpl)
    except Exception:  # noqa: BLE001
        return None

def _stop_movers_before_confirm(mover=None):
    """确认弹框点击前先释放鼠标控制，等跟随线程真正退出。"""
    if mover is not None:
        try:
            mover.pause()
        except Exception as e:                              # noqa: BLE001
            _log("确认点击前暂停鼠标跟随失败："
                 + type(e).__name__ + ": " + str(e))
        try:
            mover.stop()
        except Exception as e:                              # noqa: BLE001
            _log("确认点击前停止鼠标跟随失败："
                 + type(e).__name__ + ": " + str(e))
    _stop_all_movers()
    # CH9329 串口按帧发送，留出时间让跟随线程最后一帧排空。
    time.sleep(0.1)


def _confirm_click_cancelled():
    """Esc 释放鼠标后，自动确认流程不能再发送任何鼠标输入。"""
    if not _mouse_release_was_requested():
        return False
    _log("Esc 已释放鼠标，跳过结束对话框自动点击")
    return True


# 把鼠标移过去点一下左键，严格复用界面选中的全局出口。
def _click_confirm(x, y, frame_point=None, frame_size=None):
    sender = _input_sender()
    if sender is None or not hasattr(sender, "mouse_button"):
        raise RuntimeError("全局键鼠出口尚未初始化")
    width, height = _primary_screen_size()
    route = sender.mouse_move_abs(int(x), int(y), width, height)
    time.sleep(0.08)
    pressed = False
    try:
        sender.mouse_button(True)
        pressed = True
        time.sleep(0.08)
    finally:
        if pressed:
            sender.mouse_button(False)
    try:
        from runtime import partyinvite
        partyinvite.park_cursor((int(x), int(y)))
    except Exception as e:  # noqa: BLE001
        _log("确认点击后光标归位失败：" + type(e).__name__ + ": " + str(e))
    frame_text = "frame=" + str(frame_point) + " frame_size=" + str(frame_size)
    _log("结束对话框确认点击 screen=(" + str(int(x)) + "," + str(int(y)) + ") "
         + frame_text + " " + _mouse_output_log(route))

def _end_dialog_click_points(hit, roi, frame_roi):
    """把结束对话框命中点换算成屏幕坐标和取证帧坐标。"""
    (cx, cy), _score = hit
    screen_point = (roi["left"] + cx * roi["width"] / TRACK_W,
                    roi["top"] + cy * roi["height"] / TRACK_H)
    frame_point = (frame_roi[0] + cx * frame_roi[2] / TRACK_W,
                   frame_roi[1] + cy * frame_roi[3] / TRACK_H)
    return screen_point, frame_point


@lie_live_fusion.pause_gc_collection
def _track_loop(abs_box, force=False, skip_start_wait=False,
                wait_for_shape=False, start_box=None):
    mover = None
    sct = None
    recorder = None
    recorder_stop = threading.Event()
    latest_meta = {}
    recorder_roi = {"value": (0, 0, TRACK_W, TRACK_H)}
    finish = {"result": "stopped", "reason": "前端/服务停止"}
    track_stats = {"frames": 0, "init": 0, "track": 0, "coast": 0, "lost": 0,
                   "det": 0}
    try:
        with _state_lock:
            _state["stage"] = "loading"
        sct = mss.mss()
        game_frame = screen.grabber.snapshot()
        _, frame_roi, roi = _tracking_capture(
            game_frame, abs_box, window.screen_region())
        source_shape = game_frame.shape
        fallback_region = window.screen_region()
        record_roi = (0, 0, game_frame.shape[1], game_frame.shape[0])
        recorder_roi["value"] = list(record_roi)
        _set_debug_session_info(roi=[roi["left"], roi["top"],
                                     roi["width"], roi["height"]],
                                source_size=[game_frame.shape[1],
                                             game_frame.shape[0]],
                                source_roi=list(frame_roi),
                                capture_roi=list(record_roi),
                                record_size=[RECORD_W, RECORD_H],
                                track_size=[TRACK_W, TRACK_H],
                                preview_fps=screen.grabber.capture_fps,
                                abs_box=abs_box)
        latest_meta.clear()
        latest_meta.update({
            "state": "entered",
            "pos": None,
            "pos_raw": None,
            "source_size": [game_frame.shape[1], game_frame.shape[0]],
            "source_roi": list(frame_roi),
            "capture_roi": list(record_roi),
            "record_size": [RECORD_W, RECORD_H],
        })
        if _save_frames_allowed():
            recorder = _FrameRecorder(latest_meta, recorder_roi,
                                      source_shape, recorder_stop)
            recorder.start()
            _log(f"取证录制已启动：目标 {DEBUG_RECORD_FPS} FPS（模型加载前开始）")
        else:
            _log("测谎过程截图保存已关闭：本局不写取证帧")

        # 取证线程和首帧已经就位，再停止识别、导航等后台消费者。共享抓屏
        # 线程必须保留：game_shot 模式下测谎和录像都直接消费它的最新帧。
        _suspend_background_resources()

        # 取证必须从测谎启动瞬间开始。模型/core 加载失败也要留下失败前的过程帧，
        # 所以录制线程先启动，再做可能失败或耗时的加载。
        core = _load_track_core()
        model = _load_model()
        _log("测谎模型已加载 " + WEIGHTS.name)
        lie_live_fusion.preload_models()
        lie_live_fusion.warm_up_models()
        _log("测谎在线融合模型已加载并预热")

        if force or skip_start_wait:
            # 跳过 start.png 等待，直接进入测谎跟踪/逐帧取证。
            reason = "手动强制触发" if force else "检测到测谎白色图形"
            _log(reason + "：跳过开始画面等待，直接进入跟踪取证")
            _debug_event(reason + "（跳过开始画面）")
        else:
            with _state_lock:
                _state["stage"] = "waiting_start"
            latest_meta["state"] = "waiting_start"
            _log("等待开始对话框消失，期间不接管鼠标")
            _debug_event("等待开始对话框消失")
            waited = _wait_start_dialog_gone(
                frame_roi, source_shape, fallback_region, sct)
            if waited != "gone":
                if waited == "fail":
                    score = _match_fail_screen_frame(
                        screen.grabber.snapshot())
                    _debug_event(f"检测到失败画面 score={score}")
                    _log(f"检测到失败画面（score={score}），测谎失败")
                    finish = {"result": "fail", "reason": "检测到失败画面"}
                elif waited == "timeout":
                    finish = {"result": "fail", "reason": "开始对话框一直没消失"}
                else:
                    finish = {"result": "stopped", "reason": "前端/服务停止"}
                _log("鼠标接管未启动：等待开始对话框返回 " + str(waited)
                     + "，本局未创建鼠标跟随线程")
                return
            _debug_event("开始对话框消失")
        if wait_for_shape:
            with _state_lock:
                _state["stage"] = "waiting_shape"
            latest_meta["state"] = "waiting_shape"
            _log("已进入测谎模式，等待白色图形出现后开始计时和跟踪")
            _debug_event("等待白色图形")
            waited = _wait_lie_shape(
                frame_roi, source_shape, fallback_region, sct)
            if waited != "found":
                if waited == "fail":
                    finish = {"result": "fail", "reason": "等待图形时检测到失败画面"}
                elif waited == "timeout":
                    finish = {"result": "fail", "reason": "白色图形一直没出现"}
                else:
                    finish = {"result": "stopped", "reason": "前端/服务停止"}
                _log("鼠标接管未启动：等待白色图形返回 " + str(waited)
                     + "，本局未创建鼠标跟随线程")
                return
            _debug_event("白色图形出现")
            if start_box is None:
                start_box = _wait_shape_box
        latest_meta["state"] = "tracking"

        # 模型加载/等待弹窗期间用户可能又切到别的窗口。接管鼠标前再确认
        # 一次前台，避免把点击送到错误的程序。
        focus_ok, focus_msg = _focus_game_for_lie()
        if not focus_ok:
            message = "游戏窗口前置失败: " + focus_msg
            finish = {"result": "error", "reason": message}
            _log("鼠标接管未启动：" + message)
            with _state_lock:
                _state["error"] = message
            return
        _log("鼠标接管前已确认游戏窗口在前台：" + focus_msg)

        current_region = _frame_screen_region(game_frame, fallback_region)
        roi = _screen_roi_from_frame(frame_roi, source_shape, current_region)
        sx = roi["width"] / TRACK_W
        sy = roi["height"] / TRACK_H
        initial_target = None
        if start_box is not None:
            initial_target = _track_target_from_frame_box(start_box, frame_roi)
        mover = _SmoothMouse(roi["left"], roi["top"], sx, sy,
                             initial_target=initial_target)
        preview_fps = screen.grabber.capture_fps
        if preview_fps <= 0:
            preview_fps = 1.0 / max(screen.grabber.interval, 1e-3)
        # 推理循环的帧率由实际耗时估计，不拿预览抓屏帧率当推理帧率。
        fps = max(1.0, float(core.TRACK_FPS))
        trk = core.YoloTracker(fps=fps)
        fusion = lie_live_fusion.LiveLieFusion(
            start=initial_target or VITERBI_START,
            params=LIVE_STREAM_PARAMS,
        )
        contour_lock = _MaskContourLock()
        _log("实时测谎目标选择：主检测 + v2style 时序、六路因果 beam 与双框回正融合")
        _set_debug_session_info(track_fps=fps, preview_fps=preview_fps)
        with _state_lock:
            _state["stage"] = "tracking"
            _state["roi"] = [roi["left"], roi["top"], roi["width"], roi["height"]]
            _state["roi_frame"] = [round(float(v), 1) for v in frame_roi]
        _log("测谎小游戏区域就绪，鼠标跟随开始 roi=" + str(roi["left"]) + ","
             + str(roi["top"]) + " " + str(roi["width"]) + "x" + str(roi["height"])
             + "（Esc 释放鼠标控制）")
        last_frame_ts = screen.grabber.stamp()
        prev = time.perf_counter()
        t_stat, n_frame, n_det = time.time(), 0, 0
        t_end_check = 0.0
        end_hits = 0
        fail_hits = 0
        confirm_pending = False
        confirm_cancelled = False
        confirm_clicks = 0
        last_confirm_click = 0.0
        lost_since = None
        live_pos = None
        live_vel = (0.0, 0.0)
        last_select = time.monotonic()
        first_target_pending = True
        while not _stop_track.is_set():
            if screen.grabber.mode == "debug_frames":
                if not screen.grabber.wait_fresh(last_frame_ts, timeout=0.1):
                    continue
                last_frame_ts = screen.grabber.stamp()
            frame = _capture_tracking_frame(
                frame_roi, source_shape, fallback_region, sct)
            current_region = _frame_screen_region(game_frame, fallback_region)
            roi = _screen_roi_from_frame(frame_roi, source_shape, current_region)
            recorder_roi["value"] = [0, 0, game_frame.shape[1], game_frame.shape[0]]
            mover.set_mapping(roi["left"], roi["top"],
                              roi["width"] / TRACK_W,
                              roi["height"] / TRACK_H)
            if confirm_pending:
                if not confirm_cancelled and _confirm_click_cancelled():
                    confirm_cancelled = True
                    _debug_event("Esc 取消自动确认")
                confirm_now = time.monotonic()
                if confirm_now - last_confirm_click < END_CONFIRM_RETRY_S:
                    time.sleep(0.05)
                    continue
                still_visible = None if force else _match_end_dialog_frame(frame)
                if still_visible is None:
                    _debug_event("结束对话框已消失")
                    _log("结束对话框已消失，确认点击共 " + str(confirm_clicks) + " 次")
                    finish = {"result": "success",
                              "reason": "检测到结束对话框并确认关闭"}
                    break
                if confirm_cancelled:
                    last_confirm_click = confirm_now
                    continue
                (cx, cy), score = still_visible
                (ax, ay), (fx, fy) = _end_dialog_click_points(
                    still_visible, roi, frame_roi)
                _log("结束对话框仍然存在，继续点击确认 第 "
                     + str(confirm_clicks + 1) + " 次 score="
                     + format(score, ".2f"))
                _click_confirm(
                    ax, ay, (fx, fy),
                    (game_frame.shape[1], game_frame.shape[0]))
                confirm_clicks += 1
                last_confirm_click = confirm_now
                continue
            if time.time() - t_end_check >= 0.5:
                t_end_check = time.time()
                if force:
                    # 手动测试：跳过失败/结束画面自动停止，一直逐帧取证到手动停止。
                    fail_score = None
                else:
                    fail_score = _match_fail_screen_frame(
                        screen.grabber.snapshot())
                if fail_score is not None:
                    fail_hits += 1
                    if fail_hits >= FAIL_CONFIRM_HITS:
                        _debug_event(f"检测到失败画面 score={fail_score}")
                        _log(f"检测到失败画面（score={fail_score}），测谎失败")
                        finish = {"result": "fail", "reason": "检测到失败画面"}
                        break
                else:
                    fail_hits = 0
                hit = None if force else _match_end_dialog_frame(frame)
                if hit:
                    end_hits += 1
                    if end_hits >= END_CONFIRM_HITS:
                        (cx, cy), score = hit
                        (ax, ay), (fx, fy) = _end_dialog_click_points(
                            hit, roi, frame_roi)
                        _debug_event(f"结束对话框确认 score={score:.2f}")
                        confirm_pending = True
                        end_hits = 0
                        if _confirm_click_cancelled():
                            confirm_cancelled = True
                            confirm_clicks = 0
                            _debug_event("Esc 取消自动确认")
                        else:
                            _log(f"检测到结束对话框（score={score:.2f}），点击确认后复查")
                            _stop_movers_before_confirm(mover)
                            _click_confirm(
                                ax, ay, (fx, fy),
                                (game_frame.shape[1], game_frame.shape[0]))
                            confirm_clicks = 1
                        last_confirm_click = time.monotonic()
                        continue
                else:
                    end_hits = 0
            detect_frame = lie_reticle.prepare_live_detection_frame(
                fusion, frame)
            primary_output, v2style = fusion.predict_primary_and_temporal(
                frame,
                lambda: _predict_live_primary(
                    core, detect_frame, LIVE_DET_CONF),
            )
            res, dets, selector_frame_dets = primary_output
            if (contour_lock.locked and contour_lock.frames >= 8
                    and live_pos is not None):
                predicted = (live_pos[0] + live_vel[0],
                             live_pos[1] + live_vel[1])
                matched = contour_lock.match_candidate(
                    res, dets, predicted, detect_frame)
                tracker_dets = [matched] if matched is not None else []
            else:
                tracker_dets = [det for det in dets
                                if int(det[5]) in (0, 1)]
            # 生产跟踪与两个验证入口共用同一套六路在线融合；轮廓锁只影响
            # YoloTracker 的旋转/掩码辅助元数据，不改变融合输入。
            fusion_result = fusion.update(selector_frame_dets, v2style)
            selected = fusion_result.selected
            trk.update(tracker_dets)
            if contour_lock.locked:
                contour_lock.frames += 1
            else:
                contour_lock.capture(res, dets, live_pos)
            _publish_locked_contour(contour_lock, live_pos, trk.angle,
                                    frame_roi, source_shape)
            new_pos = fusion_result.target
            if selected is not None:
                last_select = time.monotonic()
                st = "track"
            else:
                st = "coast" if live_pos is not None else "init"
            if live_pos is not None:
                live_vel = (new_pos[0] - live_pos[0],
                            new_pos[1] - live_pos[1])
            live_pos = new_pos
            if selected is not None and first_target_pending:
                first_target_pending = False
                mover.snap_to(live_pos[0], live_pos[1])
            if time.monotonic() - last_select > 3.0:
                st = "lost"
            track_stats["frames"] += 1
            track_stats[st] = track_stats.get(st, 0) + 1
            track_stats["det"] += len(dets)
            mover.set_target(live_pos[0], live_pos[1])
            now = time.perf_counter()
            dt = max(1e-3, now - prev)
            prev = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
            trk.set_fps(fps)
            _set_debug_session_info(track_fps=round(fps, 1))
            mouse_status = mover.control_status()
            pos_raw = ([roi["left"] + live_pos[0] * roi["width"] / TRACK_W,
                        roi["top"] + live_pos[1] * roi["height"] / TRACK_H]
                       if live_pos is not None else None)
            if live_pos is not None and game_frame is not None:
                frame_x = frame_roi[0] + live_pos[0] * frame_roi[2] / TRACK_W
                frame_y = frame_roi[1] + live_pos[1] * frame_roi[3] / TRACK_H
                _publish_mouse_point(frame_x, frame_y,
                                     game_frame.shape[1], game_frame.shape[0])
            with _state_lock:
                _state["fps"] = round(fps, 1)
                _state["pos"] = ([round(float(live_pos[0]), 1),
                                  round(float(live_pos[1]), 1)]
                                 if live_pos is not None else None)
                _state["tracker_state"] = st
                _state["roi"] = [round(roi["left"], 1), round(roi["top"], 1),
                                 round(roi["width"], 1), round(roi["height"], 1)]
                _state["mouse_control"] = mouse_status.get("state", "unknown")
                _state["mouse_enabled"] = bool(mouse_status.get("enabled"))
                _state["mouse_actual"] = mouse_status.get("actual")
                _state["mouse_target"] = mouse_status.get("target")
                _state["mouse_set_ok"] = int(mouse_status.get("set_ok") or 0)
                _state["mouse_error"] = mouse_status.get("last_error") or ""
            latest_meta.clear()
            latest_meta.update({
                "method": "viterbi_stream",
                "state": st,
                "pos": ([round(float(live_pos[0]), 1), round(float(live_pos[1]), 1)]
                        if live_pos is not None else None),
                "pos_raw": ([round(float(v), 1) for v in pos_raw]
                            if pos_raw is not None else None),
                "source_size": [game_frame.shape[1], game_frame.shape[0]],
                "source_roi": list(frame_roi),
                "capture_roi": [0, 0, game_frame.shape[1], game_frame.shape[0]],
                "record_size": [RECORD_W, RECORD_H],
                "screen_roi": [round(roi["left"], 1), round(roi["top"], 1),
                               round(roi["width"], 1), round(roi["height"], 1)],
                "infer_fps": round(fps, 1),
                "det_count": len(dets),
                "dets": [[round(float(v), 2) for v in d] for d in dets],
                "spin": round(float(trk.spin), 3),
                "axis_angle": (round(float(trk.angle), 3)
                               if trk.angle is not None else None),
                "mouse": mouse_status,
            })
            n_frame += 1
            n_det += len(dets)
            if time.time() - t_stat >= 2.0:
                _log("跟踪 " + str(st) + " pos=" + str(_state["pos"])
                     + " det=" + format(n_det / max(1, n_frame), ".1f") + "/帧"
                     + " 鼠标 " + _mouse_status_text(mouse_status))
                t_stat, n_frame, n_det = time.time(), 0, 0
            if st == "lost":
                if lost_since is None:
                    lost_since = time.time()
                    _debug_event("目标丢失")
                elif not force and time.time() - lost_since >= AUTO_STOP_LOST_S:
                    _log("目标连续丢失，自动停止")
                    _debug_event("自动停止前")
                    finish = {"result": "fail", "reason": "目标连续丢失"}
                    break
            else:
                lost_since = None
    except Exception as e:
        msg = type(e).__name__ + ": " + str(e)
        _debug_event("测谎失败：" + msg)
        finish = {"result": "error", "reason": "测谎失败：" + msg}
        with _state_lock:
            _state["error"] = msg
            _state["stage"] = "error"
        _log("测谎失败：" + msg)
    finally:
        outcome = finish.get("result")
        if outcome in ("success", "fail", "error"):
            _record_outcome("success" if outcome == "success" else "failure")
        stop_alarm()
        # 测谎推理已经结束。先把推理线程设置还给怪物检测并唤醒它，再做
        # 取证收尾；录像线程 join/落盘和旧 mover 清理不再挡住 YOLO 恢复。
        lie_live_fusion.restore_cpu_inference()
        _resume_background_resources()
        _resume_monster_detector()
        _push_ui_notice("测谎结束")
        if recorder is not None:
            recorder_stop.set()
            recorder.join(timeout=1.0)
        frames = int(track_stats["frames"])
        track_frames = int(track_stats.get("track", 0))
        det_avg = track_stats["det"] / max(1, frames)
        track_summary = {
            "frames": frames,
            "track": track_frames,
            "coast": int(track_stats.get("coast", 0)),
            "lost": int(track_stats.get("lost", 0)),
            "init": int(track_stats.get("init", 0)),
            "det_avg": round(det_avg, 2),
            "track_rate": round(100.0 * track_frames / max(1, frames), 2),
        }
        _set_debug_session_info(track_summary=track_summary)
        _log("调试跟踪汇总 有效跟踪 " + str(track_frames) + "/" + str(frames)
             + " (" + format(track_summary["track_rate"], ".1f") + "%)"
             + " 丢失=" + str(track_summary["lost"])
             + " coast=" + str(track_summary["coast"])
             + " 检测均值=" + format(det_avg, ".1f") + "/帧")
        _flush_debug_session(finish["result"], finish["reason"])
        if mover is not None:
            _log("鼠标跟随结束汇总 " + _mouse_status_text(mover.control_status()))
        _stop_all_movers()          # 连残留的旧 mover 一起停，别只停当前这个
        if sct:
            sct.close()
        with _state_lock:
            _state["running"] = False
            _state["stage"] = "error" if _state["stage"] == "error" else "idle"
            _state["pos"] = None
            _state["fps"] = 0.0
            _state["tracker_state"] = ""
            _state["roi"] = None
            _state["roi_frame"] = None
            _state["mouse_control"] = "inactive"
            _state["mouse_enabled"] = False
            _state["mouse_actual"] = None
            _state["mouse_target"] = None
            _state["mouse_set_ok"] = 0
            _state["mouse_error"] = ""
            _state["forced"] = False
            _state["last_stop"] = time.time()
            _state["cooldown_until"] = time.time() + COOLDOWN_S
            failed = finish["result"] in ("fail", "error")
            stop_farm = failed and _state["stop_bot_on_fail"]
            if stop_farm:
                _state["bot_was_on"] = False
                _state["auto_supply_was_on"] = False
                _state["pick_was_on"] = False
        try:
            if stop_farm:
                _stop_farm_scripts()
                _restore_bot_and_detector(restore_bot=False)
                _log("测谎失败：挂机脚本已停止")
            else:
                _restore_bot_and_detector()
                _log("测谎已停止（挂机已恢复到测谎前的状态）")
        finally:
            _close_session_log()
            priority.release("lie")


def _focus_game_for_lie():
    """测谎接管鼠标前把客户端拉到最前；失败两次就拒绝盲控鼠标。"""
    last_message = ""
    for attempt in range(2):
        stamp = screen.grabber.stamp()
        ok, message = window.bring_to_front()
        if ok:
            if stamp > 0:
                screen.grabber.wait_fresh(stamp, 1.0)
            return True, str(message or "已前置")
        last_message = str(message or "未知错误")
        if attempt == 0:
            time.sleep(0.2)
    return False, last_message


def start_tracker(reason="手动启动", abs_box=None, force=False,
                  skip_start_wait=False, wait_for_shape=False, alarm=False,
                  start_box=None):
    global _track_thread, _mouse_release_requested
    with _start_lock:
        if apppaths.PROFILE_SWITCHING:
            return {"ok": False, "msg": "正在切换角色，请稍后再试"}
        if os.environ.get("TIMESAVER_HEADLESS") == "1":
            return {"ok": False, "msg": "无头自测不接管鼠标"}
        with _state_lock:
            if _state.get("bench_running"):
                return {"ok": False, "msg": "帧率检测进行中，请稍后再启动测谎"}
            if _state["running"]:
                return {"ok": False, "msg": "测谎已经在运行"}
        focus_ok, focus_msg = _focus_game_for_lie()
        if not focus_ok:
            message = "游戏窗口前置失败: " + focus_msg
            _log("测谎未启动：" + message)
            with _state_lock:
                _state["error"] = message
                # 自动检测不能每 0.3 秒重复弹 ALT/尝试抢焦点；与一次失败
                # 的测谎结束后一样进入冷却。
                _state["cooldown_until"] = time.time() + COOLDOWN_S
            return {"ok": False, "msg": message}
        _log("测谎前已前置游戏窗口：" + focus_msg)
        _stop_all_movers()          # 新测谎启动前先清干净旧的鼠标线程
        with _mouse_release_lock:
            _mouse_release_requested = False
        with _state_lock:
            if _state["running"]:
                return {"ok": False, "msg": "测谎已经在运行"}
            _state["running"] = True
            _state["stage"] = "loading"
            _state["error"] = ""
            _state["roi"] = None
            _state["roi_frame"] = None
            _state["last_start"] = time.time()
        _push_ui_notice("测谎开始")
        try:
            push_service.notify_lie(reason)
        except Exception as exc:  # noqa: BLE001 推送失败不能阻止测谎启动
            _log(f"测谎推送入队失败: {type(exc).__name__}: {exc}")
        stop_alarm()
        _stop_track.clear()
        _begin_debug_session(reason)
        _log(reason + "：启动测谎 box=" + str(abs_box))
        _suspend_bot_and_detector(suspend_services=False)
        with _state_lock:
            _state["forced"] = bool(force)
        # 报警必须在跟踪线程启动前打开。_track_loop 的 finally 会 stop_alarm()；
        # 如果先启动线程再开报警，线程提前结束时会出现报警后启动却无人停止，
        # 同时鼠标已经不再接管的竞态。
        if alarm:
            play_alarm()
        th = threading.Thread(target=_track_loop,
                              args=(abs_box, force, skip_start_wait,
                                    wait_for_shape, start_box),
                              daemon=True, name="lie-track")
        _track_thread = th
        try:
            th.start()
        except Exception:
            stop_alarm()
            _track_thread = None
            with _state_lock:
                _state["running"] = False
                _state["stage"] = "idle"
            _push_ui_notice("测谎结束")
            try:
                _restore_bot_and_detector()
            finally:
                priority.release("lie")
            raise
        return {"ok": True, "running": True}


def stop_tracker(reason="前端停止"):
    with _state_lock:
        running = _state["running"]
        if running:
            _state["stage"] = "stopping"
        elif _state["auto"]:
            _state["stage"] = "watching"
        else:
            _state["stage"] = "idle"
    _stop_track.set()
    _stop_all_movers()              # 即使状态已显示停止，也清掉残留鼠标线程
    if running:
        _log(reason + "：请求停止测谎")
    return {"ok": True, "running": running}


def _watch_loop():
    hits = 0
    hit_source = None
    last_err = ""
    last_cfg_sync = 0.0
    last_near_log = 0.0
    while not _watch_thread.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        try:
            now = time.monotonic()
            if now - last_cfg_sync >= 0.5:
                last_cfg_sync = now
                cfg = _load_cfg()
                with _state_lock:
                    _state["auto"] = cfg["auto"]
                    _state["save_frames"] = cfg["save_frames"]
                    _state["stop_bot_on_fail"] = cfg["stop_bot_on_fail"]
                    _state["alarm"] = cfg["alarm"]
                    running = _state["running"]
                    if not running:
                        _state["stage"] = "watching" if cfg["auto"] else "idle"
                if not cfg["auto"]:
                    stop_tracker("配置文件已关闭自动测谎")
            with _state_lock:
                auto, running = _state["auto"], _state["running"]
                stage = "watching" if auto and not running else (
                    "idle" if not running else _state["stage"])
                if stage != _state["stage"]:
                    _state["stage"] = stage
                cool = time.time() < _state["cooldown_until"]
            if not auto or running or cool:
                hits = 0
                hit_source = None
                time.sleep(WATCH_INTERVAL)
                continue
            if not screen.grabber.window_found:
                time.sleep(WATCH_INTERVAL)
                continue
            frame = screen.grabber.snapshot()
            score, box, source = _detect_start_with_source(frame)
            with _state_lock:
                _state["last_score"] = round(float(score), 3)
                _state["last_box"] = box
            if score < DET_THRESH and score >= 0.5 and time.time() - last_near_log >= 5.0:
                last_near_log = time.time()
                _log("开始检测接近阈值 score=" + format(score, ".3f")
                     + " source=" + source + " box=" + str(box))
            if score >= DET_THRESH:
                if source == hit_source:
                    hits += 1
                else:
                    hits = 1
                    hit_source = source
                _state["last_seen"] = time.time()
                need_hits = _start_confirm_hits(source)
                if hits >= need_hits:
                    hits = 0
                    hit_source = None
                    abs_box = _abs_box_from_client(box, frame.shape)
                    _log("检测到测谎开始画面 score=" + format(score, ".3f")
                         + " box=" + str(box) + " source=" + source
                         + " confirm=" + str(need_hits))
                    skip_start_wait = source == "shape" and _start_detector is not None
                    start_tracker("自动触发", abs_box,
                                  skip_start_wait=skip_start_wait,
                                  wait_for_shape=not skip_start_wait,
                                  alarm=True,
                                  start_box=box if skip_start_wait else None)
            else:
                hits = 0
                hit_source = None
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
            hit_source = None
            time.sleep(1.0)


def start():
    global _escape_watch_thread
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        return
    if not (_escape_watch_thread and _escape_watch_thread.is_alive()):
        _escape_watch_stop.clear()
        _escape_watch_thread = threading.Thread(
            target=_escape_watch_loop, daemon=True, name="lie-escape-watch")
        _escape_watch_thread.start()
        _log("释放快捷键监听已启动")
    _watch_thread.start(_watch_loop)
    if os.environ.get("TIMESAVER_HEADLESS") == "1":
        _preload_state.update(started=True, done=True, ready=False,
                              elapsed_ms=0.0, error="")
    elif not _preload_thread.is_alive():
        _preload_state.update(started=True, done=False, ready=False,
                              elapsed_ms=0.0, error="")
        _preload_thread.start(_preload_runtime)


def stop():
    global _escape_watch_thread
    try:
        _preload_thread.stop()
    finally:
        try:
            _watch_thread.stop()
        finally:
            try:
                stop_for_profile_switch()
            finally:
                _escape_watch_stop.set()
                if _escape_watch_thread is not None:
                    _escape_watch_thread.join(timeout=10)
                    if _escape_watch_thread.is_alive():
                        raise RuntimeError("escape watch thread did not stop")
                    _escape_watch_thread = None
