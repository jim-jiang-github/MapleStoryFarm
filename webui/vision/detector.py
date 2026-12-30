# -*- coding: utf-8 -*-
"""怪物检测（OpenVINO YOLO）：模型加载、检测循环、去重/跟踪/锁定/显示门限。"""
import json
import os
import threading
import time

import cv2
import numpy as np

from capture import screen
from infra import jsonstore
from infra import model_catalog, yolo_compat
from infra import paths as apppaths
from vision import charfinder
from vision import masks
from vision import mobhp
from vision import monster_species
from vision.tracking import Tracker
import bot as botmod


DETECT_CONF = 0.35
# 送进跟踪器的低分门限。推理阈值压到这里、而不是 0.35，是为了 ByteTrack 的第二阶段：
# 0.10~0.35 的框不新建轨迹，只在第一轮没配上的轨迹上补配一次，
# 检测器偶尔掉分（遮挡、特效、远处小目标）时不至于直接丢目标。
# 界面上看到的框仍是跟踪器确认过的，噪声框不会冒出来。
LOW_DETECT_CONF = 0.10
# 显示门限：置信度低于这个值的轨迹不画框、不计数、不参与锁定。
# 跟踪器内部仍用低分框续命（上面那段），所以「看不见」不等于「跟丢了」——
# 阈值调高只是把 0.2/0.3 这种拿不准的框藏起来，不影响已经确认的目标继续被跟踪。
# 这个值可以在页面上用滑块实时改（/api/detect/conf），存在同目录的 detconf.json。
SHOW_CONF_DEFAULT = float(os.environ.get("PREVIEW_SHOW_CONF") or 0.85)
# 稳定帧数 6→3：确认延迟从 ~400ms 降到 ~200ms，挂机反应快一倍。跟踪器还有
# 卡尔曼续命和去重兜着，误检冒头两帧的概率实测没涨（这是当初调到 6 的顾虑）。
SHOW_HITS_DEFAULT = int(os.environ.get("PREVIEW_MIN_HITS") or 3)
SHOW_CONF_FILE = apppaths.data_file("detconf.json")
# 推理帧率默认封顶（detconf.json 里没存过这个键时用；旧配置里的 0 会回落到这里）
DET_FPS_DEFAULT = int(os.environ.get("PREVIEW_MAX_FPS") or 15)
MOB_CLASS_NAMES = {"mob", "boss"}
# 掉落物类别名：模型里可能写成 item/drop/loot 或带前缀/后缀（如 item_Potion、drop_item），
# 统一按小写子串匹配。只有「是否检测掉落物品」打开时才把这些框交给拾取决策，
# 它们永远不进攻击目标池。
DROP_CLASS_TOKENS = ("item", "drop", "loot")


def is_drop_name(name):
    key = str(name or "").lower()
    return any(token in key for token in DROP_CLASS_TOKENS)


def is_mob_name(name):
    return str(name or "").split("_", 1)[-1] in MOB_CLASS_NAMES
# ---- 显示稳定（解决「冒出来一两帧又消失」）----
# 置信度高不等于目标真实：误检偶尔也会连着两帧拿到 0.7。原来「连续 2 帧」就确认，
# 于是这种误检会被画两帧再消失。现在显示端另加三道闸：
#   1) show_hits：累计命中这么多帧才允许第一次出现（默认 3 帧 ≈ 0.2 秒 @15fps）
#   2) DISPLAY_MAX_MISS：连续 2 帧没观测到就不再画，避免幽灵框停在原地
#      （这时框用的是卡尔曼预测 + 上一次达标的分数，所以标签上的数字仍然 >= 门限）
#   3) 同一只怪被两条轨迹重复框住时只画一条（见 DUP_TRACK_IOU）
# 门限对「显示」是硬约束：只要这一帧量测到 conf < show_conf，立刻撤框，没有任何
# 按秒/按帧的宽限。之前留过 0.45 秒和 2 帧两种宽限，结果是 conf 在门限附近反复
# 横跳的轨迹（0.58/0.60 来回）几乎一直挂着低分框，看上去像门限没生效。
# 跟踪器内部不受影响，仍然 max_age 帧内保留轨迹，随时可以接回。
DISPLAY_MAX_MISS = 2
# 两条轨迹框到同一只怪（检测偶尔分裂 / 类别名不一致）时，IoU 超过它就只留一条
DUP_TRACK_IOU = 0.55
# 模型清单来自 resources/models/<kind>/**/model.json；这里只保留运行时缓存。
MODES = {}
DEFAULT_MODE = "cpu_fast"
OV_MODEL_DIR = ""
DETECT_IMGSZ = (736, 736)


def refresh_models(force=False):
    """从描述文件重建模型模式表，并同步当前选中的模型。"""
    global MODES, DEFAULT_MODE, OV_MODEL_DIR, DETECT_IMGSZ
    entries = model_catalog.discover("monster_detector", refresh=force)
    modes = model_catalog.as_modes(entries, DETECT_CONF)
    for cfg in modes.values():
        if cfg["imgsz"] is None:
            cfg["imgsz"] = (736, 736)
    if not modes:
        MODES = {}
        OV_MODEL_DIR = ""
        DETECT_IMGSZ = (736, 736)
        return MODES
    current = det_state.get("mode") if "det_state" in globals() else ""
    default = model_catalog.default_id(entries, preferred=current or "cpu_fast")
    if default not in modes:
        default = next(iter(modes))
    MODES = modes
    DEFAULT_MODE = default
    OV_MODEL_DIR = MODES[default]["dir"]
    DETECT_IMGSZ = MODES[default]["imgsz"] or (736, 736)
    if "det_state" in globals() and det_state.get("mode") not in MODES:
        det_state["mode"] = DEFAULT_MODE
    if "det_models" in globals() and "_det_load_lock" in globals():
        stale_modes = [key for key in det_models if key not in MODES]
        if stale_modes:
            with _det_load_lock:
                for key in stale_modes:
                    det_models.pop(key, None)
    return MODES


def resolve_device(mode):
    """把描述文件里的设备写法转成 predict 能用的值；缺依赖时给出可直接照做的报错。"""
    cfg = MODES.get(mode)
    if cfg is None:
        refresh_models()
        cfg = MODES.get(mode)
    if cfg is None:
        raise RuntimeError("未找到模型配置：" + str(mode))
    dev = cfg["device"]
    if dev == "dml":
        try:
            import torch_directml
            return torch_directml.device()
        except Exception as e:  # noqa: BLE001  驱动/版本不兼容也要报清楚
            raise RuntimeError("AMD 显卡模式需要 torch-directml，请安装后重启服务") from e
    if dev == "0":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("英伟达显卡模式需要 CUDA 版 PyTorch 和 NVIDIA 显卡驱动")
    if dev == "xpu":
        import openvino as ov
        if not any(d.startswith("GPU") for d in ov.Core().available_devices):
            raise RuntimeError("英特尔 GPU 模式需要 OpenVINO GPU 插件和可用的核显/Arc")
    return dev


# ---------------- 检测（OpenVINO） ----------------
det_state = {
    "enabled": False,
    "loading": False,
    "ready": False,
    "annotated": None,
    "base": None,           # annotated 画在哪一帧上（「只显示标注」要拿它做对比）
    "infer_ms": 0.0,
    "det_fps": 0.0,
    "counts": {},
    "only_mob": True,    # 怪物锁定只认 mob/boss；掉落框单独走拾取路径，不进攻击池
    "detect_drop": False,  # 由 bot 配置的 pick_detect 同步；关闭时不保留掉落类框
    "drops": [],         # 掉落检测拾取用的稳定掉落框 [{"name","box","conf"}]
    "drop_shown": {},    # 掉落跟踪的显示确认记录，和怪物池分开
    "lock": None,        # 锁定目标 {"tid","name","conf"} 或 None
    "lock_box": None,    # 上次锁定的框：目标短暂丢失时用它就近接回，而不是跳去别的怪
    "lock_ts": 0.0,      # 最后一次锁上的时间（超过 3 秒就不再用 lock_box 找）
    "mask": True,        # UI 排除区开关：涂掉固定 UI 区域再推理
    "max_fps": DET_FPS_DEFAULT,   # 推理帧率上限：5~30 按目标帧率
                        # 给循环踩刹车。默认 15：单帧推理 ~44ms，跑满 22fps 的
                        # 那几帧全是重复画面（显示端又不每帧刷框），封到 15 省
                        # 三分之一 CPU，确认延迟几乎不变
    "next_infer": 0.0,   # 下一帧推理的计划时刻（节流用，按计划推进以吸收 sleep 误差）
    "mode": DEFAULT_MODE,
    "show_conf": SHOW_CONF_DEFAULT,   # 显示门限：低于它的目标不画框/不计数
    "show_hits": SHOW_HITS_DEFAULT,   # 稳定帧数：累计命中这么多帧才允许第一次出现
    "shown": {},         # tid -> {"first": 首次出现时间, "last": 最近显示时间}，用于最短显示时长
    "vis": [],           # 这一帧真正画出来的轨迹（给挂机脚本挑目标用）
    "raw": [],           # 本帧 YOLO 原始框（导出调试包时用来区分「没检测到」和「被过滤」）
    "error": "",
    # 冷启动阶段：点开「识别」不等于马上有框——导入推理库、加载/编译模型、跑通
    # 第一帧，这几步合起来要几秒到十几秒，期间面板上什么都看不到，很容易以为
    # 「按钮没生效」。stage 用来给面板报进度，ready 只在**首帧推理成功后**才置位。
    "stage": "idle",     # idle / import / load / warmup / ready / error
    "det_t0": 0.0,       # 这次冷启动的开始时刻（perf_counter）
    "preloaded": False,  # 服务启动时的后台预热是否已完成（点开就秒出）
    "preload_started": False,
    "preload_done": False,
    "preload_t0": 0.0,
    "startup_warmup": False,
    "startup_synthetic_warmed": False,
    # 预热是静默的（失败不影响点开时再试），但「为什么没预热成」要留痕：
    # 打包成 exe 后最容易缺的就是动态库，没有这条只能靠猜。
    "preload_error": "",
}
refresh_models()
det_lock = threading.Lock()
_profile_generation = 0
# 已加载的模型：mode -> YOLO。放到模块级而不是循环里的局部变量——线程崩了重拉、
# 或者切模式再切回来，都能直接复用，不用再花十几秒重新编译 OpenVINO。
det_models = {}
# 检测线程句柄：以前是个「只启动一次」的布尔位，线程要是崩了（比如推理库导入
# 失败）就再也拉不起来，只能重启服务。现在存句柄，死了允许重新拉起。
from infra.worker import Worker

det_thread = Worker("detect")
# 暂停期间检测线程等这个事件，恢复时立即唤醒，不再白等固定的 0.2 秒轮询。
_detect_wake = threading.Event()

# 冷启动的三步，只用来显示「现在卡在哪一步」。
# 百分比不按阶段加权——各阶段实际耗时波动太大（磁盘缓存、CPU 负载），加权会在
# 阶段切换时一下跳十几二十个点，看着像数字瞎编。改成按「已用时间 / 预期总时长」
# 线性推进，超时停在 96%，100% 只留给首帧真的跑通那一刻。
DET_STAGES = {"import": "导入推理库", "load": "加载模型", "warmup": "首帧检测"}
DET_EXPECT_S = 12.0      # 本机实测冷启动 10~15 秒（导入 ultralytics 占大头）


def _det_stage(name):
    det_state["stage"] = name


def det_progress() -> dict:
    """面板用的冷启动进度：阶段是真的，百分比是按总耗时估的。"""
    st = det_state
    started = st["det_t0"]
    elapsed_ms = (time.perf_counter() - started) * 1000 if started else 0
    if not st["enabled"]:
        return {"stage": "idle", "label": "", "pct": 0,
                "elapsed_ms": 0, "waiting": ""}
    if st["error"]:
        return {"stage": "error", "label": "启动失败", "pct": 100,
                "elapsed_ms": round(elapsed_ms), "waiting": st["error"]}
    # 模型好了但窗口不在：识别循环在空转，用户看到的就是「开了没反应」。
    # 导入库/加载模型这两步跟窗口无关，别拿「等窗口」把阶段盖掉。
    wait = ("" if screen.grabber.window_found or st["stage"] in ("import", "load")
            else "找不到游戏窗口")
    if st["stage"] == "ready":
        return {"stage": "ready", "label": "就绪", "pct": 100,
                "elapsed_ms": round(elapsed_ms), "waiting": wait}
    pct = min(96, round(elapsed_ms / 1000.0 / DET_EXPECT_S * 96))
    if wait and st["stage"] == "warmup":
        # 模型已经装好、卡在「抓不到游戏画面」这一步：进度别再往上爬，
        # 否则看着像马上好，实际是在空等窗口
        pct = min(pct, 40)
    return {"stage": st["stage"], "label": DET_STAGES.get(st["stage"], "准备中"),
            "pct": pct, "elapsed_ms": round(elapsed_ms), "waiting": wait}


def _clamp_conf(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return SHOW_CONF_DEFAULT
    return round(min(0.95, max(0.05, v)), 2)


def _clamp_hits(v) -> int:
    try:
        v = int(round(float(v)))
    except (TypeError, ValueError):
        return SHOW_HITS_DEFAULT
    return min(12, max(1, v))


def _clamp_fps(v) -> int:
    """推理帧率上限：钳到 5~30；旧配置里的 0 回落到默认值。

    这个值不改变单帧耗时，只是让循环在两次推理之间睡一会儿——省的是 CPU 占用，
    不是让某一次推理变快。降到 10 就是「每秒推理 10 次」，显示端本来也不是每帧
    都刷新框，所以看上去差别很小。
    """
    try:
        v = int(round(float(v)))
    except (TypeError, ValueError):
        return 0
    if v <= 0:
        return DET_FPS_DEFAULT if DET_FPS_DEFAULT > 0 else 15
    return min(30, max(5, v))


def _load_det_conf() -> dict:
    """读取上次调的显示参数；文件坏了/没写过就用默认值。"""
    try:
        raw = json.loads(SHOW_CONF_FILE.read_text("utf-8"))
    except Exception:
        raw = {}
    mode = raw.get("mode")
    return {"mode": mode if mode in MODES else DEFAULT_MODE,
            "show_conf": _clamp_conf(raw.get("show_conf", SHOW_CONF_DEFAULT)),
            "show_hits": _clamp_hits(raw.get("show_hits", SHOW_HITS_DEFAULT)),
            "max_fps": _clamp_fps(raw.get("max_fps", DET_FPS_DEFAULT)),
            "drops": [],
            "drop_shown": {},
            "detect_drop": False,
            "only_mob": True}


def _save_det_conf() -> None:
    try:
        jsonstore.write_json(SHOW_CONF_FILE, {
            "mode": det_state["mode"],
            "show_conf": det_state["show_conf"], "show_hits": det_state["show_hits"],
            "max_fps": det_state["max_fps"]}, indent=None)
    except Exception:
        pass          # 落盘失败不影响当前会话，只是重启后回到旧值

def clamp_max_fps_to_capture(capture_fps) -> int:
    """录制帧率降低时，把 YOLO 的显式上限压到不超过输入帧率。"""
    try:
        cap = int(capture_fps)
    except (TypeError, ValueError):
        return int(det_state["max_fps"])
    with det_lock:
        current = int(det_state["max_fps"])
        if current <= 0 or current <= cap:
            return current
        det_state["max_fps"] = cap
        det_state["next_infer"] = 0.0
    _save_det_conf()
    return cap


def set_detect_drop(on: bool) -> None:
    """同步「是否检测掉落物品」开关；关闭时立刻清掉给拾取用的掉落框。"""
    on = bool(on)
    with det_lock:
        if det_state["detect_drop"] == on:
            return
        det_state["detect_drop"] = on
        if not on:
            det_state["drops"] = []
            det_state["drop_shown"] = {}
            drop_tracker.reset()


det_state.update(_load_det_conf())
# Tracker（见 vision/tracking.py）实例化延后到导入之后

STABLE_COLOR = (96, 220, 64)   # BGR 亮绿: 连续帧确认后的稳定目标
DROP_COLOR = (0, 165, 255)     # BGR 橙: 掉落物框，和怪物框区分开
RAW_YOLO_COLOR = (150, 150, 150)  # BGR 灰: 当前帧 YOLO 原始检出
TXT_BG = (40, 40, 40)
LOCK_COLOR = STABLE_COLOR      # 锁定目标仍保持绿色，用 LOCK 标签和粗框区分

PALETTE = [(96, 220, 64), (64, 160, 255), (255, 160, 64), (255, 96, 224),
           (64, 224, 224), (160, 96, 255), (64, 255, 160), (224, 224, 64)]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def overlap_min(a, b):
    """交集 / 较小框面积：判断"框套框"的重复检测比 IoU 更有效。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    amin = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
    return inter / amin if amin > 0 else 0.0


def class_color(name):
    """颜色由类名决定：同一种怪永远同一个颜色，不会随 ID 变化而闪色。"""
    h = 0
    for ch in name:
        h = (h * 31 + ord(ch)) & 0xFFFFFF
    return PALETTE[h % len(PALETTE)]


def dedupe_dets(dets, thr=0.6, dup_thr=0.85):
    """重叠框只保留置信度最高者。

    thr    ：同类名重叠到这个程度就算重复（模型的类 ID 别名会重复检出同一只怪）。
    dup_thr：不同类名也可以判重复 —— 模型偶尔把同一只怪认成两种怪（树/蘑菇/石头），
             两个框几乎重合，各跟一条轨迹，画面就是一只怪两个框、两个读数。
    """
    out = []
    for d in sorted(dets, key=lambda d: -d[2]):
        dup = False
        for o in out:
            ov = overlap_min(d[0], o[0])
            if (d[1] == o[1] and ov >= thr) or ov >= dup_thr:
                dup = True
                break
        if not dup:
            out.append(d)
    return out


def draw_yolo_detections(frame, dets, stable_tracks=None):
    """画当前帧所有 YOLO 原始检出。

    已经命中的稳定轨迹会在随后用绿色覆盖，因此这里只画没有稳定轨迹承接的
    灰框，避免同一只怪叠两层框。灰框的意义是：这一帧 YOLO 确实看到了它，
    但还没有通过连续帧确认。
    """
    img = frame.copy()
    stable_tracks = list(stable_tracks or [])
    for box, name, conf in dets:
        if any(overlap_min(box, tr.get("box") or [0, 0, 0, 0]) >= 0.55
               for tr in stable_tracks):
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), RAW_YOLO_COLOR, 1)
        tag = f"YOLO {name} {float(conf):.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = y1 - 4 if y1 - 4 > th else y2 + th + 4
        cv2.rectangle(img, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), TXT_BG, -1)
        cv2.putText(img, tag, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, RAW_YOLO_COLOR, 1, cv2.LINE_AA)
    return img


_LABEL_FONT = None


def _label_font():
    global _LABEL_FONT
    if _LABEL_FONT is None:
        from PIL import ImageFont
        for name in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
            try:
                _LABEL_FONT = ImageFont.truetype(name, 16)
                break
            except OSError:
                continue
    return _LABEL_FONT


def _draw_track_tag(img, tag, x, ty, color):
    """Draw the track label. PIL is used for Chinese monster names."""
    if tag.isascii() or _label_font() is None:
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x, ty - th - 4), (x + tw + 4, ty + 2), TXT_BG, -1)
        cv2.putText(img, tag, (x + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _label_font()
    box = draw.textbbox((0, 0), tag, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    draw.rectangle((x, ty - th - 4, x + tw + 4, ty + 2), fill=TXT_BG)
    draw.text((x + 2, ty - th - 1), tag, font=font,
              fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_tracks(frame, tracks, locked_tid=None, hp_by_tid=None):
    img = frame.copy()
    for tr in tracks:
        x1, y1, x2, y2 = map(int, tr["box"])
        is_drop = is_drop_name(tr["name"])
        locked = (not is_drop and locked_tid is not None
                  and tr["tid"] == locked_tid)
        color = DROP_COLOR if is_drop else STABLE_COLOR
        th = 3 if locked else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
        info = (hp_by_tid or {}).get(tr["tid"])
        hp_state = (info or {}).get("hp_state") or "unknown"
        hp_pct = (info or {}).get("hp_pct")
        if info and info.get("hp_bar") and len(info["hp_bar"]) == 4:
            bx1, by1, bx2, by2 = [int(round(float(v))) for v in info["hp_bar"]]
            hp_color = ((0, 0, 255) if hp_state == "dead"
                        else (0, 215, 255) if hp_state == "low"
                        else (0, 220, 0))
            cv2.rectangle(img, (bx1, by1), (max(bx1 + 1, bx2 - 1), max(by1, by2 - 1)),
                          hp_color, 1)
        species = (str(tr.get("species_name") or "")
                   if tr.get("species_state") == "ok" else "")
        label = species or tr["name"]
        tag = f"#{tr['tid']} {label}"
        (tw, th2), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = y1 - 5 if y1 - 5 > th2 else y2 + th2 + 5
        _draw_track_tag(img, tag, x1, ty, color)
        if info:
            hp_text = "HP ?" if hp_pct is None else f"HP {float(hp_pct):.0f}%"
            hp_color = ((0, 0, 255) if hp_state == "dead"
                        else (0, 215, 255) if hp_state == "low"
                        else (0, 220, 0))
            (hpw, hph), _ = cv2.getTextSize(hp_text, cv2.FONT_HERSHEY_SIMPLEX,
                                             0.35, 1)
            hp_ty = ty - th2 - 7
            if hp_ty - hph < 0:
                hp_ty = min(img.shape[0] - 2, y2 + th2 + hph + 9)
            cv2.rectangle(img, (x1, hp_ty - hph - 2),
                          (x1 + hpw + 4, hp_ty + 2), TXT_BG, -1)
            cv2.putText(img, hp_text, (x1 + 2, hp_ty - 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, hp_color, 1, cv2.LINE_AA)
    return img


def est_camera_shift(frame, prev_small, sw, sh):
    """相位相关估计整幅画面的平移（视角滚动补偿）。返回全分辨率坐标系的 (dx, dy)。"""
    if prev_small is None:
        return (0.0, 0.0)
    h, w = frame.shape[:2]
    if abs(w - sw * 4) > sw or abs(h - sh * 4) > sh:   # 客户区尺寸突变，不补偿
        return (0.0, 0.0)
    cur = cv2.cvtColor(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(prev_small, cur, win)
    if resp < 0.12:          # 响应弱 = 画面内容剧变（战斗特效/切换场景），不补偿
        return (0.0, 0.0)
    dx, dy = dx * (w / sw), dy * (h / sh)   # 缩放回全分辨率坐标
    if abs(dx) > 400 or abs(dy) > 400:   # 位移过大视为切屏
        return (0.0, 0.0)
    return (dx, dy)


def pick_lock(tracks, prev_tid, prev_box=None):
    """锁定策略（按优先级）：

    1. 上一帧的锁定目标还在 —— 直接延续，这是锁定稳定的根本；
    2. 它刚丢了 —— 优先接回「离它最后位置最近、同类、且位置合理」的那条轨迹，
       而不是画面里最大/最显眼的那只。怪被遮挡、跳出画面边缘再回来时，
       这一步决定了锁会不会跳到别人身上；
    3. 都没有 —— 按面积×置信度选一只成熟目标；
    4. 仍没有 —— 选置信度最高的，保证界面上始终有锁。
    """
    if not tracks:
        return None
    by_id = {t["tid"]: t for t in tracks}
    if prev_tid in by_id:
        return prev_tid

    # 2) 就近接回：用预测的移动速度放大一点搜索半径，快速移动的怪也能接上
    if prev_box is not None:
        cx = (prev_box[0] + prev_box[2]) / 2
        cy = (prev_box[1] + prev_box[3]) / 2
        bw = prev_box[2] - prev_box[0]
        bh = prev_box[3] - prev_box[1]
        radius = max(180.0, 2.0 * (bw + bh))
        best, best_d = None, None
        for t in tracks:
            if t["conf"] < 0.35:
                continue
            b = t["box"]
            d = (((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2) ** 0.5
            if d <= radius and (best_d is None or d < best_d):
                best, best_d = t["tid"], d
        if best is not None:
            return best

    # 3) 面积×置信度：大的、近的优先
    best, best_score = None, -1.0
    for t in tracks:
        if t["hits"] < 5 or t["conf"] < 0.45:
            continue
        x1, y1, x2, y2 = t["box"]
        score = (x2 - x1) * (y2 - y1) * t["conf"]
        if score > best_score:
            best, best_score = t["tid"], score
    if best is None:   # 4) 没有成熟目标时退而选置信度最高的，保证始终有锁
        best = max(tracks, key=lambda t: t["conf"])["tid"]
    return best


tracker = Tracker()
# 掉落物单独一套跟踪器：掉落的 ID 从 10000 起，避免和怪物 tid / 锁定框撞号。
# 两套轨迹在去重和跟踪阶段就分开，掉落框不会把怪物轨迹改名或顶掉。
drop_tracker = Tracker()
drop_tracker.next_id = 10000
# 怪物头顶血条：短时遮挡时辅助判断怪物是否还活着/已经死亡。
mobhp_tracker = mobhp.MobHpTracker()


def reload_profile():
    global SHOW_CONF_FILE, _profile_generation
    SHOW_CONF_FILE = apppaths.data_file("detconf.json")
    cfg = _load_det_conf()
    with det_lock:
        enabled = det_state["enabled"]
        det_state.update(cfg)
        det_state.update(
            enabled=enabled,
            loading=enabled,
            ready=False,
            annotated=None,
            base=None,
            infer_ms=0.0,
            det_fps=0.0,
            counts={},
            mask=True,
            lock=None,
            lock_box=None,
            lock_ts=0.0,
            next_infer=0.0,
            shown={},
            vis=[],
            drops=[],
            drop_shown={},
            detect_drop=False,
            error="",
            stage="load" if enabled else "idle",
            det_t0=time.perf_counter() if enabled else 0.0,
        )
        mobhp_tracker.reset()
        drop_tracker.reset()
        _profile_generation += 1


def pick_visible(tracks, shown, now, show_conf, show_hits, prev_tid=None):
    """这一帧该画出来的轨迹，同时就地维护 shown（tid -> {"ok", "last"}）。

    规则（见 SHOW_CONF/DISPLAY_MAX_MISS 附近的说明）：
      1) 这一帧量测到的 conf < show_conf —— 直接不画，没有宽限。门限是硬约束；
      2) 首次出现要攒够 show_hits 帧命中 —— 连续两帧的误检攒不够；
      3) 连续 DISPLAY_MAX_MISS 帧没观测到就不画 —— 不留停在原地的幽灵框；
      4) 同一只怪被两条轨迹重复框住时只留一条（DUP_TRACK_IOU）。
    画出来的轨迹 conf 恒 >= show_conf，标签上的数字不会低于门限。
    """
    cand = []
    for tr in tracks:
        if tr["misses"] > DISPLAY_MAX_MISS:      # 3) 幽灵框
            continue
        if tr["conf"] < show_conf:               # 1) 硬门限
            continue
        if shown.get(tr["tid"]) is None and tr["hits"] < show_hits:   # 2) 首次确认
            continue
        cand.append(tr)

    # 4) 重复轨迹抑制：锁定目标优先，其次置信度高的
    cand.sort(key=lambda t: (t["tid"] != prev_tid, -t["conf"]))
    vis = []
    for tr in cand:
        if any(iou(tr["box"], k["box"]) > DUP_TRACK_IOU for k in vis):
            continue
        vis.append(tr)

    keep = {tr["tid"] for tr in vis}
    for tr in vis:
        shown[tr["tid"]] = {"ok": now, "last": now}
    for tid in [k for k in shown if k not in keep]:
        shown.pop(tid, None)                     # 没画出来就清记录，下次重新确认
    return vis


def attackable_track(tr):
    """挂机只允许打当前帧 YOLO 真正确认过的稳定框。

    显示层可以保留 tracker 预测框和血条幽灵框，避免特效遮挡时画面闪烁；
    但这些框没有本帧检出，不能当成"识别到怪物"去攻击。
    """
    return (is_mob_name(tr.get("name"))
            and int(tr.get("misses", 0)) == 0
            and not tr.get("hp_ghost"))


_YOLO = [None]              # 懒加载的 ultralytics.YOLO 类（导入一次就缓存）
_det_load_lock = threading.Lock()   # 预加载线程和检测线程可能同时想装模型


def invalidate_models():
    """Drop cached detectors so imported models are used without a restart."""
    global det_models
    refresh_models(force=True)
    with _det_load_lock:
        det_models.clear()
    det_state["preloaded"] = False
    det_state["preload_done"] = False
    det_state["preload_error"] = ""
    if det_state["enabled"]:
        det_state["ready"] = False
        det_state["loading"] = True
        det_state["det_t0"] = time.perf_counter()
        _det_stage("load")


def _yolo_cls():
    if _YOLO[0] is None:
        _det_stage("import")
        import warnings
        warnings.filterwarnings("ignore")
        from ultralytics import YOLO  # noqa: PLC0415  故意延迟到线程里导入（约 5 秒）
        _YOLO[0] = YOLO
    return _YOLO[0]


def _ensure_model(mode):
    """取（必要时加载）某个模式的模型，模块级缓存，多线程共用一把锁。"""
    if mode not in MODES:
        refresh_models()
    if mode not in MODES:
        raise RuntimeError("未找到模型配置：" + str(mode))
    if mode in det_models:
        return det_models[mode]
    with _det_load_lock:
        if mode not in det_models:      # 双检：等锁期间可能已被别的线程装好
            cls = _yolo_cls()
            yolo_compat.enable_xml_openvino_support()
            _det_stage("load")
            det_models[mode] = cls(model_catalog.runtime_path(MODES[mode]), task="detect")
    return det_models[mode]


def detect_loop():
    global tracker, drop_tracker
    _det_stage("import")
    try:
        _ensure_model(det_state["mode"])
    except Exception as e:  # noqa: BLE001
        det_state["error"] = f"模型加载失败: {type(e).__name__}: {e}"
        det_state["loading"] = False
        det_state["startup_warmup"] = False
        det_state["preload_done"] = True
        det_state["preload_error"] = det_state["error"]
        _det_stage("error")
        return
    # 模型装好了，但 ready 要等第一帧真的跑出结果——那一步也可能要一两秒，
    # 提前置 ready 会让面板显示「0 ms · 0 帧/秒」，看着像坏了。
    _det_stage("warmup")
    print(f"detector loaded ({MODES.get(det_state['mode'], {}).get('dir', '?')})")

    n, t0 = 0, time.perf_counter()
    startup_warmup_deadline = time.monotonic() + 3.0
    prev_small = None   # 相机补偿用：上一帧缩略灰度图
    infer_buf = None    # 推理帧复用缓冲（涂 UI 用）：省掉每帧 ~3MB 的整帧分配
    SMALL_W, SMALL_H = 342, 192
    profile_generation = _profile_generation

    while not det_thread.stopping.is_set():
        if apppaths.PROFILE_SWITCHING:
            time.sleep(0.05)
            continue
        if profile_generation != _profile_generation:
            profile_generation = _profile_generation
            tracker = Tracker()
            drop_tracker = Tracker()
            drop_tracker.next_id = 10000
            prev_small = None
            infer_buf = None
        if not det_state["enabled"] and not det_state.get("startup_warmup"):
            _detect_wake.wait(0.2)
            _detect_wake.clear()
            continue
        _detect_wake.clear()
        synthetic_warmup = False
        if not screen.grabber.window_found:
            can_warm_synthetic = (
                det_state.get("startup_warmup")
                and not det_state.get("startup_synthetic_warmed")
            )
            if can_warm_synthetic and time.monotonic() >= startup_warmup_deadline:
                # 没有游戏窗口时也必须把正式检测线程暖起来，否则首屏加载会
                # 一直等，而且之后首次打开窗口仍会遇到冷启动。窗口出现后
                # startup_warmup 仍会保留，再用真实抓屏帧跑一次。
                synthetic_warmup = True
            else:
                time.sleep(0.3)
                continue

        frame_generation = profile_generation
        mode = det_state["mode"]
        cfg = MODES[mode]
        try:
            # 首次切到某个模式时要现加载模型，这也算一次冷启动：进度条重走一遍
            fresh = mode not in det_models
            if fresh:
                det_state["ready"] = False
                det_state["loading"] = True
                det_state["det_t0"] = time.perf_counter()
            model = _ensure_model(mode)
        except Exception as e:  # noqa: BLE001
            det_state["error"] = f"模型加载失败: {type(e).__name__}: {e}"
            det_state["loading"] = False
            _det_stage("error")
            time.sleep(1.0)
            continue

        # 推理节流：max_fps>0 时按目标帧率给循环踩刹车。刹车期间不抓帧、不跑跟踪器，
        # 画面上保持上一次的标注（本来就只在每次推理后更新一次，不是每帧都变）。
        # 排程按「下一帧的计划时刻」推进，而不是按「上次睡完的时刻」——Windows 的
        # time.sleep 精度约 15.6ms，每睡一次都可能多睡一格；若拿实际时刻当基准，
        # 这点误差会一帧一帧累加（实测设 15 只能跑到 7.9）。按计划时刻推进则下一帧
        # 少睡一点就补回来了，平均速率才不会掉一半。
        tgt = det_state["max_fps"]
        if tgt > 0:
            period = 1.0 / tgt
            nxt = det_state["next_infer"]
            now = time.perf_counter()
            if not nxt or nxt < now - 1.0:      # 首次 / 刚从暂停恢复：重新对齐
                nxt = now
            if now < nxt:
                time.sleep(min(nxt - now, 0.25))
                continue
            # 落后太多（推理本身比 period 还慢）就别攒欠账，从当前时刻重新起算
            det_state["next_infer"] = max(nxt + period, now)

        frame = (np.zeros((768, 1366, 3), dtype=np.uint8)
                 if synthetic_warmup else screen.grabber.snapshot())
        tick = time.perf_counter()
        rects = (masks.fixed_mask_rects() + masks.user_mask_rects()
                 if det_state["mask"] else masks.fixed_mask_rects())
        try:
            # 推理用涂掉 UI 的副本；画框画在原始帧上，画面里 UI 照常可见。
            # 副本不再每帧 frame.copy()（1080p ≈ 3MB）：分配 + 页表 churn 在
            # 高帧率下比拷贝本身还亏。改成一块常驻缓冲 np.copyto 复用——
            # res 只在本轮取坐标用完就丢，不会有人拿着旧引用看被改写的内存。
            if rects:
                if infer_buf is None or infer_buf.shape != frame.shape:
                    infer_buf = np.empty_like(frame)
                np.copyto(infer_buf, frame)
                infer_src = masks.apply_ui_mask(infer_buf, rects)
            else:
                infer_src = frame
            res = model.predict(infer_src, imgsz=cfg["imgsz"],
                                conf=min(cfg["conf"], LOW_DETECT_CONF),
                                verbose=False, device=resolve_device(mode))[0]
        except Exception as e:  # noqa: BLE001
            det_state["error"] = f"推理失败: {type(e).__name__}: {e}"
            det_state["loading"] = False
            if det_state.get("startup_warmup"):
                # 预热失败不能挡住首屏。记录原因后退出静默预热状态，用户
                # 点开识别时会由正式检测循环重新尝试并继续显示报错。
                det_state.update(
                    startup_warmup=False,
                    startup_synthetic_warmed=True,
                    preloaded=False,
                    preload_done=True,
                    preload_error=det_state["error"],
                )
            _det_stage("error")
            time.sleep(0.5)
            continue
        if apppaths.PROFILE_SWITCHING or frame_generation != _profile_generation:
            continue

        if det_state.get("startup_warmup"):
            cfg = MODES.get(mode, {})
            if synthetic_warmup:
                det_state.update(
                    startup_synthetic_warmed=True,
                    preloaded=True,
                    preload_done=True,
                    preload_error="",
                    ready=True,
                    loading=False,
                    error="",
                    stage="ready",
                )
                print(f"detector synthetic warmup in inference thread ({cfg.get('dir', mode)})")
                if not det_state["enabled"]:
                    continue
            else:
                det_state.update(
                    startup_warmup=False,
                    preloaded=True,
                    preload_done=True,
                    preload_error="",
                    ready=True,
                    loading=False,
                    error="",
                    # 停用期间 det_progress 仍会隐藏阶段；保留 ready，用户随后
                    # 点开识别时不用再等一次空转周期才把面板切到就绪。
                    stage="ready",
                )
                print(f"detector preloaded in inference thread ({cfg.get('dir', mode)})")
            if not det_state["enabled"]:
                continue

        if not det_state["ready"] or det_state["stage"] == "error":
            # 首帧推理通了才算真的就绪：面板的进度条到这里才走满。
            # 之前偶发失败（过图瞬间抓不到帧之类）也会自动恢复，不用重启。
            det_state["ready"] = True
            det_state["loading"] = False
            det_state["error"] = ""
            _det_stage("ready")
            print("detector ready")

        h, w = frame.shape[:2]
        names = res.names
        detect_drop = det_state["detect_drop"]
        raw_mobs = []
        raw_drops = []
        for xyxy, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                                   res.boxes.cls.tolist()):
            raw_name = str(names[int(cls)])
            box = xyxy
            if rects and masks.in_ui_mask(box, w, h, rects):          # 双保险
                continue
            if is_drop_name(raw_name):
                if detect_drop:
                    raw_drops.append((box, raw_name, float(conf)))
                continue
            name = raw_name.split("_", 1)[-1]
            if det_state["only_mob"] and name not in MOB_CLASS_NAMES:
                continue
            raw_mobs.append((box, name, float(conf)))
        # 怪物和掉落各自去重、各自跟踪，避免掉落框参与怪物轨迹投票或跨类别去重，
        # 把 mob 框顶掉/改名（实测同一画面里 drop 检出数量远多于 mob）。
        mob_dets = dedupe_dets(raw_mobs)
        drop_dets = dedupe_dets(raw_drops)
        raw_dets = list(mob_dets) + list(drop_dets)

        shift = est_camera_shift(frame, prev_small, SMALL_W, SMALL_H)
        tracks = tracker.update(mob_dets, shift=shift)
        drop_tracks = drop_tracker.update(drop_dets, shift=shift)
        species_status = monster_species.classify_tracks(frame, tracks)
        prev_small = cv2.cvtColor(cv2.resize(frame, (SMALL_W, SMALL_H),
                                             interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2GRAY).astype(np.float32)
        now = time.time()
        with det_lock:
            prev = det_state["lock"]["tid"] if det_state["lock"] else None
            prev_box = det_state["lock_box"]
            stale = now - det_state["lock_ts"] > 3.0
            show_conf = det_state["show_conf"]
            show_hits = det_state["show_hits"]
            shown = {k: dict(v) for k, v in det_state["shown"].items()}
            drop_shown = {k: dict(v) for k, v in det_state["drop_shown"].items()}
        if stale:                      # 锁定已经断了 3 秒，别再拿旧位置去找
            prev_box = None

        vis = pick_visible(tracks, shown, now, show_conf, show_hits, prev)
        drop_vis_all = pick_visible(drop_tracks, drop_shown, now,
                                    show_conf, show_hits, None)
        # 稳定轨迹的显示快照：人物遮挡或血条状态不能把已通过防抖的 YOLO 框
        # 从标注里删掉，显示和挂机目标池在这里明确分层。
        display_vis = list(vis)
        # 攻击目标和显示目标分开：掉落/玩家可以照常显示，但永远不进挂机目标池。
        # 以前它们一旦被画出来就可能被锁定/追击，走路时会被掉落物“吸引”过去。
        # 和人物完全重叠的怪不当目标：人挡怪/怪挡人时 YOLO 的框会乱抖，锁定和
        # 挂机跟着乱选。过滤放在「这一帧画谁」这一层——显示、计数、锁定、挂机
        # 挑目标用的都是同一份 vis，不会出现「画面上没有、挂机却在打」的分裂。
        # 人物刚被挡住/丢失时不滤：宁可多显示，也别拿旧位置瞎删。
        with charfinder.char_lock:
            cbox = charfinder.char_state["box"]
            cts = charfinder.char_state["ts"]
        if cbox is not None and cts > 0 and now - cts <= charfinder.CHAR_LOST_AFTER:
            cbody = botmod.char_body_box(cbox)
            vis = [tr for tr in vis
                   if overlap_min(tr["box"], cbody) < charfinder.CHAR_OVERLAP_HIDE]

        # 血条只做辅助读数和临时补框。YOLO 已经确认的框永远保留，dead/unknown
        # 都不能反过来删除 YOLO 的标注或挂机候选。
        hp_by_tid, hp_ghosts = mobhp_tracker.observe(
            frame, [tr for tr in display_vis if is_mob_name(tr["name"])], now)
        # 攻击池只收本帧 YOLO 确认过的稳定框。预测续命框和血条幽灵框只留给
        # 显示层，挂机宁可等下一帧重新确认，也不能拿灰色/补出来的框去打。
        attack_vis = [tr for tr in vis if attackable_track(tr)]
        existing_ids = {tr["tid"] for tr in vis}
        display_ids = {tr["tid"] for tr in display_vis}
        for ghost in hp_ghosts:
            if ghost["tid"] in existing_ids:
                continue
            vis.append(ghost)
            existing_ids.add(ghost["tid"])
            if ghost["tid"] not in display_ids:
                display_vis.append(ghost)
                display_ids.add(ghost["tid"])
        for tr in attack_vis:
            info = hp_by_tid.get(tr["tid"]) or {}
            tr["hp_pct"] = (round(float(info["hp_pct"]), 1)
                            if info.get("hp_pct") is not None else None)
            tr["hp_bar"] = ([round(float(v), 1) for v in info["hp_bar"]]
                            if info.get("hp_bar") else None)
            tr["hp_conf"] = info.get("hp_conf")
            tr["hp_state"] = info.get("hp_state") or "unknown"
            tr["hp_source"] = info.get("hp_source")
            tr["hp_ghost"] = bool(info.get("hp_ghost") or tr.get("hp_ghost"))

        locked_tid = pick_lock(attack_vis, prev, prev_box)
        # 掉落框走独立跟踪器，只在开启掉落检测时画出来并交给拾取决策，
        # 绝不进 attack_vis / lock，避免角色被掉落物「吸引」去打。
        drop_vis = [tr for tr in drop_vis_all
                    if int(tr.get("misses", 0)) == 0]
        display_all = display_vis + drop_vis_all

        counts = {}
        for tr in display_vis:
            counts[tr["name"]] = counts.get(tr["name"], 0) + 1
        lock_info, lock_box = None, None
        for tr in attack_vis:
            if tr["tid"] == locked_tid:
                lock_info = {"tid": tr["tid"], "name": tr["name"],
                             "conf": round(tr["conf"], 2)}
                lock_box = list(tr["box"])

        annotated = draw_yolo_detections(frame, raw_dets, display_all)
        annotated = draw_tracks(annotated, display_all, locked_tid, hp_by_tid)

        if apppaths.PROFILE_SWITCHING or frame_generation != _profile_generation:
            continue
        with det_lock:
            det_state["annotated"] = annotated
            det_state["base"] = frame
            det_state["infer_ms"] = (time.perf_counter() - tick) * 1000
            det_state["counts"] = counts
            det_state["shown"] = shown
            det_state["drop_shown"] = drop_shown
            # 挂机脚本要看「这一帧画出来的怪在哪」。只留框/名字/分数，别把整个
            # 轨迹 dict 塞进来（里面有卡尔曼状态，每帧拷贝没必要）
            det_state["vis"] = [{"tid": tr["tid"], "name": tr["name"],
                                 "box": [round(float(v), 1) for v in tr["box"]],
                                 "conf": round(float(tr["conf"]), 3),
                                 "species_id": tr.get("species_id"),
                                 "species_name": tr.get("species_name") or "",
                                 "species_conf": tr.get("species_conf"),
                                 "species_state": tr.get("species_state") or "disabled",
                                 "hp_pct": tr.get("hp_pct"),
                                 "hp_bar": tr.get("hp_bar"),
                                 "hp_conf": tr.get("hp_conf"),
                                 "hp_state": tr.get("hp_state") or "unknown",
                                 "hp_source": tr.get("hp_source"),
                                 "hp_ghost": bool(tr.get("hp_ghost"))}
                                for tr in attack_vis]
            det_state["drops"] = [{"name": tr["name"],
                                   "box": [round(float(v), 1) for v in tr["box"]],
                                   "conf": round(float(tr["conf"]), 3)}
                                  for tr in drop_vis]
            det_state["raw"] = [
                {"name": name, "drop": is_drop_name(name),
                 "box": [round(float(v), 1) for v in box],
                 "conf": round(float(conf), 3)}
                for box, name, conf in raw_dets[:32]
            ]
            det_state["species"] = species_status
            det_state["lock"] = lock_info
            if lock_box is not None:   # 锁上了才更新；丢了保留最后位置，便于下次接回同一只
                det_state["lock_box"] = lock_box
                det_state["lock_ts"] = time.time()
            det_state["error"] = ""
        n += 1
        dt = time.perf_counter() - t0
        if dt >= 2.0:
            det_state["det_fps"], n, t0 = n / dt, 0, time.perf_counter()


# 服务启动时就让正式检测线程完成导入、加载和首帧推理，然后进入停用等待。
# OpenVINO 执行器会绑定首次推理线程；如果把暖机放在另一个线程，用户点开
# 识别后仍要在正式线程里重新初始化一次。
# TIMESAVER_HEADLESS=1（无头自测）时跳过：测试会注入假 YOLO，不碰真模型。
# TIMESAVER_NO_ADMIN=1（仅识别调试）同样跳过：不起 YOLO，也就不需要管理员。
def ensure_enabled() -> dict:
    """确保 YOLO 检测已开启。挂机启动时调用，避免服务重启后开关默认值导致看不到怪。"""
    with det_lock:
        det_state["enabled"] = True
        det_state["next_infer"] = 0.0
    _detect_wake.set()
    if not det_thread.is_alive():
        det_state["error"] = ""
        det_state["det_t0"] = time.perf_counter()
        det_state["loading"] = not det_state["ready"]
        det_state["stage"] = "ready" if det_state["ready"] else "import"
        det_thread.start(detect_loop)
    return det_progress()


def disable() -> None:
    """暂停 YOLO 推理并清掉旧框；保留工作线程，重新开启时无需再次导入模型。"""
    det_state["enabled"] = False
    _detect_wake.clear()
    det_state["loading"] = False
    with det_lock:
        det_state["annotated"] = None
        det_state["base"] = None
        det_state["counts"] = {}
        det_state["vis"] = []
        det_state["raw"] = []
        det_state["lock"] = None
        det_state["lock_box"] = None
        det_state["lock_ts"] = 0.0
        det_state["shown"] = {}
        det_state["drops"] = []
        det_state["drop_shown"] = {}
    tracker.reset()
    drop_tracker.reset()


def start():
    if (os.environ.get("TIMESAVER_HEADLESS") != "1"
            and os.environ.get("TIMESAVER_NO_ADMIN") != "1"):
        det_state["preload_started"] = True
        det_state["preload_done"] = False
        det_state["preload_t0"] = time.perf_counter()
        det_state["startup_warmup"] = True
        det_state["startup_synthetic_warmed"] = False
        det_state["preloaded"] = False
        det_state["preload_error"] = ""
        det_thread.start(detect_loop)
    else:
        # 自测模式不碰真实模型，首屏加载也不该一直等一个不会启动的任务。
        det_state["preload_done"] = True


def stop():
    det_state["enabled"] = False
    det_state["startup_warmup"] = False
    det_thread.stop()
