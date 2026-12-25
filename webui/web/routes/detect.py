# -*- coding: utf-8 -*-
"""检测接口：开关、模式、门限、帧率、进度。"""
import time

from fastapi.responses import JSONResponse
from fastapi import APIRouter

from capture import screen
from vision import detector, monster_species

router = APIRouter()


@router.get("/api/detect/filter")
async def detect_filter(name: str = ""):
    return JSONResponse({"ok": False, "msg": "按名称筛选已停用"}, status_code=410)


@router.get("/api/detect/conf")
async def detect_conf(v: float = -1):
    """显示门限（0.05~0.95）。不传 v 只读当前值，传了立即生效并存盘。

    改的是「什么样的框算识别到」：低于门限的目标不画框、不计数、不参与锁定，
    但跟踪器仍在内部跟着它，所以画面上不会出现「框跳来跳去」的抖动。
    """
    if v >= 0:
        val = detector._clamp_conf(v)
        with detector.det_lock:
            detector.det_state["show_conf"] = val
        detector._save_det_conf()
    return JSONResponse({"show_conf": detector.det_state["show_conf"], "show_hits": detector.det_state["show_hits"]})


@router.get("/api/detect/stability")
async def detect_stability(v: int = -1):
    """稳定帧数（1~12）：累计命中这么多帧才允许第一次出现在画面上。

    调大 → 误检更少，但真目标出现得稍晚；调小 → 更快，但更容易闪过一两个假框。
    不传 v 只读当前值。
    """
    if v >= 0:
        val = detector._clamp_hits(v)
        with detector.det_lock:
            detector.det_state["show_hits"] = val
            detector.det_state["shown"] = {}       # 规则变了，重新攒
        detector._save_det_conf()
    return JSONResponse({"show_conf": detector.det_state["show_conf"], "show_hits": detector.det_state["show_hits"]})


@router.get("/api/detect/mask")
async def detect_mask(on: int = 1):
    """UI 排除区开关：on=1 涂掉固定 UI 再推理（默认），on=0 全画面检测。"""
    detector.det_state["mask"] = bool(on)
    return JSONResponse({"mask": detector.det_state["mask"]})


@router.get("/api/detect/onlymob")
async def detect_only_mob(on: int = -1):
    """旧接口的兼容层：怪物锁定固定只认 mob/boss，on 参数被忽略。"""
    detector.det_state["only_mob"] = True
    return JSONResponse({"only_mob": True})


@router.get("/api/detect/drop")
async def detect_drop(on: int = -1):
    """掉落物检测开关：on=1 开启（保留掉落类框供拾取决策），on=0 关闭，不传只读取状态。"""
    from runtime import botrun

    if on >= 0:
        botrun.game_bot.update_cfg({"pick_detect": bool(on)})
        if on:
            detector.ensure_enabled()
        detector.set_detect_drop(bool(on))
    cfg, _ = botrun.game_bot.snapshot()
    return JSONResponse({"pick_detect": bool(cfg.get("pick_detect", False))})


@router.get("/api/detect/fps")
async def detect_fps(v: int = -1):
    """推理帧率上限：5~30 按目标帧率给检测循环踩刹车。

    省的是 CPU 占用而不是单帧耗时：YOLO 的 imgsz 固定，单次推理永远是那么多计算量，
    这个开关只是决定「每秒推理几次」。降到 10 约等于把检测线程的 CPU 砍到原来的
    1/3（按实测 66ms/帧算，跑满约 15FPS）。不传 v 只读当前值。
    """
    if v >= 0:
        val = detector._clamp_fps(v)
        with detector.det_lock:
            detector.det_state["max_fps"] = val
            detector.det_state["next_infer"] = 0.0    # 立刻按新节拍重新排程，不用等上一档走完
        detector._save_det_conf()
    return JSONResponse({"max_fps": detector.det_state["max_fps"], "det_fps": round(detector.det_state["det_fps"], 1)})


@router.get("/api/detect/models")
async def detect_models(select: str = ""):
    """重新扫描 model.json 后列出模型，并（可选）按 ID 切换。"""
    detector.refresh_models(force=True)
    if select and select not in detector.MODES:
        return JSONResponse({
            "mode": detector.det_state["mode"],
            "models": [{"key": k, "label": v["label"]} for k, v in detector.MODES.items()],
            "error": "未知的检测模型",
        }, status_code=400)
    if select:
        detector.det_state["mode"] = select
        detector._save_det_conf()
        # 切到没加载过的模式要现编译模型（十几秒），此时也得让进度条出现；
        # 切回已加载过的模式则瞬间生效，不打扰。
        if detector.det_state["enabled"] and select not in detector.det_models:
            detector.det_state["loading"] = True
            detector.det_state["ready"] = False
            detector.det_state["det_t0"] = time.perf_counter()
            detector.det_state["stage"] = "load"
    cur = detector.det_state["mode"]
    return JSONResponse({
        "mode": cur,
        "models": [{"key": k, "label": v["label"], "description": v.get("description", ""),
                    "device": v["device"], "runtime": v["runtime"],
                    "imgsz": v.get("imgsz"), "dir": v["dir"]}
                   for k, v in detector.MODES.items()],
    })


@router.get("/api/detect/mode")
async def detect_mode(m: str = "cpu"):
    """旧接口：按模型 ID 切换部署配置。"""
    detector.refresh_models()
    if not detector.MODES:
        return JSONResponse({"mode": "", "error": "未发现检测模型描述文件"}, status_code=503)
    if m not in detector.MODES:
        m = detector.det_state["mode"]
    if m in detector.MODES:
        detector.det_state["mode"] = m
        detector._save_det_conf()
        # 切到没加载过的模式要现编译模型（十几秒），此时也得让进度条出现；
        # 切回已加载过的模式则瞬间生效，不打扰。
        if detector.det_state["enabled"] and m not in detector.det_models:
            detector.det_state["loading"] = True
            detector.det_state["ready"] = False
            detector.det_state["det_t0"] = time.perf_counter()
            detector.det_state["stage"] = "load"
    cur = detector.det_state["mode"]
    if cur not in detector.MODES:
        cur = detector.DEFAULT_MODE
        detector.det_state["mode"] = cur
    return JSONResponse({"mode": cur, **detector.MODES[cur]})


@router.get("/api/detect/species")
async def detect_species(on: int = -1):
    """怪物种类识别开关；on=1 开启，on=0 关闭，不传只读取状态。"""
    if on >= 0:
        monster_species.set_enabled(bool(on))
    return JSONResponse(monster_species.status())


@router.get("/api/detect/toggle")
async def detect_toggle():
    was_enabled = detector.det_state["enabled"]
    if was_enabled:
        detector.det_state["enabled"] = False
    else:
        detector.ensure_enabled()
    if not detector.det_state["enabled"]:
        with detector.det_lock:
            detector.det_state["annotated"] = None
            detector.det_state["base"] = None
            detector.det_state["counts"] = {}
            detector.det_state["lock"] = None
            detector.det_state["lock_box"] = None
            detector.det_state["lock_ts"] = 0.0
            detector.det_state["shown"] = {}
            detector.det_state["drops"] = []
            detector.det_state["drop_shown"] = {}
        detector.tracker.reset()
        detector.drop_tracker.reset()
    return JSONResponse({"enabled": detector.det_state["enabled"], "loading": detector.det_state["loading"],
                         **{k: v for k, v in detector.det_progress().items() if k != "waiting"}})


@router.get("/api/detect/progress")
async def detect_progress():
    """冷启动进度（轻量接口）：面板在加载期间高频轮询它，就绪即停。

    返回的 pct 是按阶段耗时估的，不是真实百分比——import/load 在 C++ 里跑，
    没有回调能报精细进度。阶段切换是真的，所以进度会一站一站往前走。
    """
    p = detector.det_progress()
    p["enabled"] = detector.det_state["enabled"]
    p["ready"] = detector.det_state["ready"]
    p["loading"] = detector.det_state["loading"]
    p["window_found"] = screen.grabber.window_found
    # 服务启动时的后台预热（用户还没点识别）也让人能看到，排查「点了半天没反应」用
    p["preloading"] = (not detector.det_state["enabled"]) and detector.det_state["stage"] in ("import", "load", "warmup")
    return JSONResponse(p)
