# -*- coding: utf-8 -*-
"""小地图范围线：黄点直接复用导航定位结果，不再保存单独的小地图框。"""
import threading
import time

import cv2

import bot as botmod


MM_FPS = 10
mm_lock = threading.Lock()
mm_state = {"dot": None, "px": None, "view": None, "hud": None, "ts": 0.0}
# dot = [u, v]：导航识别出的小地图 HUD 内归一化坐标；px = 全画面像素坐标。
# view = 当前游戏视野的整帧归一化框；hud = 小地图内容区的原帧像素框。
# 两者一起换算后才能判断怪物在不在范围线内。

_cfg_source = [lambda: {}]


def set_config_source(fn):
    """注入「取当前 bot 配置」的函数；只用来判断范围是否启用。"""
    _cfg_source[0] = fn


def _bot_cfg():
    return _cfg_source[0]() or {}


def _nav_mini():
    """读导航线程已经算好的小地图黄点和 HUD 像素范围。"""
    try:
        from navui import feature as navfeature
    except Exception:
        return {"dot": None, "hud": None, "px": None, "view": None}
    dbg_mod = getattr(navfeature, "navdbg", None)
    dbg = getattr(dbg_mod, "dbg", None) if dbg_mod is not None else None
    if dbg is None:
        return {"dot": None, "hud": None, "px": None, "view": None}
    try:
        with dbg.lock:
            st = getattr(dbg, "_last_st", None) or {}
            mini = st.get("mini") or {}
            info = getattr(dbg, "info", {}) or {}
            hud = list(mini["hud"]) if mini.get("hud") else None
            px = ([float(v) for v in info["mini_dot_px"]]
                  if info.get("mini_dot_px") else None)
            view = ([float(v) for v in info["mini_view_norm"]]
                    if info.get("mini_view_norm") else None)
            # mini.dot 是导航参考小地图里的像素坐标，范围线用的是 0~1
            # 归一化坐标。统一用黄点在全画面的像素位置换算到 hud 内，
            # 否则 105 这样的像素值会被当成远超右边界，越界判断永远错。
            dot = None
            if mini.get("ok") and hud and px and len(hud) >= 4:
                w = float(hud[2]) - float(hud[0])
                h = float(hud[3]) - float(hud[1])
                if w > 0 and h > 0:
                    dot = [(px[0] - float(hud[0])) / w,
                           (px[1] - float(hud[1])) / h]
            return {"dot": dot, "hud": hud, "px": px, "view": view}
    except Exception:
        return {"dot": None, "hud": None, "px": None, "view": None}


from infra.worker import Worker

_worker = Worker("mm")
stop = _worker.stop


def mm_loop():
    """10Hz 把导航黄点转给 bot；读不到时保留旧值，由 staleness 兜底。"""
    while not _worker.stopping.is_set():
        try:
            zone = _bot_cfg().get("mm_zone") or []
            if not zone:
                with mm_lock:
                    mm_state["dot"] = None
                    mm_state["px"] = None
                    mm_state["view"] = None
                    mm_state["hud"] = None
                    mm_state["ts"] = 0.0
                time.sleep(0.3)
                continue
            nav = _nav_mini()
            if nav["dot"] and nav["hud"]:
                with mm_lock:
                    mm_state["dot"] = nav["dot"]
                    mm_state["px"] = nav["px"]
                    mm_state["view"] = nav["view"]
                    mm_state["hud"] = nav["hud"]
                    mm_state["ts"] = time.time()
        except Exception:
            pass
        time.sleep(1.0 / MM_FPS)


def start():
    """启动小地图黄点跟踪线程。"""
    _worker.start(mm_loop)


def mm_info():
    """小地图范围当前状态（/api/stats、/api/mm、叠加层共用）。"""
    zone = list(_bot_cfg().get("mm_zone") or [])
    nav = _nav_mini()
    with mm_lock:
        dot = list(mm_state["dot"]) if mm_state["dot"] else None
        px = list(mm_state["px"]) if mm_state["px"] else None
        view = list(mm_state["view"]) if mm_state.get("view") else None
        hud = list(mm_state["hud"]) if mm_state.get("hud") else None
        ts = mm_state["ts"]
    fresh = dot is not None and ts > 0 and time.time() - ts <= botmod.MM_DOT_STALE
    in_zone = bool(fresh and len(zone) >= 4
                   and zone[0] <= dot[0] <= zone[2])
    return {
        "zone": zone,
        "hud": nav["hud"],
        "u": dot[0] if fresh else None,
        "v": dot[1] if fresh else None,
        "in_zone": in_zone if fresh and zone else None,
        "px": px if fresh else None,
        "view": view if fresh else None,
        "hud_state": hud if fresh else None,
        "age_ms": round((time.time() - ts) * 1000, 0) if ts else -1,
    }


MM_ZONE_COLOR = (60, 220, 60)     # BGR 绿：活动范围左右边界
MM_DOT_COLOR = (255, 80, 255)     # BGR 品红：黄点当前位置


def overlay_minimap(img):
    """只在画面上画两条范围竖线（和黄点），不再画小地图框。"""
    info = mm_info()
    zone = info["zone"]
    hud = info["hud"]
    if not zone or len(zone) < 4 or not hud:
        return img
    h, w = img.shape[:2]
    x1, y1 = int(hud[0]), int(hud[1])
    x2, y2 = int(hud[2]), int(hud[3])
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 3:
        return img
    zx1 = int(x1 + zone[0] * (x2 - x1))
    zx2 = int(x1 + zone[2] * (x2 - x1))
    zx1 = max(0, min(w - 1, zx1))
    zx2 = max(0, min(w - 1, zx2))
    cv2.line(img, (zx1, y1), (zx1, y2), MM_ZONE_COLOR, 2)
    cv2.line(img, (zx2, y1), (zx2, y2), MM_ZONE_COLOR, 2)
    if info["px"]:
        cv2.circle(img, (int(info["px"][0]), int(info["px"][1])),
                   3, MM_DOT_COLOR, -1)
    return img
