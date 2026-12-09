# -*- coding: utf-8 -*-
"""小地图人物黄点跟踪：挂机活动范围（mm_zone）的世界坐标来源。"""
import threading
import time

import cv2
import numpy as np

from capture import screen
import bot as botmod


# ---------------- 小地图：人物黄点 ----------------
# 主画面的像素坐标没有绝对意义（背景跟着卷动），小地图才是「世界坐标」：
# 黄点是人物在整张地图上的位置。挂机的活动范围（mm_zone）圈在小地图上，
# 黄点贴边 = 人到了范围边——比「人物识别区」那道画面墙准得多。
MM_FPS = 10                      # 黄点跟踪频率：够用且几乎不占 CPU（裁剪图才百来像素）
mm_lock = threading.Lock()
mm_state = {"dot": None, "px": None, "ts": 0.0}
# dot = [u, v]（在 mm_box 里归一化，bot 的墙用 u）；px = 全画面坐标（叠加层画）


_cfg_source = [lambda: {}]


def set_config_source(fn):
    """注入「取当前挂机配置」的函数（mm_box / mm_zone 存在 bot 配置里）。

    由 runtime/botrun.py 在建好 Bot 后调用；没注入时按「没圈范围」处理。
    """
    _cfg_source[0] = fn


def _bot_cfg():
    return _cfg_source[0]() or {}


def find_dot(crop, prev=None):
    """在小地图裁剪图里找人物黄点，返回像素坐标 (x, y)；找不到返回 None。

    黄 = HSV 的 H 20~35 且饱和度/亮度都高。小地图里别的黄点（NPC、任务标记）
    颜色上分不出来，靠两条规则挑出「人物自己那颗」：
      1) 有上一帧位置 → 取离它最近且没跳太远的一颗（人 100ms 走不了小地图
         宽度的 35%）；最近的也超了这个距离 = 人物黄点丢了（被挡/暗相），认丢。
      2) 没有上一帧 → 取面积最大的一颗（人物点通常比杂点大）。
    太小的噪点（<6px²）和太大的色块（超过小地图一半宽）都不算。
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (20, 90, 150), (35, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    ch, cw = crop.shape[:2]
    cands = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < 6 or bw > cw * 0.5:
            continue
        cands.append(((x + bw / 2.0, y + bh / 2.0), area))
    if not cands:
        return None
    if prev is not None:
        def d2(p):
            return (p[0][0] - prev[0]) ** 2 + (p[0][1] - prev[1]) ** 2
        cands.sort(key=d2)
        if d2(cands[0]) ** 0.5 > 0.35 * cw:
            return None                  # 离上一帧太远：当这帧没有人物黄点
        return cands[0][0]
    cands.sort(key=lambda p: -p[1])      # 冷启动：拿最大那颗当人物
    return cands[0][0]


def _mm_box_px(box, frame):
    """mm_box（归一化）→ 当前帧上的像素矩形 (x1,y1,x2,y2)；太小了返回 None。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(box[0] * w), int(box[1] * h),
                      int(box[2] * w), int(box[3] * h))
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return x1, y1, x2, y2


def mm_loop():
    """10Hz 跟踪小地图黄点；没圈范围就歇着。找不到（闪烁暗相/被挡）不清
    旧位置：bot 侧超过 MM_DOT_STALE 秒没新点自己会失效开放，别在这抖。
    连续丢 1 秒（换过小地图框/跟丢了）就冷启动重来，免得拿旧 prev 永远认丢。"""
    prev = None
    misses = 0
    while True:
        try:
            cfg = _bot_cfg()
            zone = cfg.get("mm_zone") or []
            box = cfg.get("mm_box") or []
            patrol = bool(cfg.get("patrol"))
            if not (zone or patrol) or len(box) != 4 or not screen.grabber.window_found:
                with mm_lock:
                    mm_state["dot"] = None
                    mm_state["px"] = None
                prev = None
                misses = 0
                time.sleep(0.3)
                continue
            frame = screen.grabber.snapshot()
            r = _mm_box_px(box, frame)
            if r is None:
                time.sleep(0.2)
                continue
            x1, y1, x2, y2 = r
            crop = frame[y1:y2, x1:x2]
            px = find_dot(crop, prev)
            if px is not None:
                prev = (px[0], px[1])
                misses = 0
                ch, cw = crop.shape[:2]
                with mm_lock:
                    mm_state["dot"] = [px[0] / cw, px[1] / ch]
                    mm_state["px"] = [px[0] + x1, px[1] + y1]
                    mm_state["ts"] = time.time()
            else:
                misses += 1
                if misses >= MM_FPS:      # 连丢 1 秒：丢掉旧 prev，按最大黄点重新认
                    prev = None
                    misses = 0
        except Exception:
            pass
        time.sleep(1.0 / MM_FPS)


def start():
    """启动小地图黄点跟踪线程。"""
    threading.Thread(target=mm_loop, daemon=True, name="mm").start()


def mm_info():
    """小地图限位当前状态（/api/stats、叠加层共用）。zone 空 = 没启用。"""
    cfg = _bot_cfg()
    zone = list(cfg.get("mm_zone") or [])
    box = list(cfg.get("mm_box") or [])
    with mm_lock:
        dot = list(mm_state["dot"]) if mm_state["dot"] else None
        px = list(mm_state["px"]) if mm_state["px"] else None
        ts = mm_state["ts"]
    fresh = dot is not None and ts > 0 and time.time() - ts <= botmod.MM_DOT_STALE
    return {"zone": zone, "box": box,
            "u": dot[0] if fresh else None,
            "v": dot[1] if fresh else None,
            "px": px if fresh else None,
            "age_ms": round((time.time() - ts) * 1000, 0) if ts else -1}


MM_BOX_COLOR = (200, 200, 200)    # BGR 灰：小地图框本身
MM_ZONE_COLOR = (60, 220, 60)     # BGR 绿：活动范围两条边
MM_DOT_COLOR = (255, 80, 255)     # BGR 品红：黄点当前位置
MM_DOT_Y_OFF = 4                  # 品红点往下挪的像素数：标记和黄点几乎同位，
                                  # 原样画会把黄点整个盖住（看着像紫点顶在黄点
                                  # 上方、黄点丢了）。往下挪一点让黄点露出来。
                                  # 只是画图偏移，跟踪数据（u/v）不动。


def overlay_minimap(img):
    """把小地图限位画到画面上：灰框=小地图位置，绿线=范围左右边，品红=黄点。
    只有圈了范围才画——没启用时一个像素都不动。"""
    info = mm_info()
    if not info["zone"] or len(info["box"]) != 4:
        return img
    h, w = img.shape[:2]
    box = info["box"]
    x1, y1 = int(box[0] * w), int(box[1] * h)
    x2, y2 = int(box[2] * w), int(box[3] * h)
    if x2 - x1 < 4 or y2 - y1 < 3:
        return img
    cv2.rectangle(img, (x1, y1), (x2, y2), MM_BOX_COLOR, 1)
    z = info["zone"]
    zx1 = int(x1 + z[0] * (x2 - x1))
    zx2 = int(x1 + z[2] * (x2 - x1))
    cv2.line(img, (zx1, y1), (zx1, y2), MM_ZONE_COLOR, 2)
    cv2.line(img, (zx2, y1), (zx2, y2), MM_ZONE_COLOR, 2)
    if info["px"]:
        cv2.circle(img, (int(info["px"][0]), int(info["px"][1]) + MM_DOT_Y_OFF),
                   3, MM_DOT_COLOR, -1)
    return img
