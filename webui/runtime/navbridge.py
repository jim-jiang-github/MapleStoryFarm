# -*- coding: utf-8 -*-
"""挂机人物定位 → 寻路流水线的桥接：复用名字牌识别结果当寻路的人物锚点。"""
import time

from vision import charfinder
from navui import feature as navfeature


def _nav_force_char_reacquire():
    with charfinder.char_lock:
        charfinder.char_state["pending"] = None
        charfinder.char_state["guard"] = 0
        charfinder.char_state["misses"] = charfinder.CHAR_REACQ_MISS + 1
        charfinder.char_state["ts"] = time.time()
        charfinder.char_state["force_switch"] = True


def _nav_char_provider():
    """把挂机那套名字牌识别结果转成寻路 NavPipeline 要的人物锚点。

    挂机 char_state["box"] 是名字牌框（全分辨率）；寻路原来自己跑
    NamePlate 模板匹配再套 name_dx/name_dy 偏移。现在直接复用这个框，
    偏移按牌高同比缩放（名牌像素尺寸 ∝ 牌高），不重复跑一次模板匹配。

    只用寻路那边的偏移参数，不要求它自己的模板文件（nav/data/nameplate.png）
    在场：那个文件不在时以前这里恒返回「没锚点」，寻路只能假设人物在画面
    正中，地形标注整体偏出几十像素。
    """
    with charfinder.char_lock:
        box = charfinder.char_state.get("box")
        score = charfinder.char_state.get("score") or 0.0
        enabled = charfinder.char_state.get("enabled", True)
        seen_at = charfinder.char_state.get("ts") or 0.0
        misses = charfinder.char_state.get("misses", 0)
        pending = charfinder.char_state.get("pending")
    name = navfeature.nameplate()
    if not enabled or box is None or name is None:
        return {
            "ok": False,
            "conf": 0.0,
            "box": None,
            "screen": None,
            "scale": None,
            "ms": 0.0,
            "tpl": False,
        }
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # nav 模板高度在 REF_SCALE 尺度下对应实际牌高，据此推出当前缩放比
    plate_h = max(8.0, y2 - y1)
    ref_scale = navfeature.REF_SCALE
    tpl_h = name.tpl.shape[0] if name.tpl is not None else navfeature.REF_TPL_H
    ref_h = max(1.0, tpl_h * ref_scale)
    k = plate_h / ref_h
    return {
        "ok": True,
        "conf": round(float(score), 3),
        "box": [int(x1), int(y1), int(x2), int(y2)],
        "center": [round(cx, 1), round(cy, 1)],
        "screen": [round(cx + name.name_dx * k, 1), round(cy + name.name_dy * k, 1)],
        "fresh": bool(
            seen_at > 0
            and 0 <= time.time() - seen_at <= 0.3
            and not misses
            and not pending
        ),
        "scale": round(ref_scale * k, 3),
        "ms": 0.0,
        "tpl": True,
    }
