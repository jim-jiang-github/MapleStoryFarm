# -*- coding: utf-8 -*-
"""人物定位接口：模板上传 / 删除 / 门限与搜索范围。"""
import asyncio
import time

import cv2
from fastapi import Body
from fastapi.responses import Response, JSONResponse
from fastapi import APIRouter

from capture import screen
from vision import charfinder

router = APIRouter()


# ---------------- 人物定位接口 ----------------
@router.get("/api/char")
async def char_status():
    with charfinder.char_lock:
        ts = charfinder.char_state["ts"]
        return JSONResponse({
            "has_tpl": charfinder.char_state["tpl"] is not None,
            "enabled": charfinder.char_state["enabled"],
            "thresh": charfinder.char_state["thresh"],
            "score": charfinder.char_state["score"],
            "box": charfinder.char_state["box"],
            "age": round(time.time() - ts, 2) if ts else None,
            "size": list(charfinder.char_state["size"]),
            "dir": charfinder.char_state["dir"],
            "scale": charfinder.char_state["scale"],
            "calib_w": charfinder.char_state["calib_w"],   # 标定尺度时的画面宽度（排查「换分辨率后认不到人」）
            "guard": charfinder.char_state["guard"],
            "roi": list(charfinder.char_state["roi"]),   # 搜索范围（归一化矩形 x1,y1,x2,y2）
            "error": charfinder.char_state["error"],
            "thread": _char_thread_alive(),   # 找人线程是否活着（排查「标记不动了」）
        })


@router.post("/api/char/template")
async def char_set_template(payload: dict = Body(...)):
    """用前端框出来的归一化矩形，从**当前原始画面**裁一块当名字牌模板。

    注意是从原始帧裁、不是从推流画面裁：推流画面叠了识别框和血条标注，
    裁进来模板就把那些线也一起认了。
    """
    try:
        x1, y1, x2, y2 = (float(payload[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return JSONResponse({"ok": False, "msg": "坐标不合法"}, status_code=400)
    frame = screen.grabber.snapshot()
    h, w = frame.shape[:2]
    px1, px2 = sorted((int(round(x1 * w)), int(round(x2 * w))))
    py1, py2 = sorted((int(round(y1 * h)), int(round(y2 * h))))
    px1, py1 = max(0, px1), max(0, py1)
    px2, py2 = min(w, px2), min(h, py2)
    cw, ch = px2 - px1, py2 - py1
    if cw < charfinder.CHAR_MIN_W or ch < charfinder.CHAR_MIN_H:
        return JSONResponse({"ok": False,
                             "msg": f"框太小（{cw}×{ch}），至少要 {charfinder.CHAR_MIN_W}×{charfinder.CHAR_MIN_H}"},
                            status_code=400)
    gray = cv2.cvtColor(frame[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return JSONResponse({"ok": False, "msg": "模板编码失败"}, status_code=500)
    charfinder.CHAR_TPL_FILE.write_bytes(buf.tobytes())
    score, scale = charfinder._install_char_tpl(gray)
    return JSONResponse({"ok": True, "size": [cw, ch], "score": round(score, 3),
                         "scale": scale, "thresh": charfinder.char_state["thresh"]})


@router.post("/api/char/upload")
async def char_upload(payload: dict = Body(...)):
    """上传一张人物名字牌的小图当模板（前端传 data URL，不用 multipart 依赖）。

    收到图之后会在当前画面上扫一遍缩放尺度（截图可能来自别的分辨率），把模板
    重采样到和画面一致的像素尺度，再跑一次匹配，命中就立刻把标记点上。
    """
    raw = charfinder._decode_data_url(payload.get("image"))
    if not raw:
        return JSONResponse({"ok": False, "msg": "图片数据不合法"}, status_code=400)
    gray = await asyncio.to_thread(charfinder._gray_from_image, raw)
    if gray is None:
        return JSONResponse({"ok": False, "msg": "这张图解析不了（要 png/jpg/webp）"},
                            status_code=400)
    h, w = gray.shape[:2]
    if w < charfinder.CHAR_MIN_W or h < charfinder.CHAR_MIN_H:
        return JSONResponse({"ok": False,
                             "msg": f"图太小（{w}×{h}），至少要 {charfinder.CHAR_MIN_W}×{charfinder.CHAR_MIN_H}"},
                            status_code=400)
    if w > 600:                      # 大图先缩一下省内存
        gray = cv2.resize(gray, (600, max(8, int(round(h * 600 / w)))),
                          interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
    # 传整张截图是最常见的坑：白字散布在全图，模板就等于「整个画面的文字布局」，
    # 匹配出来的位置必然是乱的。这种情况直接拒掉，让用户只截名字那一小块。
    wr, hr = charfinder._text_spread(gray)
    if w >= 400 and h >= 250 and wr > 0.85 and hr > 0.85:
        return JSONResponse({"ok": False,
                             "msg": "这张图里的白字铺满了整幅画面，看起来是整张截图。"
                                    "请只截「人物名字」那一小块（长条形，几厘米宽就够）"},
                            status_code=400)
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return JSONResponse({"ok": False, "msg": "模板编码失败"}, status_code=500)
    charfinder.CHAR_TPL_FILE.write_bytes(buf.tobytes())
    score, scale = await asyncio.to_thread(charfinder._install_char_tpl, gray)
    return JSONResponse({"ok": True, "size": [w, h], "score": round(score, 3),
                         "scale": scale, "thresh": charfinder.char_state["thresh"]})


def _char_thread_alive():
    return bool(charfinder.char_thread is not None and charfinder.char_thread.is_alive())


@router.delete("/api/char/template")
async def char_del_template():
    try:
        charfinder.CHAR_TPL_FILE.unlink()
    except FileNotFoundError:
        pass
    with charfinder.char_lock:
        # 模板没了就什么都不剩：tpl/tpl_w/框/分数/计时全清空，否则刷新页面会带着
        # 上次的框和分数出现（load_char_tpl 只在 tpl 为空时跳过，但 stats 会漏旧值）
        charfinder.char_state["tpl"] = None
        charfinder.char_state["tpl_w"] = None
        charfinder.char_state["size"] = (0, 0)
        charfinder.char_state["box"] = None
        charfinder.char_state["score"] = 0.0
        charfinder.char_state["ts"] = 0.0
        charfinder.char_state["misses"] = 0
        charfinder.char_state["pending"] = None
        charfinder.char_state["guard"] = 0
        charfinder.char_state["error"] = ""
    charfinder.ensure_char_thread()     # 线程要是已经挂了，这里顺手拉回来
    return JSONResponse({"ok": True, "thread": _char_thread_alive()})


@router.get("/api/char/template.png")
async def char_tpl_png():
    if not charfinder.CHAR_TPL_FILE.exists():
        return Response(status_code=404)
    return Response(charfinder.CHAR_TPL_FILE.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "no-cache"})


@router.get("/api/char/conf")
async def char_conf(v: float = 0, enabled: int = -1, dir: str = "",
                    roi: str = ""):
    """人物匹配阈值 / 开关 / 搜索范围。

    v        阈值（0.30~0.95）
    enabled  0/1 才改开关
    roi      "x1,y1,x2,y2" 归一化矩形，如 "0.1,0.38,0.9,0.70"
             也兼容旧格式 "y1,y2"（左右恒为整宽），如 "0.38,0.70"
    dir      已废弃：箭头固定朝上。参数留着是为了老页面不会 422。
    """
    changed = False
    if v:
        charfinder.char_state["thresh"] = charfinder._clamp_thresh(v)
        changed = True
    if enabled in (0, 1):
        charfinder.char_state["enabled"] = bool(enabled)
        changed = True
    charfinder.char_state["dir"] = "above"
    if roi:
        parts = [x for x in roi.replace("%", "").split(",") if x.strip() != ""]
        new_roi = None
        if len(parts) in (2, 4):
            try:
                new_roi = charfinder._clamp_roi(*[float(p) for p in parts])
            except (TypeError, ValueError):
                new_roi = None
        if new_roi is not None and new_roi != charfinder.char_state["roi"]:
            charfinder.char_state["roi"] = new_roi
            changed = True
            # 范围一变，上一帧的框八成落在新范围外面。清掉它重新搜：
            # 否则「局部跟踪」会一直围着范围外的旧位置打转。
            with charfinder.char_lock:
                charfinder.char_state["box"] = None
                charfinder.char_state["pending"] = None
                charfinder.char_state["guard"] = 0
    if changed:
        charfinder._save_char_conf()
        with charfinder.char_lock:
            charfinder.char_state["misses"] = 0
    return JSONResponse({"thresh": charfinder.char_state["thresh"], "enabled": charfinder.char_state["enabled"],
                         "dir": charfinder.char_state["dir"], "roi": list(charfinder.char_state["roi"])})
