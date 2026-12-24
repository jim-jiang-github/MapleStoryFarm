# -*- coding: utf-8 -*-
"""人物定位接口：模板上传 / 删除 / 门限。"""
import math
import time

import cv2
from fastapi import Body, Depends
from fastapi.responses import Response, JSONResponse
from fastapi import APIRouter

from capture import screen
from vision import charfinder
from web.routes.profiles import get_profile_service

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
            "error": charfinder.char_state["error"],
            "thread": _char_thread_alive(),   # 找人线程是否活着（排查「标记不动了」）
        })


@router.post("/api/char/template")
def char_set_template(payload: dict = Body(...), service=Depends(get_profile_service)):
    """用前端框出来的归一化矩形，从**当前原始画面**裁一块当名字牌模板。

    注意是从原始帧裁、不是从推流画面裁：推流画面叠了识别框和血条标注，
    裁进来模板就把那些线也一起认了。
    """
    with service.lock:
        return _char_set_template(payload)


def _char_set_template(payload):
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
    probe_score, _ = charfinder.probe_char_template(gray, frame)
    thresh = float(charfinder.char_state["thresh"])
    if probe_score < thresh and payload.get("force") is not True:
        return JSONResponse({
            "ok": False, "need_force": True,
            "score": round(probe_score, 3), "thresh": thresh,
            "msg": (f"这张图在当前画面只匹配到 {probe_score:.2f}，低于门限 {thresh:.2f}。"
                    "多半是截错图或当前画面里没有这个角色；确认要用请再点一次仍然使用。"),
        }, status_code=400)
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return JSONResponse({"ok": False, "msg": "模板编码失败"}, status_code=500)
    charfinder.CHAR_TPL_FILE.write_bytes(buf.tobytes())
    score, scale = charfinder._install_char_tpl(gray, preserve_existing=True)
    return JSONResponse({"ok": True, "size": [cw, ch], "score": round(score, 3),
                         "scale": scale, "thresh": charfinder.char_state["thresh"]})


def _prepare_upload(payload):
    raw = charfinder._decode_data_url(payload.get("image"))
    if not raw:
        raise ValueError("图片数据不合法")
    gray = charfinder._gray_from_image(raw)
    if gray is None:
        raise ValueError("这张图解析不了（要 png/jpg/webp）")
    h, w = gray.shape[:2]
    if w < charfinder.CHAR_MIN_W or h < charfinder.CHAR_MIN_H:
        raise ValueError(f"图太小（{w}×{h}），至少要 {charfinder.CHAR_MIN_W}×{charfinder.CHAR_MIN_H}")
    if w > 600:                      # 大图先缩一下省内存
        gray = cv2.resize(gray, (600, max(8, int(round(h * 600 / w)))),
                          interpolation=cv2.INTER_AREA)
        h, w = gray.shape[:2]
    # 传整张截图是最常见的坑：白字散布在全图，模板就等于「整个画面的文字布局」，
    # 匹配出来的位置必然是乱的。这种情况直接拒掉，让用户只截名字那一小块。
    wr, hr = charfinder._text_spread(gray)
    if w >= 400 and h >= 250 and wr > 0.85 and hr > 0.85:
        raise ValueError("这张图里的白字铺满了整幅画面，看起来是整张截图。"
                         "请只截「人物名字」那一小块（长条形，几厘米宽就够）")
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("模板编码失败")
    return gray, buf.tobytes(), w, h


def _validate_current_template(gray, payload):
    score, _ = charfinder.probe_char_template(gray)
    thresh = float(charfinder.char_state["thresh"])
    if score < thresh and payload.get("force") is not True:
        return JSONResponse({
            "ok": False, "need_force": True, "score": round(score, 3), "thresh": thresh,
            "msg": f"这张图在当前画面只匹配到 {score:.2f}，低于门限 {thresh:.2f}，请确认是否继续。",
        }, status_code=400)
    return None


@router.post("/api/char/upload")
def char_upload(payload: dict = Body(...), service=Depends(get_profile_service)):
    """上传当前角色的名字牌模板，并按当前画面标定。"""
    try:
        gray, encoded, w, h = _prepare_upload(payload)
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except RuntimeError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=500)
    with service.lock:
        rejected = _validate_current_template(gray, payload)
        if rejected is not None:
            return rejected
        charfinder.CHAR_TPL_FILE.write_bytes(encoded)
        score, scale = charfinder._install_char_tpl(gray, preserve_existing=True)
        return JSONResponse({"ok": True, "size": [w, h], "score": round(score, 3),
                             "scale": scale, "thresh": charfinder.char_state["thresh"]})


def _char_thread_alive():
    return bool(charfinder.char_thread is not None and charfinder.char_thread.is_alive())


@router.delete("/api/char/template")
def char_del_template(service=Depends(get_profile_service)):
    with service.lock:
        try:
            charfinder.CHAR_TPL_FILE.unlink()
        except FileNotFoundError:
            pass
        return _clear_current_template()


def _clear_current_template():
    with charfinder.char_lock:
        # 模板没了就什么都不剩：tpl/tpl_w/框/分数/计时全清空，否则刷新页面会带着
        # 上次的框和分数出现（load_char_tpl 只在 tpl 为空时跳过，但 stats 会漏旧值）
        charfinder.char_state["tpl"] = None
        charfinder.char_state["tpl_w"] = None
        charfinder.char_state["size"] = (0, 0)
        charfinder.char_state["box"] = None
        charfinder.char_state["last_box"] = None
        charfinder.char_state["nav_hint"] = None
        charfinder.char_state["score"] = 0.0
        charfinder.char_state["ts"] = 0.0
        charfinder.char_state["misses"] = 0
        charfinder.char_state["pending"] = None
        charfinder.char_state["guard"] = 0
        charfinder.char_state["error"] = ""
    charfinder.ensure_char_thread()     # 线程要是已经挂了，这里顺手拉回来
    return JSONResponse({"ok": True, "thread": _char_thread_alive()})


def _profile_template_path(service, profile_id):
    if profile_id not in service.repository.read()["profiles"] or not service.repository.exists(profile_id):
        raise ValueError("角色不存在")
    return service.repository.template_path(profile_id)


@router.get("/api/profiles/{profile_id}/char-threshold")
def get_profile_char_threshold(profile_id: str, service=Depends(get_profile_service)):
    try:
        with service.lock:
            path = _profile_template_path(service, profile_id).with_name("charconf.json")
            value = charfinder.profile_threshold(path, service.context.active == profile_id)
        return JSONResponse({"ok": True, "thresh": value})
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"读取人物识别配置失败: {exc}"}, status_code=500)


@router.post("/api/profiles/{profile_id}/char-threshold")
def set_profile_char_threshold(profile_id: str, payload: dict = Body(...),
                               service=Depends(get_profile_service)):
    value = payload.get("thresh")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return JSONResponse({"ok": False, "msg": "识别准确度无效"}, status_code=400)
    if not 0.30 <= value <= 0.95:
        return JSONResponse({"ok": False, "msg": "识别准确度须在 0.30 到 0.95 之间"}, status_code=400)
    try:
        with service.lock:
            path = _profile_template_path(service, profile_id).with_name("charconf.json")
            value = charfinder.set_profile_threshold(path, value, service.context.active == profile_id)
        return JSONResponse({"ok": True, "thresh": value})
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"保存人物识别配置失败: {exc}"}, status_code=500)


@router.get("/api/profiles/{profile_id}/template.png")
def profile_template_png(profile_id: str, service=Depends(get_profile_service)):
    with service.lock:
        try:
            path = _profile_template_path(service, profile_id)
        except ValueError as exc:
            return JSONResponse({"ok": False, "msg": str(exc)}, status_code=404)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return Response(status_code=404)
        except OSError as exc:
            return JSONResponse({"ok": False, "msg": f"读取模板失败: {exc}"}, status_code=500)
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/api/profiles/{profile_id}/template")
def profile_upload_template(profile_id: str, payload: dict = Body(...),
                            service=Depends(get_profile_service)):
    try:
        gray, encoded, w, h = _prepare_upload(payload)
        with service.lock:
            path = _profile_template_path(service, profile_id)
            active = service.context.active == profile_id
            if active:
                rejected = _validate_current_template(gray, payload)
                if rejected is not None:
                    return rejected
            path.write_bytes(encoded)
            if active:
                score, scale = charfinder._install_char_tpl(gray, preserve_existing=True)
                return JSONResponse({"ok": True, "size": [w, h], "score": round(score, 3),
                                     "scale": scale, "thresh": charfinder.char_state["thresh"]})
        return JSONResponse({"ok": True, "size": [w, h]})
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=400)
    except (OSError, RuntimeError) as exc:
        return JSONResponse({"ok": False, "msg": f"保存模板失败: {exc}"}, status_code=500)


@router.delete("/api/profiles/{profile_id}/template")
def profile_delete_template(profile_id: str, service=Depends(get_profile_service)):
    try:
        with service.lock:
            path = _profile_template_path(service, profile_id)
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            if service.context.active == profile_id:
                return _clear_current_template()
        return JSONResponse({"ok": True})
    except ValueError as exc:
        return JSONResponse({"ok": False, "msg": str(exc)}, status_code=404)
    except OSError as exc:
        return JSONResponse({"ok": False, "msg": f"删除模板失败: {exc}"}, status_code=500)


@router.get("/api/char/template.png")
async def char_tpl_png():
    if not charfinder.CHAR_TPL_FILE.exists():
        return Response(status_code=404)
    return Response(charfinder.CHAR_TPL_FILE.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "no-cache"})


@router.get("/api/char/conf")
def char_conf(v: float = 0, enabled: int = -1, dir: str = "",
              service=Depends(get_profile_service)):
    """人物匹配阈值 / 开关。

    v        阈值（0.30~0.95）
    enabled  0/1 才改开关
    dir      已废弃：箭头固定朝上。参数留着是为了老页面不会 422。
    """
    with service.lock:
        with charfinder.char_lock:
            changed = False
            if v:
                charfinder.char_state["thresh"] = charfinder._clamp_thresh(v)
                changed = True
            if enabled in (0, 1):
                charfinder.char_state["enabled"] = bool(enabled)
                changed = True
            charfinder.char_state["dir"] = "above"
            if changed:
                charfinder._save_char_conf()
                charfinder.char_state["misses"] = 0
            return JSONResponse({"thresh": charfinder.char_state["thresh"], "enabled": charfinder.char_state["enabled"],
                                 "dir": charfinder.char_state["dir"]})
