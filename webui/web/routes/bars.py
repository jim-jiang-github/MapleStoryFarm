# -*- coding: utf-8 -*-
"""状态条（HP / MP / EXP）接口。"""
import asyncio
import json
import time

from fastapi import Body
from fastapi.responses import Response, JSONResponse
from fastapi import APIRouter

from capture import screen
from capture import window
from infra import jsonstore
from infra import paths as apppaths
from vision import explog
from vision import render
from vision import statusbars

router = APIRouter()


# ---------- 状态条（HP / MP / EXP） ----------
@router.get("/api/bars")
async def bars_get():
    with statusbars.bar_lock:
        vals = dict(statusbars.bar_state["values"])
        valid = dict(statusbars.bar_state.get("valid", {}))
        display_vals = dict(statusbars.bar_state.get("display_values", vals))
        black = bool(statusbars.bar_state.get("black", False))
        black_info = dict(statusbars.bar_state.get("black_info", {}))
        source = statusbars.BAR_META.get("source", "auto")
    with explog.exp_lock:
        exp_last = list(explog.exp_hist[-1]) if explog.exp_hist else None
    return JSONResponse({
        "bars": statusbars.bar_snapshot(),
        "values": vals,
        "valid": valid,
        "hp_active": statusbars.hp_active(),
        "display_values": display_vals,
        "black": black,
        "black_info": black_info,
        "enabled": statusbars.bar_state["enabled"],
        "fps": round(statusbars.bar_state["fps"], 1),
        "updated": round(statusbars.bar_state["updated"], 3),
        "labels": statusbars.BAR_LABEL,
        "source": source,
        "note": statusbars.bar_state["note"],
        "error": statusbars.bar_state["error"],
        "exp_last": exp_last,
    })


@router.get("/api/exp")
async def exp_get(ms: int = 600000):
    """返回窗口内的 EXP 走势点（[[t_ms, v], ...]）。窗口上限就是落盘保留的 24h。"""
    ms = max(60_000, min(int(ms), explog.EXP_KEEP_MS))
    cut = int(time.time() * 1000) - ms
    with explog.exp_lock:
        pts = [list(p) for p in explog.exp_hist if p[0] >= cut]
    return JSONResponse({"points": pts, "keep_hours": explog.EXP_KEEP_MS // 3600000})


@router.post("/api/bars/set")
async def bars_set(payload: dict = Body(...)):
    """保存某一条的框选范围，并从当前画面自动学一个填充色相。

    顺手把框自动补齐成整条槽（用户直觉上会沿着彩色填充拖，满血时那样框会切掉右侧空槽）。
    """
    kind = str(payload.get("kind", "")).lower()
    if kind not in statusbars.BAR_KINDS:
        return JSONResponse({"ok": False, "msg": f"kind 必须是 {statusbars.BAR_KINDS}"}, status_code=400)
    rect = statusbars._clean_rect(payload)
    if rect is None:
        return JSONResponse({"ok": False, "msg": "框太小或坐标非法"}, status_code=400)

    frame = screen.grabber.snapshot()
    h, w = frame.shape[:2]
    px1, py1, px2, py2 = statusbars._roi_px(rect, w, h)
    sx1, sx2 = statusbars.slot_bounds(frame, px1, py1, px2, py2)
    if (sx1, sx2) != (px1, px2):
        rect = {**rect, "x1": round(sx1 / w, 4), "x2": round(sx2 / w, 4)}

    hue = statusbars.sample_bar_hue(frame, rect, kind=kind)
    if hue is None:                       # 空条或异常色采不到时使用该条的固定默认色
        hue = float(statusbars.DEFAULT_BARS[kind]["hue"])
    with statusbars.bar_lock:
        statusbars.BAR_CFG[kind] = {**rect, "hue": hue}
    statusbars.mark_bars(source="manual", res=(w, h))   # 手框过的坐标不再被自动定位覆盖
    statusbars.save_bars()
    return JSONResponse({"ok": True, "kind": kind, "rect": rect, "hue": hue})


@router.post("/api/bars/reset")
async def bars_reset():
    try:
        data = json.loads(
            apppaths.default_config_file("bars.json").read_text(encoding="utf-8")
        )
        cfg = {}
        for kind in statusbars.BAR_KINDS:
            item = data["bars"][kind]
            rect = statusbars._clean_rect(item)
            if rect is None:
                raise ValueError(f"默认状态条坐标无效: {kind}")
            cfg[kind] = {**rect, "hue": statusbars._clean_hue(item.get("hue"))}
        if data["source"] not in ("auto", "manual"):
            raise ValueError("默认状态条来源无效")
        res = data["res"]
        if res is not None and (not isinstance(res, list) or len(res) != 2):
            raise ValueError("默认状态条分辨率无效")
        with statusbars.bar_lock:
            jsonstore.write_json(
                statusbars.BAR_FILE, {"bars": cfg, "source": data["source"], "res": res}
            )
            statusbars.BAR_CFG.clear()
            statusbars.BAR_CFG.update(cfg)
            statusbars.BAR_META.update(source=data["source"], res=res)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return JSONResponse(
            {"ok": False, "msg": f"重置状态条失败: {e}"}, status_code=500
        )
    return JSONResponse({"ok": True, "bars": statusbars.bar_snapshot()})


@router.post("/api/bars/autolocate")
async def bars_autolocate(focus: bool = True):
    """在当前画面上自动找三条槽并写入配置（换客户端/换分辨率用）。

    默认先前置游戏窗口——被别的窗口挡住时抓到的是遮挡窗口，底部根本没有那三条槽。
    """
    if focus:
        stamp = screen.grabber.stamp()
        ok, _ = await asyncio.to_thread(window.bring_to_front)
        if ok:
            await asyncio.to_thread(screen.grabber.wait_fresh, stamp, 1.5)
        await asyncio.sleep(0.15)          # 等遮罩/过渡动画过去
    ok, msg, cfg = await asyncio.to_thread(statusbars.autolocate_bars, screen.grabber.snapshot())
    if not ok:
        return JSONResponse({"ok": False, "msg": msg})
    return JSONResponse({"ok": True, "msg": msg, "bars": cfg})


@router.get("/api/bars/preview")
async def bars_preview():
    """把三个 ROI 画在当前画面上，用来核对框得准不准。"""
    jpg = render.encode(statusbars.bars_debug_frame(screen.grabber.snapshot()), width=None, quality=90)
    return Response(content=jpg, media_type="image/jpeg")
