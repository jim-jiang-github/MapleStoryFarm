# -*- coding: utf-8 -*-
"""挂机（自动打怪）接口与面板 UI 状态。"""
from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from capture import screen
from runtime import botrun
from runtime import uistate
from vision import charfinder
from vision import detector
from vision import statusbars

router = APIRouter()


# ---------------- 挂机（自动打怪）接口 ----------------
@router.get("/api/bot")
async def bot_get():
    """当前挂机参数 + 这一轮在干什么（面板上「状态」那一行就是这里来的）。"""
    cfg, st = botrun.game_bot.snapshot()
    # 老配置没有 base_w（技能范围是按哪个画面宽度量的）。开面板时用当前画面
    # 宽度补上：这一刻的尺寸基本就是当初拖框时的尺寸，补完以后换分辨率 / 换
    # 系统缩放才能等比换算；不补的话只能一直按 1:1 用（换尺寸就缩水/超伸）。
    if not cfg.get("base_w"):
        cw = screen.grabber.client_size[0]
        if cw:
            cfg = botrun.game_bot.update_cfg({"base_w": int(cw)})
    with charfinder.char_lock:
        has_char = charfinder.char_state["tpl"] is not None
    with statusbars.bar_lock:
        hp = statusbars.bar_state["values"].get("hp")
    return JSONResponse({
        "cfg": cfg, "status": st, "hp": hp,
        "input": botrun.game_bot.input_info(),      # 现在实际用硬件还是软件注入
        "foreground": botrun._game_foreground(),
        "has_char": has_char,
        "detect_on": detector.det_state["enabled"],
        "window_found": screen.grabber.window_found,
    })


@router.post("/api/bot/set")
async def bot_set(payload: dict = Body(...)):
    """改挂机参数（可只传一部分）。传了 on 就走开关那条路，保证线程起停一致。"""
    data = dict(payload or {})
    on = data.pop("on", None)
    auto_supplies = data.pop("auto_supplies", None)
    # 技能范围是像素、按「量的时候画面多宽」才有意义：前端拖框用的就是当前
    # 画面的像素，所以保存技能的同时把基准宽度记下来。以后换分辨率 / 换系统
    # 缩放（游戏 DPI-unaware，窗口会被位图拉伸）/ RDP 重连，都能按比例复原。
    if "skills" in data and "base_w" not in data:
        cw = screen.grabber.client_size[0]
        if cw:
            data["base_w"] = int(cw)
    cfg = botrun.game_bot.update_cfg(data)
    if on is not None:
        cfg["on"] = botrun.game_bot.set_on(on)
    if auto_supplies is not None:
        cfg["auto_supplies"] = botrun.game_bot.set_auto_supplies(auto_supplies)
    return JSONResponse({"cfg": cfg})


@router.post("/api/bot/toggle")
async def bot_toggle():
    cfg, _ = botrun.game_bot.snapshot()
    on = botrun.game_bot.set_on(not cfg["on"])
    if not on:
        botrun.game_bot.release_all()      # 关掉时把按住的键全部松开，别让角色一直跑
    cfg, st = botrun.game_bot.snapshot()
    return JSONResponse({"on": on, "cfg": cfg, "status": st})


@router.post("/api/bot/auto-toggle")
async def bot_auto_toggle():
    """自动回血/回魔/拾取的独立开关，和挂机互不影响。"""
    cfg, _ = botrun.game_bot.snapshot()
    on = botrun.game_bot.set_auto_supplies(not cfg.get("auto_supplies", False))
    cfg, st = botrun.game_bot.snapshot()
    return JSONResponse({"on": on, "cfg": cfg, "status": st})


# ---------------- 面板 UI 状态（哪张技能卡被选中） ----------------
@router.get("/api/ui")
async def ui_get():
    """面板的纯显示状态。目前只有 skill_focus：画面上只画哪一张技能的范围。"""
    with uistate.ui_lock:
        return JSONResponse(dict(uistate.ui_state))


@router.post("/api/ui/set")
async def ui_set(payload: dict = Body(...)):
    """设置选中的技能卡：skill_focus = 第几张（-1 / 越界 = 不选，全画）。

    只影响画面上的框画哪几个，不影响 bot 的打击顺序——不传 skills，
    cfg 一个字都不动。
    """
    data = dict(payload or {})
    if "skill_focus" in data:
        try:
            f = int(data["skill_focus"])
        except (TypeError, ValueError):
            f = -1
        with uistate.ui_lock:
            uistate.ui_state["skill_focus"] = f if f >= 0 else -1
        uistate._save_ui_state()
    with uistate.ui_lock:
        return JSONResponse(dict(uistate.ui_state))
