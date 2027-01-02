# -*- coding: utf-8 -*-
"""挂机（自动打怪）接口与面板 UI 状态。"""
import asyncio

from fastapi import Body
from fastapi.responses import JSONResponse
from fastapi import APIRouter

from bot import config as botconfig
from capture import screen
from capture import window
from inputs import keymap
from runtime import botrun
from runtime import uistate
from vision import charfinder
from vision import detector
from vision import statusbars

router = APIRouter()


@router.get("/api/bot/modes")
async def bot_modes():
    """打怪模式目录：前端下拉框动态生成选项，后续新增模式只需改后端目录。"""
    cfg, _ = botrun.game_bot.snapshot()
    modes = []
    for item in botconfig.BOT_MODES:
        row = dict(item)
        row["cfg"] = dict(item.get("cfg") or {})
        modes.append(row)
    return JSONResponse({"modes": modes, "current": botconfig.bot_mode_id(cfg)})


async def _focus_game_for_bot_start():
    """开挂机前先把游戏窗口抬到前台，让第一帧状态和按键都发给游戏。"""
    try:
        return await asyncio.to_thread(window.bring_to_front)
    except Exception as e:
        return False, f"前置失败：{e}"


def _auto_enable_detector_on_bot_start(prev_on, desired_on, cfg=None):
    """默认在开始挂机时顺带拉起 YOLO；掉落检测拾取开启时也必须拉起。"""
    if (desired_on and not prev_on) or (cfg or {}).get("pick_detect"):
        detector.ensure_enabled()


def _send_mobile_key(key):
    """手机快捷按钮：确认游戏在前台后，从统一输入出口短按一次。"""
    if not botrun._game_foreground():
        return False, "foreground", "游戏不在前台，已阻止发送"
    sender = botrun.game_bot.sender
    pulse = getattr(sender, "pulse", None)
    if not callable(pulse):
        return False, "", "当前输入出口不支持单次按键"
    try:
        ok, route = pulse(key, 80)
    except Exception as e:  # noqa: BLE001
        return False, "", f"{type(e).__name__}: {e}"
    return bool(ok), route, getattr(sender, "err", "") or ""


@router.post("/api/bot/mobile-key")
async def bot_mobile_key():
    """手机快捷按钮点击时发送配置里的快捷键。"""
    cfg, _ = botrun.game_bot.snapshot()
    key = str(cfg.get("mobile_key") or "").strip()
    if not key or key not in keymap.CODE_VK:
        return JSONResponse({"error": "请先在「手机快捷按钮」里设置快捷键"}, status_code=400)
    ok, route, err = await asyncio.to_thread(_send_mobile_key, key)
    info = botrun.game_bot.input_info()
    if route == "foreground":
        return JSONResponse({"error": err, "input": info}, status_code=409)
    if not ok:
        return JSONResponse({"error": err or "按键发送失败", "input": info},
                            status_code=502)
    return JSONResponse({"ok": True, "key": key, "route": route, "input": info})


@router.post("/api/bot/custom-key")
async def bot_custom_key(payload: dict | None = Body(default=None)):
    """执行一条自定义按键配置；index 对应配置里的 custom_keys 顺序。"""
    data = dict(payload or {})
    try:
        index = int(data.get("index"))
    except (TypeError, ValueError):
        return JSONResponse({"error": "缺少自定义按键序号"}, status_code=400)
    cfg, _ = botrun.game_bot.snapshot()
    entries = cfg.get("custom_keys") if isinstance(cfg.get("custom_keys"), list) else []
    if index < 0 or index >= len(entries) or not isinstance(entries[index], dict):
        return JSONResponse({"error": "自定义按键不存在"}, status_code=404)
    entry = entries[index]
    name = str(entry.get("name") or "").strip() or f"自定义按键 {index + 1}"
    key = str(entry.get("key") or "").strip()
    action = str(entry.get("action") or "").strip()
    if not key or key not in keymap.CODE_VK:
        return JSONResponse({"error": f"请先为自定义按键 {index + 1} 设置键盘按键"},
                            status_code=400)
    if action != "send_once":
        return JSONResponse({"error": "这个自定义按键的功能暂不支持"}, status_code=400)
    ok, route, err = await asyncio.to_thread(_send_mobile_key, key)
    info = botrun.game_bot.input_info()
    if route == "foreground":
        return JSONResponse({"error": err, "input": info}, status_code=409)
    if not ok:
        return JSONResponse({"error": err or "按键发送失败", "input": info},
                            status_code=502)
    return JSONResponse({
        "ok": True, "index": index, "name": name, "key": key, "action": action,
        "route": route, "input": info,
    })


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
    prev_cfg, _ = botrun.game_bot.snapshot()
    on = data.pop("on", None)
    auto_supplies = data.pop("auto_supplies", None)
    focus_ok, focus_msg = True, ""
    # 技能范围是像素、按「量的时候画面多宽」才有意义：前端拖框用的就是当前
    # 画面的像素，所以保存技能的同时把基准宽度记下来。以后换分辨率 / 换系统
    # 缩放（游戏 DPI-unaware，窗口会被位图拉伸）/ RDP 重连，都能按比例复原。
    if "skills" in data and "base_w" not in data:
        cw = screen.grabber.client_size[0]
        if cw:
            data["base_w"] = int(cw)
    cfg = botrun.game_bot.update_cfg(data)
    if on is not None:
        if on and not prev_cfg.get("on"):
            focus_ok, focus_msg = await _focus_game_for_bot_start()
            _auto_enable_detector_on_bot_start(prev_cfg.get("on"), on, cfg)
        cfg["on"] = botrun.game_bot.set_on(on, source="api:set")
    if auto_supplies is not None:
        cfg["auto_supplies"] = botrun.game_bot.set_auto_supplies(auto_supplies)
    if cfg.get("on") and cfg.get("pick_detect"):
        detector.ensure_enabled()
        detector.set_detect_drop(True)
    else:
        detector.set_detect_drop(False)
        with detector.det_lock:
            detector.det_state["drops"] = []
    if on is not None and not cfg.get("on"):
        detector.disable()
    # 挂机或自动补给运行时保持决策线程；Buff 只随挂机运行。
    botrun.game_bot.ensure_active()
    return JSONResponse({"cfg": cfg, "focus_ok": focus_ok, "focus_msg": focus_msg})


@router.post("/api/bot/togo-reset")
async def bot_togo_reset():
    """把当前时刻设为 ToGo 固定循环起点（刚吃到 Buff 时点）。"""
    cfg = botrun.game_bot.reset_togo_time()
    return JSONResponse({"ok": True, "cfg": cfg})


@router.post("/api/bot/reset-pots")
async def bot_reset_pots(payload: dict | None = Body(default=None)):
    """清零血药/魔法药每格计数；不改配置，也不重置冷却。

    payload.kind 可传 hp/mp，只清对应一组；不传则两组都清。
    """
    kind = str((payload or {}).get("kind") or "").strip().lower()
    botrun.game_bot.reset_pot_counts(kind if kind in ("hp", "mp") else None)
    cfg, st = botrun.game_bot.snapshot()
    return JSONResponse({"ok": True, "cfg": cfg, "status": st})


@router.post("/api/bot/toggle")
async def bot_toggle(payload: dict = Body(default=None)):
    cfg, _ = botrun.game_bot.snapshot()
    data = dict(payload or {})
    if "on" in data:
        desired = bool(data["on"])
    else:
        desired = not cfg["on"]
    focus_ok, focus_msg = True, ""
    if desired and not cfg["on"]:
        focus_ok, focus_msg = await _focus_game_for_bot_start()
        _auto_enable_detector_on_bot_start(cfg["on"], desired, cfg)
    on = botrun.game_bot.set_on(desired, source="api:toggle")
    if not on:
        detector.disable()
        botrun.game_bot.release_all()      # 关掉时把按住的键全部松开，别让角色一直跑
    cfg, st = botrun.game_bot.snapshot()
    return JSONResponse({"on": on, "cfg": cfg, "status": st,
                         "focus_ok": focus_ok, "focus_msg": focus_msg})


@router.post("/api/bot/auto-toggle")
async def bot_auto_toggle(payload: dict = Body(default=None)):
    """自动补给开关；kind=hp/mp 时分别控制，缺省保持旧版总开关行为。"""
    cfg, _ = botrun.game_bot.snapshot()
    data = dict(payload or {})
    kind = str(data.get("kind") or "").strip().lower()
    if kind in ("hp", "mp"):
        current = cfg.get(f"auto_{kind}")
        if current is None:
            current = cfg.get("auto_supplies", False)
        desired = bool(data["on"]) if "on" in data else not bool(current)
        on = botrun.game_bot.set_auto_potion(kind, desired)
    else:
        desired = bool(data["on"]) if "on" in data else not cfg.get("auto_supplies", False)
        on = botrun.game_bot.set_auto_supplies(desired)
    cfg, st = botrun.game_bot.snapshot()
    return JSONResponse({"on": on, "kind": kind, "cfg": cfg, "status": st})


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
