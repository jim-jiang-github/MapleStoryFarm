# -*- coding: utf-8 -*-
"""挂机运行时：把识别结果拼成状态快照喂给 bot.Bot，并把守「游戏在前台」这道闸。"""
import ctypes
import time

import win32gui

from capture import screen
from capture import window
from vision import charfinder
from vision import detector
from vision import minimap
from vision import statusbars
from runtime.ability_probe import AbilityPanelProbe
import bot as botmod


# ---------------- 自动打怪（挂机） ----------------
# 决策全在 webui/bot/（什么时候按哪个键）。这里只做三件事：
#   1) 给它喂一份状态快照（人物框 / 血 / 这一帧画出来的怪 / 游戏在不在前台）
#   2) 把攻击范围画到画面上，方便对着画面调距离
#   3) 提供开关和参数接口


_fg_grab_at = 0.0               # 上次抢前台的时刻（限速用）


def _game_foreground():
    """游戏窗口是不是可以安全收按键。

    这是挂机脚本最要紧的一道闸：不是前台就绝不发按键，否则等于往你正在用的
    窗口里打字、按方向键。

    「没有任何窗口持焦」（GetForegroundWindow() == 0）算放行，不是漏洞：
    远程桌面断开、客户端最小化、锁屏这些情况会话还是 Active、窗口都还在，
    但桌面上谁也没拿焦点。这种时候按键打不到别人的窗口（压根没人接收），
    却正是最需要挂机的时候。以前一刀切判成「不在前台」，一断远程就整段停摆。
    """
    hwnd = window.find_game_window()
    if not hwnd:
        return False
    try:
        if win32gui.IsIconic(hwnd) or not win32gui.IsWindowVisible(hwnd):
            return False                 # 最小化/隐藏：没帧可抓，打了也是白打
    except Exception:
        pass
    # 用 win32gui 而不是 ctypes.windll：后者默认按 c_int 返回，64 位句柄会被
    # 截成 32 位，和 find_game_window() 给的整数对不上，闸门就永远判成「不在前台」。
    fg = int(win32gui.GetForegroundWindow())
    if fg == int(hwnd):
        return True
    if fg == 0:
        # 桌面没人持焦，这时候 SendInput 的键根本没有接收方（打了也白打），
        # 顺手把游戏抬回前台。限速是因为这个函数每帧（10Hz）都会被问一次。
        global _fg_grab_at
        now = time.time()
        if now - _fg_grab_at >= 1.5:
            _fg_grab_at = now
            try:
                ctypes.windll.user32.SetForegroundWindow(int(hwnd))
            except Exception:
                pass
        return True
    return False


def game_foreground():
    """供其他运行时模块复用的前台安全闸。"""
    return _game_foreground()


def _bot_state():
    with charfinder.char_lock:
        cbox = charfinder.char_state["box"]
        cts = charfinder.char_state["ts"]
    if cbox is not None and (cts <= 0 or time.time() - cts > charfinder.CHAR_LOST_AFTER):
        cbox = None                      # 遮挡兜底的保持窗也过了：真丢了，别拿旧位置继续打
    with statusbars.bar_lock:
        vals = statusbars.bar_state["values"]
        valid = statusbars.bar_state.get("valid", {})
        # 喝药和界面读同一个 values；valid 只说明这组值是不是本帧识别到的。
        hp = vals.get("hp") if valid.get("hp", True) else None
        mp = vals.get("mp") if valid.get("mp", True) else None
    with detector.det_lock:
        mons = list(detector.det_state["vis"])
        detect_on = bool(detector.det_state["enabled"])
        drops = list(detector.det_state.get("drops") or []) if detect_on else []
    cfg = game_bot.snapshot()[0]
    detector.set_detect_drop(cfg.get("pick_detect", False))
    # 画面尺寸：丢定位时 bot 靠它决定往画面哪边找回来，技能范围换算也要用
    # （client_size 在窗口丢/最小化时是 (0,0)，那种时候给 None 走停手逻辑）
    cw, chh = screen.grabber.client_size
    size = (int(cw), int(chh)) if cw and chh else None
    # 小地图黄点：低帧率时按实际抓屏帧率放宽新鲜窗口，避免每帧都被当成
    # 「黄点丢失」而开放边界；真正的防越界由 bot 的制动余量/预测/失效封锁负责。
    with minimap.mm_lock:
        d = minimap.mm_state["dot"]
        v = minimap.mm_state.get("view")
        hud = minimap.mm_state.get("hud")
        dts = minimap.mm_state["ts"]
    fps = float(getattr(screen.grabber, "capture_fps", 0) or 0)
    dot_stale = max(botmod.MM_DOT_STALE, min(2.5, 2.5 / max(1.0, fps)))
    fresh = dts > 0 and time.time() - dts <= dot_stale
    dot = d if (d and fresh) else None
    view = v if (v and fresh) else None
    hud = hud if (hud and fresh) else None
    return {"fg": _game_foreground(), "hp": hp, "mp": mp, "char": cbox,
            "size": size, "monsters": mons, "dot": dot, "view": view,
            "hud": hud, "detect_on": detect_on, "drops": drops}


def _char_screen_x():
    """当前人物中心的屏幕 X；只给范围线/怪物投影做相机锚点。

    边界判定仍只吃小地图黄点。这里借已有的名牌识别把视野横向投影对齐
    到屏幕上的真实人物，避免相机被地图边缘钳住后右侧范围线偏左。
    """
    with charfinder.char_lock:
        box = charfinder.char_state.get("box")
        seen_at = float(charfinder.char_state.get("ts") or 0.0)
    if not box or seen_at <= 0.0 or time.time() - seen_at > 0.35:
        return None
    try:
        return (float(box[0]) + float(box[2])) / 2.0
    except (TypeError, ValueError, IndexError):
        return None


ability_probe = AbilityPanelProbe(
    screen.grabber.wait_for_frame, _game_foreground)
game_bot = botmod.Bot(_bot_state, defer_sender=True,
                      startup_hook=ability_probe)
# 上次关着/开着都不自动续跑：重启服务器就自己开始按键盘太吓人了。
# 参数（血线、距离…）照旧从 botconf.json 读，只有开关强制回关。
game_bot.update_cfg({
    "on": False, "auto_supplies": False, "auto_hp": False, "auto_mp": False,
}, save=False, source="startup")
minimap.set_config_source(lambda: game_bot.snapshot()[0])
minimap.set_frame_source(lambda: screen.grabber.snapshot())
minimap.set_frame_waiter(screen.grabber.wait_for_frame)
minimap.set_player_screen_x_source(_char_screen_x)

_launch_mode = None


def set_launch_mode(mode):
    global _launch_mode
    _launch_mode = mode


def start():
    game_bot.set_input_override({"normal": "hid", "admin": "soft"}.get(_launch_mode))
    game_bot.sender.start()


def stop():
    game_bot.stop()


def stop_for_profile_switch():
    game_bot.set_on(False, save=False, source="profile-switch")
    game_bot.set_auto_supplies(False, save=False)
    game_bot.release_all()


def prepare_profile_reload():
    from bot import config
    from infra import paths

    config.CONF_FILE = paths.data_file("botconf.json")
    botmod.CONF_FILE = config.CONF_FILE


def reload_profile():
    from bot import config

    game_bot.release_all()
    cfg = config.load_cfg()
    cfg["on"] = False
    cfg["auto_supplies"] = False
    cfg["auto_hp"] = False
    cfg["auto_mp"] = False
    game_bot.update_cfg(cfg, save=False, source="profile-reload")
