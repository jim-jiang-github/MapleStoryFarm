# -*- coding: utf-8 -*-
"""组队邀请截图回归与 CH9329 点击坐标测试。

跑法：python test/unit_test/test_partyinvite.py
不接触真实串口、鼠标或游戏窗口。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "webui"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from bot import config as botconfig  # noqa: E402
from inputs import hid  # noqa: E402
from runtime import partyinvite  # noqa: E402


ok = 0
fail = 0


def check(name, cond, got=None):
    global ok, fail
    if cond:
        ok += 1
        print("  ok   " + name)
    else:
        fail += 1
        print("  FAIL " + name + " -> " + repr(got))


image_path = Path(__file__).resolve().parent / "assets" / "party" / "party_invite.png"
frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

print("[0] default state")
check("auto party invite enabled by default", partyinvite.status()["enabled"] is True,
      partyinvite.status()["enabled"])

print("[1] 组队邀请截图识别")
check("测试图片存在", frame is not None, image_path)
if frame is not None:
    check("截图尺寸为 1366x768", frame.shape[:2] == (768, 1366), frame.shape)
    match = partyinvite.match_party_invite(frame)
    check("识别到组队邀请", match is not None, match)
else:
    match = None

if match is not None:
    score, x, y, width, height, scale = match
    check("匹配置信度足够高", score >= 0.98, score)
    check("邀请框位于右下方", abs(x - 966) <= 2 and abs(y - 657) <= 2,
          (x, y))
    check("模板尺寸正确", (width, height) == (200, 56), (width, height))

print("[2] 邀请框到确定按钮的坐标换算")
if match is not None:
    cx = x + partyinvite.ACCEPT_REL[0] * scale
    cy = y + partyinvite.ACCEPT_REL[1] * scale
    check("画面内确定按钮坐标", abs(cx - 1156.5) <= 1 and abs(cy - 668) <= 1,
          (cx, cy))

    original_region = partyinvite._frame_region
    partyinvite._frame_region = lambda _frame: {
        "left": 149, "top": 52, "width": 1366, "height": 768,
    }
    try:
        point = partyinvite._screen_point(frame, cx, cy)
    finally:
        partyinvite._frame_region = original_region
    check("映射到主屏幕坐标", point == (1306, 720), point)

print("[3] CH9329 绝对鼠标帧")
screen_w, screen_h = 1920, 1080
point_x, point_y = 1306, 720
raw_frame = hid.absolute_mouse_frame(point_x, point_y, screen_w, screen_h)
check("鼠标绝对移动帧命令", raw_frame[3] == hid.CMD_MOUSE_ABS, raw_frame.hex(" "))
check("帧头与长度正确",
      raw_frame[:5] == bytes.fromhex("57 AB 00 04 07") and len(raw_frame) == 13,
      raw_frame.hex(" "))
check("校验和正确", (sum(raw_frame[:-1]) & 0xFF) == raw_frame[-1],
      raw_frame.hex(" "))

raw_x = int.from_bytes(raw_frame[7:9], "little")
raw_y = int.from_bytes(raw_frame[9:11], "little")
mapped_x = raw_x * screen_w / 4096
mapped_y = raw_y * screen_h / 4096
check("CH9329 坐标回到目标点", abs(mapped_x - point_x) <= 2 and abs(mapped_y - point_y) <= 2,
      (mapped_x, mapped_y))

left_down = hid.relative_mouse_frame(buttons=hid.MOUSE_BTN_LEFT)
left_up = hid.relative_mouse_frame(buttons=0)
check("左键按下帧", left_down[6] == hid.MOUSE_BTN_LEFT, left_down.hex(" "))
check("左键抬起帧", left_up[6] == 0, left_up.hex(" "))

print("[4] UIPI 检查服从界面选择的全局出口")
original_sender = partyinvite._input_sender
try:
    partyinvite._input_sender = lambda: SimpleNamespace(
        active_route=lambda: "hid", hid=object())
    check("选择 CH9329 时不受 UIPI 限制",
          partyinvite._uipi_would_block_click() is False)
finally:
    partyinvite._input_sender = original_sender

print("[5] 社区功能面板模板与退出按钮坐标")
panel_path = Path(__file__).parent / "assets" / "party" / "party_panel.png"
panel = cv2.imread(str(panel_path), cv2.IMREAD_COLOR)
check("面板测试图片已保存", panel is not None)
if panel is not None:
    frame = np.full((768, 1366, 3), 28, dtype=np.uint8)
    panel_x, panel_y = 500, 120
    frame[panel_y:panel_y + panel.shape[0], panel_x:panel_x + panel.shape[1]] = panel
    panel_match = partyinvite.match_party_panel(frame)
    check("能识别到社区功能面板", panel_match is not None, panel_match)
    if panel_match is not None:
        pscore, px, py, pw, ph, pscale = panel_match
        check("面板匹配置信度足够高", pscore >= 0.98, pscore)
        check("面板位置正确", abs(px - panel_x) <= 2 and abs(py - panel_y) <= 2,
              (px, py))
        check("面板尺寸正确", (pw, ph) == (panel.shape[1], panel.shape[0]), (pw, ph))
        exit_x = px + partyinvite.EXIT_REL[0] * pscale
        exit_y = py + partyinvite.EXIT_REL[1] * pscale
        check("退出按钮坐标正确",
              abs(exit_x - (panel_x + 215)) <= 2
              and abs(exit_y - (panel_y + 368.5)) <= 2, (exit_x, exit_y))

print("[6] 退出成功界面识别与关闭按钮坐标")
left_path = Path(__file__).parent / "assets" / "party" / "party_panel_left.png"
left_panel = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
check("退出成功测试图片已保存", left_panel is not None)
if left_panel is not None:
    left_frame = np.full((768, 1366, 3), 28, dtype=np.uint8)
    left_x, left_y = 500, 120
    left_frame[left_y:left_y + left_panel.shape[0],
               left_x:left_x + left_panel.shape[1]] = left_panel
    left_match = partyinvite.match_party_left_panel(left_frame)
    check("能识别退出成功界面", left_match is not None, left_match)
    if left_match is not None:
        lscore, lx, ly, lw, lh, lscale = left_match
        check("退出成功匹配置信度足够高", lscore >= 0.98, lscore)
        check("退出成功面板位置正确",
              abs(lx - left_x) <= 2 and abs(ly - left_y) <= 2, (lx, ly))
        close_x = lx + partyinvite.CLOSE_REL[0] * lscale
        close_y = ly + partyinvite.CLOSE_REL[1] * lscale
        check("关闭按钮坐标正确",
              abs(close_x - (left_x + 294.5)) <= 2
              and abs(close_y - (left_y + 9.5)) <= 2, (close_x, close_y))

    if panel is not None:
        pre_frame = np.full((768, 1366, 3), 28, dtype=np.uint8)
        pre_frame[120:120 + panel.shape[0], 500:500 + panel.shape[1]] = panel
        check("退出前界面不会误判为退出成功",
              partyinvite.match_party_left_panel(pre_frame) is None)

print("[7a] 组队快捷键读取全局配置")
check("默认组队键是 P", botconfig.DEFAULTS.get("party_key") == "KeyP",
      botconfig.DEFAULTS.get("party_key"))
check("组队键合法值包含 KeyP", "KeyP" in botconfig.ENUMS.get("party_key", ()),
      botconfig.ENUMS.get("party_key"))
original_load_cfg = partyinvite._load_bot_cfg
original_focus = partyinvite._focus_game
original_input_sender = partyinvite._input_sender
try:
    partyinvite._load_bot_cfg = lambda: {"party_key": "KeyO"}
    partyinvite._focus_game = lambda: None
    sent = []
    partyinvite._input_sender = lambda: (
        lambda code, down: sent.append((code, down)) or (True, ""))
    partyinvite._press_party_key()
    check("组队按键按下和抬起都读配置", sent == [("KeyO", True), ("KeyO", False)], sent)
finally:
    partyinvite._load_bot_cfg = original_load_cfg
    partyinvite._focus_game = original_focus
    partyinvite._input_sender = original_input_sender

print("[7] 找不到面板时按组队键重试")
original_functions = {
    name: getattr(partyinvite, name)
    for name in ("_uipi_would_block_click", "_press_party_key", "_click_exit",
                 "match_party_panel", "_confirm_left_and_close")
}
original_sleep = partyinvite.time.sleep
original_snapshot = partyinvite.screen.grabber.snapshot
try:
    partyinvite._uipi_would_block_click = lambda: False
    partyinvite.time.sleep = lambda _seconds: None
    partyinvite.screen.grabber.snapshot = lambda: object()
    pressed = []
    clicked = []
    partyinvite._press_party_key = lambda: pressed.append("P")
    partyinvite._click_exit = lambda frame, match: clicked.append(match)
    partyinvite._confirm_left_and_close = lambda: {"ok": True, "attempts": 1}

    partyinvite.match_party_panel = lambda frame: None
    missing = partyinvite.leave_once()
    check("三次都找不到时失败", missing.get("ok") is False, missing)
    check("前两次找不到时各按一次 P", pressed == ["P", "P"], pressed)
    check("找不到时不会乱点退出", clicked == [], clicked)

    pressed.clear()
    results = [None, (0.99, 10, 20, 306, 383, 1.0)]
    partyinvite.match_party_panel = lambda frame: results.pop(0)
    found = partyinvite.leave_once()
    check("按 P 后找到面板即退出", found.get("ok") is True, found)
    check("第二次尝试成功", found.get("attempts") == 2, found)
    check("只按了一次 P", pressed == ["P"], pressed)
    check("点击了一次退出", len(clicked) == 1, clicked)
finally:
    for name, value in original_functions.items():
        setattr(partyinvite, name, value)
    partyinvite.time.sleep = original_sleep
    partyinvite.screen.grabber.snapshot = original_snapshot

print("[8] 确认退出成功后才关闭面板")
close_functions = {
    name: getattr(partyinvite, name)
    for name in ("_uipi_would_block_click", "_click_exit", "_click_close",
                 "match_party_panel", "match_party_left_panel")
}
close_sleep = partyinvite.time.sleep
close_snapshot = partyinvite.screen.grabber.snapshot
try:
    partyinvite._uipi_would_block_click = lambda: False
    partyinvite.time.sleep = lambda _seconds: None
    partyinvite.screen.grabber.snapshot = lambda: object()
    exits = []
    closes = []
    partyinvite._click_exit = lambda frame, match: exits.append(match)
    partyinvite._click_close = lambda frame, match: closes.append(match)
    partyinvite.match_party_panel = lambda frame: (0.99, 10, 20, 306, 383, 1.0)

    partyinvite.match_party_left_panel = lambda frame: None
    unclosed = partyinvite.leave_once()
    check("没识别到退出成功界面时不关窗", unclosed.get("closed") is False, unclosed)
    check("未确认成功时不会点关闭", closes == [], closes)

    closes.clear()
    left_results = [None, (0.99, 11, 21, 306, 381, 1.0)]
    partyinvite.match_party_left_panel = lambda frame: left_results.pop(0)
    closed = partyinvite.leave_once()
    check("识别到退出成功界面后关闭", closed.get("closed") is True, closed)
    check("第二次确认成功", closed.get("close_attempts") == 2, closed)
    check("只点了一次退出", len(exits) == 2, exits)
    check("只点了一次关闭", len(closes) == 1, closes)
finally:
    for name, value in close_functions.items():
        setattr(partyinvite, name, value)
    partyinvite.time.sleep = close_sleep
    partyinvite.screen.grabber.snapshot = close_snapshot

print(f"\n{ok} passed, {fail} failed")
if fail:
    raise SystemExit(1)
