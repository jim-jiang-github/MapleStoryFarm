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


image_path = Path(__file__).resolve().parent / "assets" / "party_invite.png"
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

print(f"\n{ok} passed, {fail} failed")
if fail:
    raise SystemExit(1)
