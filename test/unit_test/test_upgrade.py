# -*- coding: utf-8 -*-
"""升级提示识别与挂机鼠标出口测试。

跑法：python test/unit_test/test_upgrade.py
不接触真实鼠标、串口或游戏窗口。
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "webui"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from runtime import botrun, partyinvite, upgrade  # noqa: E402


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


print("[1] 升级提示模板合成与识别")
raw = cv2.imread(str(upgrade.TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
check("透明模板存在", raw is not None and raw.shape[2] == 4,
      None if raw is None else raw.shape)
if raw is not None:
    rgb = raw[:, :, :3]
    alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
    patch_image = (rgb * alpha + 255 * (1 - alpha)).astype(np.uint8)
    frame = np.full((320, 420, 3), 255, dtype=np.uint8)
    frame[40:40 + raw.shape[0], 60:60 + raw.shape[1]] = patch_image
    match = upgrade.match_upgrade(frame)
    check("识别到升级提示", match is not None, match)
    if match is not None:
        score, x, y, width, height, scale = match
        check("匹配置信度足够高", score >= 0.99, score)
        check("匹配框位置正确", (x, y) == (60, 40), (x, y))
        check("模板尺寸正确", (width, height) == (189, 127), (width, height))
        check("确认按钮相对坐标", upgrade.CONFIRM_REL == (90.0, 112.0),
              upgrade.CONFIRM_REL)

print("[2] 鼠标出口跟随界面选中的全局入口")
with patch.object(partyinvite, "_input_sender",
                  return_value=SimpleNamespace(active_route=lambda: "hid")):
    check("选择 CH9329 时全部走硬件", partyinvite.input_route() == "hid",
          partyinvite.input_route())
with patch.object(partyinvite, "_input_sender",
                  return_value=SimpleNamespace(
                      active_route=lambda: "soft", hid=object())):
    check("选择软件时即使硬件在线也走软件",
          partyinvite.input_route() == "soft", partyinvite.input_route())

print("[3] 两条出口都只发一次左键点击，并把鼠标挪到右上角")
frame = np.zeros((127, 189, 3), dtype=np.uint8)
for expected in ("hid", "soft"):
    events = []

    def move(point, frame_point=None, frame=None):
        events.append(("move", point))
        return expected

    def button(down, frame_point=None, frame=None):
        events.append(("button", down))

    with (
        patch.object(partyinvite, "_move_cursor", side_effect=move),
        patch.object(partyinvite, "_mouse_button", side_effect=button),
        patch.object(partyinvite, "_primary_screen_size", return_value=(1920, 1080)),
        patch.object(partyinvite, "monitor_rect_for_point",
                     return_value=(0, 0, 1920, 1080)),
        patch.object(partyinvite, "_focus_game"),
        patch.object(partyinvite.time, "sleep"),
    ):
        route = partyinvite.click_point(
            (300, 400), "upgrade-confirm", frame_point=(90, 112), frame=frame)
    check(f"{expected} 点击返回所选出口", route == expected, route)
    check(f"{expected} 点击后停到右上角",
          events == [("move", (300, 400)), ("button", True),
                     ("button", False), ("move", (1918, 1))], events)

print("[4] 自动升级常驻生效")
with patch.object(botrun.game_bot, "snapshot",
                  return_value=({"on": True}, {})):
    state = upgrade.status()
check("挂机状态被读到", state.get("bot_on") is True, state)
check("挂机开启时自动升级生效", state.get("active") is True, state)

with patch.object(botrun.game_bot, "snapshot",
                  return_value=({"on": False}, {})):
    state = upgrade.status()
check("挂机关闭后自动升级仍生效", state.get("active") is True, state)

print(f"\n{ok} passed, {fail} failed")
if fail:
    raise SystemExit(1)
