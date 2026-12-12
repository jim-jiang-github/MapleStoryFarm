# -*- coding: utf-8 -*-
"""状态条受伤闪动过滤：红框识别与冻结恢复。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webui"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from vision import statusbars  # noqa: E402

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


def frame_with(rect, fill_color, red_border):
    frame = np.full((768, 1366, 3), 40, dtype=np.uint8)
    x1, y1, x2, y2 = statusbars._roi_px(rect, 1366, 768)
    frame[y1:y2, x1:x2] = fill_color
    if red_border:
        cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 1)
    return frame


print("[状态条闪动] 槽外红框才当作受伤闪动")
hp_rect = statusbars.BAR_CFG["hp"]
mp_rect = statusbars.BAR_CFG["mp"]
cfg = {"hp": hp_rect}
check("HP 红色填充本身不算闪动",
      not statusbars.bars_damage_flash(frame_with(hp_rect, (0, 0, 220), False), cfg))
check("HP 红框 + 红色填充算闪动",
      statusbars.bars_damage_flash(frame_with(hp_rect, (0, 0, 220), True), cfg))
cfg = {"mp": mp_rect}
check("MP 正常蓝色不算闪动",
      not statusbars.bars_damage_flash(frame_with(mp_rect, (220, 120, 20), False), cfg))
check("MP 红框算闪动",
      statusbars.bars_damage_flash(frame_with(mp_rect, (220, 120, 20), True), cfg))

print("[状态条闪动] 冻结最多一秒，之后恢复测量")
started = {}
check("第一帧开始冻结", statusbars._flash_freeze_active("hp", 10.0, started))
check("0.9 秒仍冻结", statusbars._flash_freeze_active("hp", 10.9, started))
check("1.0 秒恢复测量", not statusbars._flash_freeze_active("hp", 11.0, started))
check("另一个槽独立计时", statusbars._flash_freeze_active("mp", 11.0, started))

print("[状态条] 相邻槽闪亮时不能跨槽放大分母")
frame = np.full((768, 1366, 3), 40, dtype=np.uint8)
hp_rect = statusbars.BAR_CFG["hp"]
mp_rect = statusbars.BAR_CFG["mp"]
hx1, hy1, hx2, hy2 = statusbars._roi_px(hp_rect, 1366, 768)
mx1, my1, mx2, my2 = statusbars._roi_px(mp_rect, 1366, 768)
fill_end = hx1 + int((hx2 - hx1) * 0.8)
frame[hy1:hy2, hx1:fill_end] = (0, 0, 220)
frame[hy1:hy2, fill_end:mx2] = (225, 225, 225)
x_limits = {k: statusbars._bar_x_limits(k, statusbars.BAR_CFG, 1366, 768)
            for k in statusbars.BAR_KINDS}
limited = statusbars.measure_bar(frame, hp_rect, hp_rect.get("hue"), x_limits["hp"])
unlimited = statusbars.measure_bar(frame, hp_rect, hp_rect.get("hue"))
check("相邻亮区不把 HP 分母翻倍",
      limited is not None and unlimited is not None
      and limited > 0.7 and unlimited < limited * 0.7,
      (limited, unlimited))

print("[状态条] 黑屏时沿用上一次有效血量")
black = np.zeros((768, 1366, 3), dtype=np.uint8)
normal = np.full((768, 1366, 3), 80, dtype=np.uint8)
check("纯黑帧判定为切图黑屏", statusbars.bars_black_frame(black))
check("普通暗画面不算黑屏", not statusbars.bars_black_frame(normal))
black_info = statusbars.bars_black_info(black)
check("黑屏状态带检测指标",
      black_info["black"] and black_info["mean"] == 0.0
      and black_info["bright_ratio"] == 0.0, black_info)
statusbars.bar_state["values"]["hp"] = 70.0
out = statusbars.bars_overlay_frame(black)
b, g, r = cv2.split(out)
line = ((r > 180) & (b > 180) & (g < 120))[746:758, :].sum(axis=0)
col = int(np.argmax(line))
check("黑屏竖线保持 70%", 580 <= col <= 583, col)
statusbars.bar_state["values"]["hp"] = None

print("\n通过 {} / {}".format(ok, ok + fail))
sys.exit(1 if fail else 0)
