# -*- coding: utf-8 -*-
"""状态条闪动实时识别、叠加线和真实截图回归测试。"""
import copy
import sys
from pathlib import Path
from unittest.mock import patch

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


def partial_frame(rect, ratio, fill_color, empty_color=(215, 215, 215)):
    frame = np.full((768, 1366, 3), 40, dtype=np.uint8)
    x1, y1, x2, y2 = statusbars._roi_px(rect, 1366, 768)
    frame[y1:y2, x1:x2] = empty_color
    fill_end = x1 + int(round((x2 - x1) * ratio))
    frame[y1:y2, x1 + 1:max(x1 + 2, fill_end - 1)] = fill_color
    return frame


def marker_pixels(out, frame, rect, kind):
    h, w = frame.shape[:2]
    changed = (np.abs(out.astype(np.int16) - frame.astype(np.int16)).sum(axis=2) > 30)
    b, g, r = cv2.split(out)
    if kind == "hp":
        marker = (b > 180) & (r > 180) & (g < 120) & changed
    else:
        # MP 线的 BGR 是 (0, 255, 255)。
        marker = (g > 180) & (r > 180) & (b < 120) & changed
    x1, y1, x2, y2 = statusbars._roi_px(rect, w, h)
    return marker[max(0, y1 - 24):min(h, y2 + 20), x1:x2], x1


def marker_column(out, frame, rect, kind):
    area, x1 = marker_pixels(out, frame, rect, kind)
    return x1 + int(np.argmax(area.sum(axis=0)))


print("[状态条闪动] 红框只在状态槽边界上识别")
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

print("[状态条读数] 常态红色和暗色闪动都按当前帧测量")
limits = {k: statusbars._bar_x_limits(k, statusbars.BAR_CFG, 1366, 768)
          for k in statusbars.BAR_KINDS}
hp_frame = partial_frame(hp_rect, 199 / 508.0, (20, 20, 120))
hp_value = statusbars.measure_bar(hp_frame, hp_rect, hp_rect.get("hue"), limits["hp"])
check("HP 199/508 深红闪动实时读成约 39%",
      hp_value is not None and abs(hp_value - 199 / 508.0) < 0.015,
      (199 / 508.0, hp_value))
mp_frame = partial_frame(mp_rect, 926 / 1303.0, (140, 80, 0))
mp_value = statusbars.measure_bar(mp_frame, mp_rect, mp_rect.get("hue"), limits["mp"])
check("MP 926/1303 深蓝闪动实时读成约 71%",
      mp_value is not None and abs(mp_value - 926 / 1303.0) < 0.015,
      (926 / 1303.0, mp_value))

print("[状态条叠加层] 不再显示 HOLD")
hold_label = statusbars._bar_overlay_label("hp", 0.327)
check("闪动帧只显示当前百分比", hold_label == "HP 32.7%", hold_label)
check("标签不含 HOLD", "HOLD" not in hold_label and "hold" not in hold_label, hold_label)

asset_dir = Path(__file__).resolve().parent / "test_assets"
hp_cases = (
    ("bars_hp_normal.png", 205, 508, False),
    ("bars_hp_flash_1.png", 204, 508, True),
    ("bars_hp_flash_2.png", 197, 508, True),
)
hp_assets = [(name, current, maximum, flash,
              cv2.imread(str(asset_dir / name)))
             for name, current, maximum, flash in hp_cases]

print("[真实截图] HP 常态和两张受伤闪动帧")
check("三张 HP 测试截图都存在且可解码",
      all(frame is not None for _, _, _, _, frame in hp_assets),
      [str(asset_dir / name) for name, _, _, _, frame in hp_assets if frame is None])
if all(frame is not None for _, _, _, _, frame in hp_assets):
    ah, aw = hp_assets[0][4].shape[:2]
    hp_cfg = statusbars.bar_snapshot()
    hp_limits = statusbars._bar_x_limits("hp", hp_cfg, aw, ah)
    state_before = copy.deepcopy(statusbars.bar_state)
    try:
        statusbars.bar_state["values"] = {"hp": 90.0, "mp": 90.0, "exp": 90.0}
        for name, current, maximum, flash, frame in hp_assets:
            expected = current / maximum
            actual = statusbars.measure_bar(
                frame, hp_cfg["hp"], hp_cfg["hp"].get("hue"), hp_limits)
            bounds = statusbars._bar_inner_bounds(frame, hp_cfg["hp"], hp_limits)
            check(f"{name} 实时测量 {current}/{maximum}",
                  actual is not None and abs(actual - expected) < 0.01,
                  (expected, actual))
            check(f"{name} 闪动判定为 {flash}",
                  statusbars.bars_damage_flash(frame, hp_cfg) is flash)
            out = statusbars.bars_overlay_frame(frame)
            got_col = marker_column(out, frame, hp_cfg["hp"], "hp")
            expected_col = (bounds[0]
                            + int(round((bounds[2] - bounds[0]) * actual)))
            check(f"{name} 叠加线使用当前帧读数，不沿用 90%",
                  abs(got_col - expected_col) <= 1, (got_col, expected_col))
    finally:
        statusbars.bar_state.clear()
        statusbars.bar_state.update(state_before)

print("[真实截图] 三张 MP 魔法量闪动帧")
mp_cases = (
    ("bars_mp_1.png", 521, 1303),
    ("bars_mp_2.png", 509, 1303),
    ("bars_mp_3.png", 546, 1303),
)
mp_assets = [(name, current, maximum, cv2.imread(str(asset_dir / name)))
             for name, current, maximum in mp_cases]
check("三张 MP 测试截图都存在且可解码",
      all(frame is not None for _, _, _, frame in mp_assets),
      [str(asset_dir / name) for name, _, _, frame in mp_assets if frame is None])
if all(frame is not None for _, _, _, frame in mp_assets):
    mh, mw = mp_assets[0][3].shape[:2]
    mp_cfg = statusbars.bar_snapshot()
    mp_limits = statusbars._bar_x_limits("mp", mp_cfg, mw, mh)
    state_before = copy.deepcopy(statusbars.bar_state)
    try:
        statusbars.bar_state["values"] = {"hp": 90.0, "mp": 90.0, "exp": 90.0}
        for name, current, maximum, frame in mp_assets:
            expected = current / maximum
            actual = statusbars.measure_bar(
                frame, mp_cfg["mp"], mp_cfg["mp"].get("hue"), mp_limits)
            bounds = statusbars._bar_inner_bounds(frame, mp_cfg["mp"], mp_limits)
            check(f"{name} 实时测量 {current}/{maximum}",
                  actual is not None and abs(actual - expected) < 0.01,
                  (expected, actual))
            check(f"{name} 识别为受伤闪动",
                  statusbars.bars_damage_flash(frame, mp_cfg))
            out = statusbars.bars_overlay_frame(frame)
            got_col = marker_column(out, frame, mp_cfg["mp"], "mp")
            expected_col = (bounds[0]
                            + int(round((bounds[2] - bounds[0]) * actual)))
            check(f"{name} 叠加线使用当前帧读数，不沿用 90%",
                  abs(got_col - expected_col) <= 1, (got_col, expected_col))
    finally:
        statusbars.bar_state.clear()
        statusbars.bar_state.update(state_before)

print("[bars_loop] 闪动序列每帧都直接更新 HP")
state_before = copy.deepcopy(statusbars.bar_state)
loop_frames = [item[4] for item in hp_assets]
frame_index = -1
sleep_count = 0
snapshots = []


class StopLoop(Exception):
    pass


def fake_snapshot():
    global frame_index
    frame_index += 1
    return loop_frames[min(frame_index, len(loop_frames) - 1)]


def fake_sleep(seconds):
    global sleep_count
    if seconds != 0.1:
        return
    snapshots.append(copy.deepcopy(statusbars.bar_state))
    sleep_count += 1
    if sleep_count >= len(loop_frames):
        raise StopLoop


try:
    with (
        patch.object(statusbars.screen.grabber, "window_found", True),
        patch.object(statusbars.screen.grabber, "snapshot", side_effect=fake_snapshot),
        patch.object(statusbars, "maybe_autolocate", return_value=False),
        patch.object(statusbars.time, "sleep", side_effect=fake_sleep),
    ):
        statusbars.bar_state["enabled"] = True
        statusbars.bar_state["values"] = {k: None for k in statusbars.BAR_KINDS}
        statusbars.bar_state["valid"] = {k: False for k in statusbars.BAR_KINDS}
        try:
            statusbars.bars_loop()
        except StopLoop:
            pass
    loop_hp = [snap["values"].get("hp") for snap in snapshots]
    check("闪动序列没有冻结成同一个旧值",
          len(loop_hp) == 3 and len(set(loop_hp)) > 1, loop_hp)
    check("最后一帧直接显示 197/508 约 38.8%",
          loop_hp[-1] is not None and abs(loop_hp[-1] - 197 / 508.0 * 100) < 0.5,
          loop_hp)
    check("三帧都是当前帧有效读数",
          all(snap["valid"].get("hp") is True for snap in snapshots),
          [snap["valid"].get("hp") for snap in snapshots])
finally:
    statusbars.bar_state.clear()
    statusbars.bar_state.update(state_before)

print("[bars_loop] 整组识别失败时保留上一帧有效读数")
if hp_assets and hp_assets[0][4] is not None:
    blank_for_loop = hp_assets[0][4].copy()
    blank_cfg = statusbars.bar_snapshot()
    blank_h, blank_w = blank_for_loop.shape[:2]
    blank_limits = {
        k: statusbars._bar_x_limits(k, blank_cfg, blank_w, blank_h)
        for k in statusbars.BAR_KINDS
    }
    for blank_kind in statusbars.BAR_KINDS:
        blank_bounds = statusbars._bar_inner_bounds(
            blank_for_loop, blank_cfg[blank_kind], blank_limits[blank_kind])
        if blank_bounds:
            bx1, by1, bx2, by2 = blank_bounds
            blank_for_loop[by1:by2, bx1:bx2] = (215, 215, 215)

    state_before = copy.deepcopy(statusbars.bar_state)
    hold_loop_frames = [hp_assets[0][4], blank_for_loop, hp_assets[0][4]]
    hold_frame_index = -1
    hold_sleep_count = 0
    hold_snapshots = []

    class StopHoldLoop(Exception):
        pass

    def hold_fake_snapshot():
        global hold_frame_index
        hold_frame_index += 1
        return hold_loop_frames[min(hold_frame_index, len(hold_loop_frames) - 1)]

    def hold_fake_sleep(seconds):
        global hold_sleep_count
        if seconds != 0.1:
            return
        hold_snapshots.append(copy.deepcopy(statusbars.bar_state))
        hold_sleep_count += 1
        if hold_sleep_count >= len(hold_loop_frames):
            raise StopHoldLoop

    try:
        with (
            patch.object(statusbars.screen.grabber, "window_found", True),
            patch.object(statusbars.screen.grabber, "snapshot", side_effect=hold_fake_snapshot),
            patch.object(statusbars, "maybe_autolocate", return_value=False),
            patch.object(statusbars.time, "sleep", side_effect=hold_fake_sleep),
        ):
            statusbars.bar_state["enabled"] = True
            statusbars.bar_state["values"] = {k: None for k in statusbars.BAR_KINDS}
            statusbars.bar_state["valid"] = {k: False for k in statusbars.BAR_KINDS}
            try:
                statusbars.bars_loop()
            except StopHoldLoop:
                pass
        first_values = hold_snapshots[0]["values"]
        held_values = hold_snapshots[1]["values"]
        check("识别失败帧沿用第一帧 HP", held_values.get("hp") == first_values.get("hp"),
              (first_values, held_values))
        check("识别失败帧沿用第一帧 MP", held_values.get("mp") == first_values.get("mp"),
              (first_values, held_values))
        check("识别失败帧的有效标志为 False",
              all(hold_snapshots[1]["valid"].get(k) is False for k in statusbars.BAR_KINDS),
              hold_snapshots[1]["valid"])
    finally:
        statusbars.bar_state.clear()
        statusbars.bar_state.update(state_before)

print("[状态条叠加层] 竖线下端贴近状态槽底部")
if hp_assets[0][4] is not None:
    frame = hp_assets[0][4]
    rect = statusbars.bar_snapshot()["hp"]
    h, w = frame.shape[:2]
    bounds = statusbars._bar_inner_bounds(
        frame, rect, statusbars._bar_x_limits("hp", statusbars.bar_snapshot(), w, h))
    state_before = copy.deepcopy(statusbars.bar_state)
    try:
        statusbars.bar_state["values"]["hp"] = 40.0
        out = statusbars.bars_overlay_frame(frame)
        area, _ = marker_pixels(out, frame, rect, "hp")
        ys, xs = np.where(area)
        col = int(np.argmax(area.sum(axis=0)))
        col_y = ys[xs == col]
        area_y0 = max(0, bounds[1] - 24)
        bottom_y = None if not len(col_y) else area_y0 + int(col_y.max())
        check("HP 竖线延伸到槽底以下",
              bottom_y is not None and bottom_y >= bounds[3] + 10,
              (bottom_y, bounds[3] + 10))
    finally:
        statusbars.bar_state.clear()
        statusbars.bar_state.update(state_before)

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

print("[状态条] 黑屏时仍沿用最后一次有效值，但不显示 HOLD")
black = np.zeros((768, 1366, 3), dtype=np.uint8)
normal = np.full((768, 1366, 3), 80, dtype=np.uint8)
check("纯黑帧判定为切图黑屏", statusbars.bars_black_frame(black))
check("普通暗画面不算黑屏", not statusbars.bars_black_frame(normal))
state_before = copy.deepcopy(statusbars.bar_state)
try:
    statusbars.bar_state["values"]["hp"] = 70.0
    out = statusbars.bars_overlay_frame(black)
    b, g, r = cv2.split(out)
    line = ((r > 180) & (b > 180) & (g < 120))[746:770, :].sum(axis=0)
    col = int(np.argmax(line))
    check("黑屏竖线保持 70%", 580 <= col <= 583, col)
    check("黑屏标签也不追加 HOLD",
          statusbars._bar_overlay_label("hp", 0.70) == "HP 70.0%")
finally:
    statusbars.bar_state.clear()
    statusbars.bar_state.update(state_before)

print("[状态条] 切画面后三项同时读成 0 时保持最后一次有效值")
blank_bars = hp_assets[0][4].copy() if hp_assets and hp_assets[0][4] is not None else None
if blank_bars is not None:
    blank_cfg = statusbars.bar_snapshot()
    blank_h, blank_w = blank_bars.shape[:2]
    blank_limits = {
        k: statusbars._bar_x_limits(k, blank_cfg, blank_w, blank_h)
        for k in statusbars.BAR_KINDS
    }
    for blank_kind in statusbars.BAR_KINDS:
        blank_rect = blank_cfg[blank_kind]
        blank_bounds = statusbars._bar_inner_bounds(
            blank_bars, blank_rect, blank_limits[blank_kind])
        if blank_bounds:
            bx1, by1, bx2, by2 = blank_bounds
            blank_bars[by1:by2, bx1:bx2] = (215, 215, 215)

    blank_raw = {
        k: statusbars.measure_bar(
            blank_bars, blank_cfg[k], blank_cfg[k].get("hue"), blank_limits[k])
        for k in statusbars.BAR_KINDS
    }
    check("无状态条颜色的画面三项都测成 0",
          all(v is not None and v <= 0.001 for v in blank_raw.values()), blank_raw)

    state_before = copy.deepcopy(statusbars.bar_state)
    held = {"hp": 58.2, "mp": 43.6, "exp": 0.8}
    try:
        statusbars.bar_state["values"] = dict(held)
        statusbars.bar_state["valid"] = {k: False for k in statusbars.BAR_KINDS}
        out = statusbars.bars_overlay_frame(blank_bars)
        for kind in ("hp", "mp"):
            bounds = statusbars._bar_inner_bounds(
                blank_bars, blank_cfg[kind], blank_limits[kind])
            got_col = marker_column(out, blank_bars, blank_cfg[kind], kind)
            expected_col = (bounds[0]
                            + int(round((bounds[2] - bounds[0]) * held[kind] / 100.0)))
            check(f"{kind.upper()} 叠加线保持 {held[kind]:.1f}%",
                  abs(got_col - expected_col) <= 1, (got_col, expected_col))
    finally:
        statusbars.bar_state.clear()
        statusbars.bar_state.update(state_before)

print("\n通过 {} / {}".format(ok, ok + fail))
sys.exit(1 if fail else 0)
