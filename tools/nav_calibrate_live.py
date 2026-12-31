# -*- coding: utf-8 -*-
"""Live CH9329 calibration harness for the stair-climb path.

Every input goes through HidKeyboard on an explicitly named COM port.  The
harness refuses to run when the game window is not foreground, and always
releases all keys on exit.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import win32gui


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from capture import screen  # noqa: E402
from capture import window  # noqa: E402
from inputs.hid import HidKeyboard  # noqa: E402
from nav import NavPipeline  # noqa: E402
from nav.calibration import (TrajectoryFitError,  # noqa: E402
                             analyze_walk_samples,  # noqa: E402
                             fit_jump_trajectory)
from nav.nameplate import NAME_DX, NAME_DY, REF_SCALE, REF_TPL_H  # noqa: E402
from runtime.ability_probe import AbilityPanelProbe  # noqa: E402
from vision import ability_panel  # noqa: E402
from vision import charfinder  # noqa: E402


HUD_BOX = [6, 72, 217, 184]
MAP_ID = 102000000
ANCHOR_DY = 56.3
MINI_ANCHOR_DY = 96.0
JUMP_KEY = "AltLeft"


class Hardware:
    def __init__(self, port, hwnd):
        self.hwnd = hwnd
        self.kb = HidKeyboard(port)
        self.kb.release_all(force=True)

    def tap(self, name, ms=60):
        self.kb(name, True)
        time.sleep(ms / 1000.0)
        self.kb(name, False)
        return True

    def hold(self, name, seconds):
        start = time.perf_counter()
        self.kb(name, True)
        try:
            time.sleep(seconds)
        finally:
            self.kb(name, False)
        return time.perf_counter() - start

    def release(self):
        self.kb.release_all(force=True)


def foreground(hwnd):
    try:
        return int(win32gui.GetForegroundWindow()) == int(hwnd)
    except Exception:  # noqa: BLE001
        return False


def ensure_foreground(hwnd, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if foreground(hwnd):
            return True
        window.bring_to_front()
        time.sleep(0.15)
    return foreground(hwnd)


def start_vision():
    screen.grabber.start()
    charfinder.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if screen.grabber.wait_for_frame(0, timeout=0.5):
            return True
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        with charfinder.char_lock:
            box = charfinder.char_state.get("box")
            ts = float(charfinder.char_state.get("ts") or 0.0)
        if box and time.time() - ts <= 0.6:
            return True
        time.sleep(0.1)
    return False


def _nameplate_provider():
    empty = {"ok": False, "conf": 0.0, "box": None, "screen": None,
             "scale": None, "ms": 0.0, "tpl": False}
    with charfinder.char_lock:
        box = charfinder.char_state.get("box")
        score = charfinder.char_state.get("score") or 0.0
        ts = float(charfinder.char_state.get("ts") or 0.0)
        misses = int(charfinder.char_state.get("misses") or 0)
    if not box or time.time() - ts > 0.6 or misses > 3:
        return empty
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    k = max(8.0, y2 - y1) / max(1.0, REF_TPL_H * REF_SCALE)
    return {
        "ok": True, "conf": round(float(score), 3),
        "box": [int(x1), int(y1), int(x2), int(y2)],
        "center": [round(cx, 1), round(cy, 1)],
        "screen": [round(cx + NAME_DX * k, 1), round(cy + NAME_DY * k, 1)],
        "scale": round(REF_SCALE * k, 3),
        "ms": 0.0, "tpl": True,
    }


class PositionTracker:
    def __init__(self, hwnd):
        self.hwnd = hwnd
        self.nav = NavPipeline(
            MAP_ID, quiet=True, use_nameplate=True,
            char_provider=_nameplate_provider,
            anchor_dy=ANCHOR_DY, name_dx=NAME_DX, name_dy=NAME_DY)
        self.nav.set_hud_box(HUD_BOX)
        self.seq = 0

    def sample(self, timeout=0.25, require_nameplate=False):
        if not foreground(self.hwnd):
            return None
        item = screen.grabber.wait_for_frame(self.seq, timeout)
        if not item:
            return None
        self.seq, frame = item
        st = self.nav.update(frame)
        pw = st.get("player_world")
        if not pw:
            return None
        if require_nameplate and st.get("player_source") != "nameplate":
            return None
        source = st.get("player_source")
        dy = MINI_ANCHOR_DY if source == "minimap" else ANCHOR_DY
        feet = (float(pw[0]), float(pw[1]) + dy)
        if source == "minimap":
            hit = self.nav.md.ground_at(feet[0], feet[1], tol=45.0, x_tol=20.0)
            if hit:
                feet = (feet[0], float(hit[1]))
        return time.perf_counter(), feet, st

    def grounded(self, feet, tol=18.0):
        return self.nav.md.ground_at(
            feet[0], feet[1], tol=tol, x_tol=12.0) is not None

    def wait_grounded(self, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            item = self.sample()
            if item and self.grounded(item[1]):
                return item
            time.sleep(0.03)
        return None


def read_ability(hw, key="KeyS", limit=15.0):
    def fg():
        if foreground(hw.hwnd):
            return True
        window.bring_to_front()
        time.sleep(0.08)
        return foreground(hw.hwnd)

    probe = AbilityPanelProbe(
        screen.grabber.wait_for_frame,
        fg)
    probe.begin()
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        result = probe.step(hw.tap, key)
        if result["state"] != "running":
            return result
        print("[ability]", result.get("message"), flush=True)
        time.sleep(0.02)
    return {"state": "error", "message": "能力面板读取超时"}


def _slope(points):
    if len(points) < 3:
        raise RuntimeError("轨迹样本不足")
    t0 = points[0][0]
    mx = sum(p[0] - t0 for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    den = sum(((p[0] - t0) - mx) ** 2 for p in points)
    if den <= 1e-9:
        raise RuntimeError("时间跨度不足")
    return sum(((p[0] - t0) - mx) * (p[1] - my) for p in points) / den


def _collect(hw, tracker, seconds):
    samples = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if not foreground(hw.hwnd):
            hw.release()
            raise RuntimeError("游戏失去前台，已松键停止标定")
        item = tracker.sample()
        if item:
            samples.append((item[0], item[1]))
        time.sleep(0.01)
    return samples


def walk_trial(hw, tracker, direction, hold=0.55, coast=0.32):
    base = tracker.wait_grounded()
    if not base:
        raise RuntimeError("起始位置没有踩在地面上")
    hw.kb(direction, True)
    t0 = time.perf_counter()
    held = _collect(hw, tracker, hold)
    t_release = time.perf_counter()
    hw.kb(direction, False)
    coasting = _collect(hw, tracker, coast)
    points = held + coasting
    steady = [(t, p[0]) for t, p in held
              if 0.08 <= t - t0 <= hold - 0.05]
    speed = abs(_slope(steady))
    walk = analyze_walk_samples(
        [(t, p[0]) for t, p in points], t_release)
    return {"direction": direction, "speed": round(speed, 2),
            "hold_s": round(t_release - t0, 3),
            "dx": round(held[-1][1][0] - held[0][1][0], 2),
            "coast_px": round(walk.get("coast", 0.0), 2),
            "samples": len(points)}


def jump_trial(hw, tracker, direction=None, hold_dir=0.38, jump_ms=60):
    base = tracker.wait_grounded()
    if not base:
        raise RuntimeError("起始位置没有踩在地面上")
    ground = tracker.nav.md.ground_at(base[1][0], base[1][1], tol=30.0)
    if ground is None:
        raise RuntimeError("起始位置没有对应地面段")
    ground_y = float(ground[1])
    bias = float(base[1][1]) - ground_y
    if direction:
        hw.kb(direction, True)
    t0 = time.perf_counter()
    hw.tap(JUMP_KEY, jump_ms)
    samples = []
    deadline = t0 + 1.05
    while time.perf_counter() < deadline:
        if not foreground(hw.hwnd):
            hw.release()
            raise RuntimeError("游戏失去前台，已松键停止跳跃标定")
        item = tracker.sample()
        if item:
            t, feet, _st = item
            samples.append((t, float(feet[0]), float(feet[1]) - bias))
        time.sleep(0.01)
    if direction:
        hw.kb(direction, False)
    fit = fit_jump_trajectory(samples, ground_y)
    fit["direction"] = direction or "vertical"
    return fit


def run_walk_calibration(hw, tracker, repeats=3):
    results = []
    for i in range(repeats):
        right = walk_trial(hw, tracker, "right")
        left = walk_trial(hw, tracker, "left", hold=right["hold_s"])
        results.extend([right, left])
        print(f"[walk {i + 1}] right={right['speed']} px/s, "
              f"left={left['speed']} px/s", flush=True)
    speed = sorted(r["speed"] for r in results)[len(results) // 2]
    coast = sorted(r["coast_px"] for r in results)[len(results) // 2]
    return {"walk_speed": round(speed, 2), "coast_px": round(coast, 2),
            "trials": results}


def run_jump_calibration(hw, tracker, repeats=3):
    vertical = []
    diagonal = []
    attempts = 0
    while len(vertical) < repeats or len(diagonal) < repeats:
        attempts += 1
        if attempts > repeats * 4:
            raise RuntimeError("跳跃轨迹采样连续失败")
        if len(vertical) < repeats:
            try:
                v = jump_trial(hw, tracker)
            except TrajectoryFitError as e:
                print(f"[jump vertical skip] {e}", flush=True)
                time.sleep(0.3)
                continue
            vertical.append(v)
            print(f"[jump vertical {len(vertical)}] peak={v['peak_height']} "
                  f"airtime={v['airtime']} vy={v['takeoff_vy_up']} "
                  f"g={v['gravity']}", flush=True)
            time.sleep(0.35)
        if len(diagonal) < repeats:
            try:
                d = jump_trial(hw, tracker, direction="right")
            except TrajectoryFitError as e:
                print(f"[jump diagonal skip] {e}", flush=True)
                time.sleep(0.3)
                continue
            diagonal.append(d)
            print(f"[jump diagonal {len(diagonal)}] peak={d['peak_height']} "
                  f"dx={d['horizontal_dx']} vx={d['horizontal_speed']} "
                  f"airtime={d['airtime']}", flush=True)
            time.sleep(0.35)
    def median(rows, key):
        vals = sorted(r[key] for r in rows)
        return vals[len(vals) // 2]
    return {
        "jump_up": round(median(vertical, "peak_height"), 2),
        "jump_up_dx": round(median(diagonal, "peak_height"), 2),
        "jump_dx": round(median(diagonal, "horizontal_dx"), 2),
        "jump_air_speed": round(median(diagonal, "horizontal_speed"), 2),
        "jump_airtime": round(median(vertical, "airtime"), 3),
        "jump_gravity": round(median(vertical, "gravity"), 2),
        "jump_takeoff_vy": round(median(vertical, "takeoff_vy_up"), 2),
        "vertical": vertical,
        "diagonal": diagonal,
    }


def _ground_y(tracker, feet, tol=20.0):
    hit = tracker.nav.md.ground_at(feet[0], feet[1], tol=tol, x_tol=12.0)
    return float(hit[1]) if hit else None


def move_to_x(hw, tracker, target_x, tol=8.0, lead=10.0, timeout=5.0):
    item = tracker.wait_grounded()
    if not item:
        return False, "起始未落地"
    direction = "right" if target_x > item[1][0] else "left"
    sign = 1.0 if direction == "right" else -1.0
    stop_at = target_x - sign * lead
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            if not foreground(hw.hwnd):
                return False, "失去前台"
            sample = tracker.sample()
            if not sample:
                time.sleep(0.02)
                continue
            remaining = (stop_at - sample[1][0]) * sign
            if remaining <= tol:
                break
            if remaining > 35.0:
                hw.kb(direction, True)
                time.sleep(0.02)
            else:
                hw.kb(direction, False)
                hw.tap(direction, 25)
                time.sleep(0.14)
            time.sleep(0.01)
    finally:
        hw.kb(direction, False)
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline:
        sample = tracker.sample()
        if sample and abs(sample[1][0] - target_x) <= tol:
            return True, sample[1]
        time.sleep(0.03)
    sample = tracker.sample()
    return (False, sample[1]) if sample else (False, "定位丢失")


def climb_rope(hw, tracker, rope_x=2185.0, top_y=1725.0, timeout=10.0):
    ok, where = move_to_x(hw, tracker, rope_x, tol=8.0, lead=0.0)
    if not ok:
        return False, f"走到绳底失败: {where}"
    hw.kb("up", True)
    correcting = None
    try:
        t0 = time.monotonic()
        last_jump = 0.0
        while time.monotonic() - t0 < timeout:
            if not foreground(hw.hwnd):
                return False, "爬绳时失去前台"
            item = tracker.sample()
            if not item:
                time.sleep(0.02)
                continue
            feet = item[1]
            dx = rope_x - feet[0]
            want = ("right" if dx > 25.0 else "left" if dx < -25.0 else None)
            if want != correcting:
                if correcting:
                    hw.kb(correcting, False)
                if want:
                    hw.kb(want, True)
                correcting = want
            gy = _ground_y(tracker, feet)
            if (gy is not None and abs(gy - top_y) <= 8.0
                    and abs(feet[1] - top_y) <= 20.0
                    and abs(dx) <= 16.0):
                time.sleep(0.12)
                item = tracker.sample()
                if item and abs(item[1][1] - top_y) <= 20.0:
                    return True, item[1]
            if (gy is not None and gy > top_y + 40.0
                    and time.monotonic() - last_jump > 0.8):
                hw.tap(JUMP_KEY, 60)
                last_jump = time.monotonic()
            time.sleep(0.02)
        return False, "爬绳超时"
    finally:
        if correcting:
            hw.kb(correcting, False)
        hw.kb("up", False)


def jump_to_platform(hw, tracker, direction, target_x, target_y,
                     lead=12.0, timeout=1.4, runup=0.12):
    sign = 1.0 if direction == "right" else -1.0
    item = tracker.wait_grounded()
    if not item:
        return False, "起跳前未落地"
    start_x, start_y = item[1]
    trace = []
    hw.kb(direction, True)
    try:
        if runup > 0:
            time.sleep(runup)
            takeoff = tracker.sample()
            start_x, start_y = takeoff[1] if takeoff else (start_x, start_y)
        t0 = time.perf_counter()
        hw.tap(JUMP_KEY, 60)
        released = False
        deadline = t0 + timeout
        while time.perf_counter() < deadline:
            if not foreground(hw.hwnd):
                return False, "跳跃时失去前台"
            sample = tracker.sample()
            if sample:
                t, feet, _st = sample
                trace.append((round(t - t0, 3), round(feet[0], 1),
                              round(feet[1], 1), _ground_y(tracker, feet)))
                gy = _ground_y(tracker, feet)
                if (not released and t - t0 > 0.06
                        and (feet[0] - (target_x + sign * lead)) * sign >= 0):
                    hw.kb(direction, False)
                    released = True
                if t - t0 > 0.20 and gy is not None and abs(gy - target_y) <= 14.0:
                    time.sleep(0.12)
                    settled = tracker.sample()
                    if settled:
                        sy = _ground_y(tracker, settled[1])
                        if sy is not None and abs(sy - target_y) <= 14.0:
                            return True, {"from": [start_x, start_y],
                                          "to": settled[1], "land_y": sy,
                                          "air_s": round(t - t0, 3)}
            time.sleep(0.01)
        return False, (f"未落到目标层 start=({start_x},{start_y}) "
                       f"last={trace[-20:]}")
    finally:
        hw.kb(direction, False)


def runup_jump_to_platform(hw, tracker, direction, trigger_x, target_x,
                           target_y, lead=0.0, timeout=3.0):
    """Jump while already running, so takeoff speed matches real movement."""
    sign = 1.0 if direction == "right" else -1.0
    item = tracker.wait_grounded()
    if not item:
        return False, "助跑前未落地"
    start_x, start_y = item[1]
    hw.kb(direction, True)
    t0 = time.perf_counter()
    jumped = False
    trace = []
    try:
        while time.perf_counter() - t0 < timeout:
            if not foreground(hw.hwnd):
                return False, "助跑跳跃时失去前台"
            sample = tracker.sample()
            if sample:
                t, feet, _st = sample
                gy = _ground_y(tracker, feet)
                trace.append((round(t - t0, 3), round(feet[0], 1),
                              round(feet[1], 1), gy))
                if (not jumped and (feet[0] - trigger_x) * sign >= 0):
                    hw.tap(JUMP_KEY, 60)
                    jumped = True
                if jumped:
                    if (lead and (feet[0] - (target_x + sign * lead)) * sign >= 0):
                        hw.kb(direction, False)
                    if gy is not None and abs(gy - target_y) <= 14.0 and t - t0 > 0.25:
                        time.sleep(0.12)
                        settled = tracker.sample()
                        if settled:
                            sy = _ground_y(tracker, settled[1])
                            if sy is not None and abs(sy - target_y) <= 14.0:
                                return True, {"from": [start_x, start_y],
                                              "to": settled[1], "land_y": sy}
            time.sleep(0.01)
        return False, (f"助跑跳跃未落到目标层 jumped={jumped} "
                       f"first={trace[:30]}")
    finally:
        hw.kb(direction, False)


def run_stair_trial(hw, tracker, verbose=True):
    start = tracker.wait_grounded(timeout=0.8)
    if not start or start[1][1] < 1900.0:
        if not reset_to_ground(hw, tracker):
            return False, "无法回到地面起点"
    # 1) ground -> rope x2185 -> platform y1725
    ok, info = climb_rope(hw, tracker)
    if not ok:
        return False, f"rope: {info}"
    if verbose:
        print(f"[stair] rope done at {info}", flush=True)
    # 2) platform y1725 left edge -> platform y1665 (left)
    ok, where = move_to_x(hw, tracker, 2220.0, tol=10.0, lead=0.0)
    if not ok:
        return False, f"walk to left edge: {where}"
    ok, info = runup_jump_to_platform(
        hw, tracker, "left", 2165.0, 2070.0, 1665.0, lead=0.0)
    if not ok:
        return False, f"first stair: {info}"
    if verbose:
        print(f"[stair] first jump {info}", flush=True)
    hw.tap("left", 120)
    time.sleep(0.25)
    if not tracker.wait_grounded():
        return False, "第一跳后未站稳"
    # 3) platform y1665 right edge -> platform y1605 (right)
    ok, where = move_to_x(hw, tracker, 2050.0, tol=8.0, lead=0.0)
    if not ok:
        return False, f"走到中层内侧: {where}"
    ok, where = move_to_x(hw, tracker, 1980.0, tol=8.0, lead=0.0)
    if not ok:
        return False, f"walk to right edge: {where}"
    ok, info = runup_jump_to_platform(
        hw, tracker, "right", 2075.0, 2160.0, 1605.0, lead=0.0)
    if not ok:
        return False, f"second stair: {info}"
    if verbose:
        print(f"[stair] second jump {info}", flush=True)
    return True, "到达目标平台"


def reset_to_ground(hw, tracker, timeout=6.0):
    start = tracker.wait_grounded(timeout=0.6)
    if start and start[1][1] < 1900.0:
        ok, where = move_to_x(hw, tracker, 2185.0, tol=12.0, lead=0.0)
        if not ok:
            print(f"[reset] walk to rope failed: {where}", flush=True)
            return False
    hw.kb("down", True)
    try:
        deadline = time.monotonic() + timeout
        last_jump = 0.0
        while time.monotonic() < deadline:
            if not foreground(hw.hwnd):
                return False
            item = tracker.sample()
            if item and _ground_y(tracker, item[1]) is not None \
                    and abs(_ground_y(tracker, item[1]) - 1935.0) <= 10.0:
                return True
            if time.monotonic() - last_jump > 0.7:
                hw.tap(JUMP_KEY, 60)
                last_jump = time.monotonic()
            time.sleep(0.03)
        item = tracker.sample()
        print(f"[reset] down timeout at {item[1] if item else None}", flush=True)
        return False
    finally:
        hw.kb("down", False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--phase", default="ability",
                        choices=("ability", "walk", "jump", "calibrate",
                                 "rope", "stair", "validate"))
    parser.add_argument("--ability-key", default="KeyS")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    hwnd = window.find_game_window()
    if not hwnd:
        raise RuntimeError("找不到游戏窗口")
    if not ensure_foreground(hwnd):
        raise RuntimeError("游戏窗口无法置于前台，已阻止发送硬件按键")
    if not start_vision():
        raise RuntimeError("抓屏线程没有产生新帧")

    hw = Hardware(args.port, hwnd)
    tracker = None
    try:
        out = {}
        if args.phase in ("ability", "calibrate"):
            result = read_ability(hw, args.ability_key)
            out["ability"] = result
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            if result["state"] != "done":
                raise RuntimeError(result.get("message") or "能力面板读取失败")
        if args.phase in ("walk", "calibrate"):
            tracker = PositionTracker(hwnd)
            out["walk"] = run_walk_calibration(hw, tracker, args.repeats)
        if args.phase in ("jump", "calibrate"):
            if tracker is None:
                tracker = PositionTracker(hwnd)
            out["jump"] = run_jump_calibration(hw, tracker, args.repeats)
        if args.phase == "rope":
            tracker = PositionTracker(hwnd)
            print(json.dumps(
                {"climb": climb_rope(hw, tracker)}, ensure_ascii=False),
                flush=True)
        if args.phase == "stair":
            tracker = PositionTracker(hwnd)
            ok, msg = run_stair_trial(hw, tracker)
            print(json.dumps({"ok": ok, "msg": msg}, ensure_ascii=False),
                  flush=True)
            if not ok:
                raise RuntimeError(msg)
        if args.phase == "validate":
            tracker = PositionTracker(hwnd)
            successes = 0
            for i in range(args.repeats):
                ok, msg = run_stair_trial(hw, tracker, verbose=False)
                print(f"[validate {i + 1}/{args.repeats}] "
                      f"{'ok' if ok else 'fail'}: {msg}", flush=True)
                if ok:
                    successes += 1
                else:
                    break
            print(json.dumps({"successes": successes,
                              "target": args.repeats}, ensure_ascii=False),
                  flush=True)
            if successes < args.repeats:
                raise RuntimeError("连续验证未达标")
        if len(out) > 1:
            print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    finally:
        hw.release()
        screen.grabber.stop()


if __name__ == "__main__":
    main()
