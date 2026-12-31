# -*- coding: utf-8 -*-
"""Validate the user's red-line route with CH9329 hardware input."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from capture import screen, window  # noqa: E402
from nav_calibrate_live import (Hardware, JUMP_KEY, PositionTracker, _ground_y,  # noqa: E402
                                climb_rope, ensure_foreground, move_to_x,
                                reset_to_ground, start_vision)

OUT = Path(r"C:\Users\JimJiang\AppData\Local\Temp\redline_validate.jsonl")


def fg(hw):
    import win32gui
    if int(win32gui.GetForegroundWindow()) == int(hw.hwnd):
        return True
    ensure_foreground(hw.hwnd, timeout=0.6)
    return int(win32gui.GetForegroundWindow()) == int(hw.hwnd)




def ensure_ground(hw, tracker, timeout=8.0):
    t0 = time.monotonic()
    last_jump = 0.0
    hw.kb("down", True)
    try:
        while time.monotonic() - t0 < timeout:
            ensure_foreground(hw.hwnd)
            if not fg(hw):
                hw.release()
                return False
            it = tracker.sample()
            if it:
                gy = _ground_y(tracker, it[1])
                if gy is not None and abs(gy - 1935.0) <= 10 and abs(it[1][1] - gy) <= 8:
                    return True
            if time.monotonic() - last_jump > 0.60:
                hw.tap(JUMP_KEY, 180)
                last_jump = time.monotonic()
            time.sleep(0.03)
        return False
    finally:
        hw.kb("down", False)


def climb_rope_diag(hw, tracker, rope_x=2185.0, top_y=1725.0, timeout=12.0):
    target_x = rope_x - 45.0
    all_trace = []
    approaches = []
    for attempt in range(3):
        attempt_trace = []
        all_trace.append(attempt_trace)
        hw.release()
        time.sleep(0.15)
        ok, where = move_to_x(hw, tracker, target_x, tol=7.0, lead=5.0)
        settled = tracker.sample()
        sx = settled[1][0] if settled else (where[0] if not isinstance(where, str) else -9999)
        if not ok or abs(sx - target_x) > 12.0:
            hw.release(); time.sleep(0.10)
            move_to_x(hw, tracker, rope_x - 185.0, tol=18.0, lead=0.0)
            ok, where = move_to_x(hw, tracker, target_x, tol=7.0, lead=5.0)
            settled = tracker.sample()
            sx = settled[1][0] if settled else -9999
        approaches.append([round(sx, 1), ok])
        if not ok or abs(sx - target_x) > 12.0:
            continue
        hw.kb("up", True)
        hw.kb("right", True)
        hw.tap(JUMP_KEY, 180)
        t0 = time.monotonic()
        y0 = None
        best_y = None
        prev_x = None
        stable_x = 0
        grabbed = False
        right_held = True
        try:
            while time.monotonic() - t0 < 4.5:
                ensure_foreground(hw.hwnd)
                if not fg(hw):
                    break
                item = tracker.sample()
                if not item:
                    time.sleep(0.02)
                    continue
                x, y = item[1]
                attempt_trace.append([round(time.monotonic() - t0, 2), round(x, 1), round(y, 1), int(grabbed)])
                if y0 is None:
                    y0 = y
                    best_y = y
                best_y = min(best_y, y)
                rised = y0 - best_y
                stable_x = stable_x + 1 if (prev_x is not None and abs(x - prev_x) <= 4.0) else 0
                prev_x = x
                if not grabbed and rised >= 25.0 and abs(x - rope_x) <= 18.0 and stable_x >= 1:
                    grabbed = True
                    if right_held:
                        hw.kb("right", False)
                        right_held = False
                gy = _ground_y(tracker, item[1])
                if (grabbed and gy is not None and abs(gy - top_y) <= 10.0
                        and y <= top_y + 20.0 and abs(x - rope_x) <= 45.0):
                    time.sleep(0.10)
                    hw.kb("up", False)
                    hw.kb("right", False)
                    right_held = False
                    time.sleep(0.08)
                    for _wait in range(2):
                        stable = 0
                        top_pos = None
                        st1 = time.monotonic()
                        while time.monotonic() - st1 < 0.7:
                            it = tracker.sample()
                            if it:
                                sg = _ground_y(tracker, it[1])
                                if (sg is not None and abs(sg - top_y) <= 8.0
                                        and abs(it[1][1] - sg) <= 4.0):
                                    stable += 1
                                    top_pos = it[1]
                                    if stable >= 5:
                                        return True, top_pos
                                else:
                                    stable = 0
                            time.sleep(0.03)
                        hw.kb("up", True)
                        time.sleep(0.08)
                        hw.kb("up", False)
                    break
                if not grabbed and (x > rope_x + 55.0 or (y > y0 - 10.0 and time.monotonic() - t0 > 1.0)):
                    break
                time.sleep(0.02)
        finally:
            if right_held:
                hw.kb("right", False)
            hw.kb("up", False)
            hw.release()
            time.sleep(0.15)
    return False, "rope failed approaches=" + str(approaches) + " traces=" + str([(t[:3], t[-6:]) for t in all_trace])

def wait_settled(hw, tracker, target_y, x_range=None, seconds=0.9):
    deadline = time.monotonic() + seconds
    stable = 0
    last = None
    while time.monotonic() < deadline:
        if not fg(hw):
            hw.release()
            return False, "lost foreground"
        item = tracker.sample()
        if item:
            feet = item[1]
            gy = _ground_y(tracker, feet)
            ok_y = gy is not None and abs(gy - target_y) <= 8 and abs(feet[1] - gy) <= 8
            ok_x = x_range is None or (x_range[0] <= feet[0] <= x_range[1])
            stable = stable + 1 if (ok_y and ok_x) else 0
            last = [round(feet[0], 1), round(feet[1], 1), gy]
            if stable >= 5:
                return True, last
        time.sleep(0.03)
    return False, last


def runup_jump(hw, tracker, direction, trigger_x, release_x, target_y,
               x_range, jump_ms=60, timeout=3.0):
    sign = 1.0 if direction == "right" else -1.0
    hw.kb(direction, True)
    t0 = time.perf_counter()
    jumped = None
    takeoff_y = None
    last_tap = None
    risen = False
    released = None
    trace = []
    try:
        while time.perf_counter() - t0 < timeout:
            if not fg(hw):
                hw.release()
                return False, {"msg": "lost foreground", "trace": trace[-15:]}
            item = tracker.sample()
            if item:
                t, feet, st = item
                gy = _ground_y(tracker, feet)
                el = time.perf_counter() - t0
                trace.append([round(el, 3), round(feet[0], 1),
                              round(feet[1], 1), gy])
                if jumped is None and (feet[0] - trigger_x) * sign >= 0:
                    hw.kb(direction, False)
                    hw.tap(JUMP_KEY, 150)
                    hw.kb(direction, True)
                    jumped = el
                    last_tap = el
                    takeoff_y = feet[1]
                elif jumped is not None and not risen:
                    if feet[1] < takeoff_y - 8.0:
                        risen = True
                    elif el - last_tap >= 0.14 and (feet[0] - 2132.0) * sign >= 0 and el - jumped < 0.55:
                        hw.kb(direction, False)
                        hw.tap(JUMP_KEY, 120)
                        hw.kb(direction, True)
                        last_tap = time.perf_counter() - t0
                if jumped is not None and released is None:
                    if (feet[0] - release_x) * sign >= 0 or el - jumped > 0.95:
                        hw.kb(direction, False)
                        released = el
                if jumped is not None and el - jumped > 0.30 and released is not None:
                    settled = wait_settled(hw, tracker, target_y, x_range, 0.45)
                    if settled[0]:
                        return True, {"from": trace[0], "jumped_x": trigger_x,
                                      "landed": settled[1], "trace": trace[-12:]}
                    break
            time.sleep(0.01)
        return False, {"msg": "not settled", "trace": trace[-18:]}
    finally:
        hw.kb(direction, False)



def jump_then_move(hw, tracker, direction, trigger_x, release_x, target_y,
                   x_range, timeout=18.0, runup=25.0):
    sign = 1.0 if direction == "right" else -1.0
    start_x = trigger_x - sign * runup
    stop_x = trigger_x + sign * 12.0
    last_trace = []
    for attempt in range(6):
        hw.release()
        time.sleep(0.15)
        grounded = tracker.wait_grounded(timeout=0.5)
        if not grounded or grounded[1][1] > 1900.0:
            return False, {"msg": "fell_before_jump", "pos": grounded[1] if grounded else None}
        ok, where = move_to_x(hw, tracker, start_x, tol=(12.0 if direction == "right" else 15.0), lead=(35.0 if direction == "right" else 0.0))
        if not ok:
            return False, {"msg": "reposition failed", "where": where}
        hw.kb(direction, True)
        t0 = time.perf_counter()
        last_tap = None
        risen = False
        trace = []
        last_trace = trace
        try:
            while time.perf_counter() - t0 < 2.0:
                if not fg(hw):
                    hw.release()
                    return False, {"msg": "lost foreground"}
                item = tracker.sample()
                if item:
                    t, feet, st = item
                    el = time.perf_counter() - t0
                    trace.append([round(el, 3), round(feet[0], 1), round(feet[1], 1)])
                    if last_tap is None and (feet[0] - trigger_x) * sign >= 0:
                        hw.tap(JUMP_KEY, 180)
                        last_tap = el
                        takeoff_y = feet[1]
                    elif last_tap is not None:
                        if feet[1] < takeoff_y - 10.0:
                            risen = True
                            break
                        if (el - last_tap >= 0.19 and (feet[0] - stop_x) * sign >= 0
                                and el - last_tap < 0.8):
                            hw.tap(JUMP_KEY, 180)
                            last_tap = el
                        if (feet[0] - stop_x) * sign >= 0:
                            break
                time.sleep(0.01)
            if not risen:
                hw.kb(direction, False)
                continue
            released = False
            while time.perf_counter() - t0 < 3.5:
                if not fg(hw):
                    hw.release()
                    return False, {"msg": "lost foreground"}
                item = tracker.sample()
                if item:
                    t, feet, st = item
                    trace.append([round(time.perf_counter() - t0, 3),
                                  round(feet[0], 1), round(feet[1], 1)])
                    if not released and (feet[0] - release_x) * sign >= 0:
                        hw.kb(direction, False)
                        released = True
                    if released:
                        settled = wait_settled(hw, tracker, target_y, x_range, 0.5)
                        if settled[0]:
                            return True, {"from": trace[0], "landed": settled[1],
                                          "attempt": attempt + 1, "trace": trace[-12:]}
                        break
                time.sleep(0.01)
        finally:
            hw.kb(direction, False)
    return False, {"msg": "jump never registered after retries", "trace": last_trace[-25:]}




def timed_jump_left(hw, tracker, release_x=2000.0, air_speed=109.19, trigger_x=2155.0, walk_speed=68.0):
    base = tracker.wait_grounded(timeout=0.8)
    if not base or abs(base[1][1] - 1725.0) > 22.0:
        return False, {"msg": "not on y1725", "pos": base[1] if base else None}
    x0 = float(base[1][0])
    pre_s = max(0.0, (x0 - trigger_x) / walk_speed + 0.08)
    air_s = max(0.5, (trigger_x - release_x) / air_speed)
    hw.kb("left", True)
    try:
        if pre_s > 0:
            time.sleep(pre_s)
        hw.kb(JUMP_KEY, True)
        time.sleep(0.07)
        hw.kb(JUMP_KEY, False)
        time.sleep(0.04)
        hw.kb(JUMP_KEY, True)
        time.sleep(0.07)
        hw.kb(JUMP_KEY, False)
        remaining = max(0.0, air_s - 0.18)
        time.sleep(remaining)
    finally:
        hw.kb("left", False)
    settled = wait_settled(hw, tracker, 1665.0, (1890.0, 2088.0), 1.0)
    return settled[0], {"from": [round(x0, 1), round(base[1][1], 1)],
                        "pre_s": round(pre_s, 3), "air_s": round(air_s, 3),
                        "landed": settled[1]}



def timed_jump_right(hw, tracker, trigger_x=2078.0, air_s=1.10,
                     run_speed=155.0, timeout=16.0):
    base = tracker.wait_grounded(timeout=0.8)
    if not base or abs(base[1][1] - 1665.0) > 22.0:
        return False, {"msg": "not on y1665", "pos": base[1] if base else None}
    x0 = float(base[1][0])
    hw.kb("right", True)
    t0 = time.perf_counter()
    reached = False
    last_x = x0
    try:
        while time.perf_counter() - t0 < 2.2:
            if not fg(hw):
                hw.release()
                return False, {"msg": "lost foreground"}
            item = tracker.sample()
            if item:
                last_x = float(item[1][0])
                if last_x >= trigger_x:
                    reached = True
                    break
            time.sleep(0.01)
        hw.tap(JUMP_KEY, 120)
        time.sleep(0.05)
        hw.tap(JUMP_KEY, 120)
        time.sleep(max(0.0, air_s - 0.29))
    finally:
        hw.kb("right", False)
    settled = wait_settled(hw, tracker, 1605.0, (2140.0, 2360.0), 1.0)
    return settled[0], {"from": [round(x0, 1), round(base[1][1], 1)],
                        "reached_x": round(last_x, 1), "reached": reached,
                        "landed": settled[1]}


def first_jump(hw, tracker, args):
    last = None
    for _ in range(3):
        ensure_ground(hw, tracker)
        hw.release(); time.sleep(0.12)
        ok, info = climb_rope_diag(hw, tracker)
        if not ok:
            last = {"stage": "rope", "msg": info}
            continue
        ok, info = timed_jump_left(hw, tracker, args.first_release, args.air_speed, args.trigger_left)
        if ok:
            return True, {"stage": "first", **info}
        last = {"stage": "first", **info}
    return False, last


def second_jump(hw, tracker, args):
    ok, info = timed_jump_right(hw, tracker, args.trigger_right, args.second_air)
    return ok, {"stage": "second", **info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--phase", choices=("rope", "second", "first", "both"), default="first")
    ap.add_argument("--first-start", type=float, default=2300.0)
    ap.add_argument("--first-trigger", type=float, default=2160.0)
    ap.add_argument("--first-release", type=float, default=2050.0)
    ap.add_argument("--second-start", type=float, default=1980.0)
    ap.add_argument("--second-trigger", type=float, default=2075.0)
    ap.add_argument("--second-release", type=float, default=2170.0)
    ap.add_argument("--jump-ms", type=int, default=60)
    ap.add_argument("--air-speed", type=float, default=109.19)
    ap.add_argument("--trigger-left", type=float, default=2155.0)
    ap.add_argument("--trigger-right", type=float, default=2078.0)
    ap.add_argument("--second-air", type=float, default=1.10)
    args = ap.parse_args()
    hwnd = window.find_game_window()
    if not hwnd or not ensure_foreground(hwnd):
        raise RuntimeError("cannot foreground game")
    if not start_vision():
        raise RuntimeError("vision not ready")
    hw = Hardware(args.port, hwnd)
    tracker = PositionTracker(hwnd)
    ok_count = 0
    try:
        for i in range(args.rounds):
            ensure_foreground(hw.hwnd)
            if args.phase == "rope":
                ensure_ground(hw, tracker)
                hw.release(); time.sleep(0.12)
                ok, info = climb_rope_diag(hw, tracker)
                info = {"stage": "rope", **({"pos": info} if isinstance(info, tuple) else {"msg": info})}
            elif args.phase == "second":
                ok, info = timed_jump_right(hw, tracker, args.trigger_right, args.second_air)
                info = {"stage": "second", **info}
            else:
                ok, info = first_jump(hw, tracker, args)
            if ok and args.phase == "both":
                ok, info2 = second_jump(hw, tracker, args)
                info = {"first": info, "second": info2}
            row = {"round": i + 1, "ok": ok, **info}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if ok:
                ok_count += 1
            else:
                break
        print(json.dumps({"ok": ok_count, "rounds": args.rounds}, ensure_ascii=False), flush=True)
    finally:
        hw.release()
        screen.grabber.stop()


if __name__ == "__main__":
    main()

