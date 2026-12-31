# -*- coding: utf-8 -*-
"""Calibrate exact diagonal rope takeoff distance with literal inputs."""
from __future__ import annotations
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "tools"))
from capture import screen, window  # noqa: E402
from nav_calibrate_live import (Hardware, PositionTracker, JUMP_KEY,  # noqa: E402
                                _ground_y, ensure_foreground, move_to_x,
                                reset_to_ground, start_vision)
from nav_redline_validate import fg  # noqa: E402

ROPE_X = 2185.0
TOP_Y = 1725.0

def exact_approach(hw, tr, target_x, tol=6.0):
    for _ in range(4):
        ensure_foreground(hw.hwnd)
        ok, where = move_to_x(hw, tr, target_x, tol=tol, lead=0.0)
        if ok and abs(where[0] - target_x) <= tol + 2.0 and where[1] > 1900.0:
            return True, where
        hw.release(); time.sleep(0.12)
    return False, where

def trial(hw, tr, offset):
    hw.release(); time.sleep(0.12)
    ok, where = exact_approach(hw, tr, ROPE_X - offset)
    if not ok:
        return False, "approach " + str(where)
    hw.kb("up", True)
    hw.kb("right", True)
    time.sleep(0.05)
    hw.tap(JUMP_KEY, 180)
    t0 = time.monotonic()
    y0 = None
    best_y = None
    prev_x = None
    stable_x = 0
    grabbed = False
    right_held = True
    last = None
    try:
        while time.monotonic() - t0 < 4.0:
            ensure_foreground(hw.hwnd)
            it = tr.sample()
            if it:
                x, y = it[1]
                last = [round(x, 1), round(y, 1)]
                if y0 is None:
                    y0 = y
                    best_y = y
                best_y = min(best_y, y)
                stable_x = stable_x + 1 if (prev_x is not None and abs(x - prev_x) <= 4.0) else 0
                prev_x = x
                if not grabbed and y0 - best_y >= 25.0 and abs(x - ROPE_X) <= 18.0 and stable_x >= 1:
                    grabbed = True
                    hw.kb("right", False)
                    right_held = False
                gy = _ground_y(tr, it[1])
                if gy is not None and abs(gy - TOP_Y) <= 12.0 and abs(y - TOP_Y) <= 22.0 and abs(x - ROPE_X) <= 45.0:
                    return True, last
                if not grabbed and (x > ROPE_X + 55.0 or (y > y0 - 10.0 and time.monotonic() - t0 > 1.0)):
                    break
            time.sleep(0.02)
        return False, ("grabbed=" + str(grabbed) + " last=" + str(last))
    finally:
        if right_held:
            hw.kb("right", False)
        hw.kb("up", False)
        hw.release(); time.sleep(0.15)

def main():
    w = window.find_game_window()
    ensure_foreground(w); start_vision()
    hw = Hardware("COM5", w); tr = PositionTracker(w)
    try:
        for offset in (45, 55, 65, 75, 85):
            results = []
            for i in range(5):
                reset_to_ground(hw, tr)
                ok, info = trial(hw, tr, offset)
                results.append(ok)
                print("offset", offset, "trial", i + 1, ok, info, flush=True)
            print("SUMMARY", offset, sum(results), "/5", flush=True)
    finally:
        hw.release(); screen.grabber.stop()

if __name__ == "__main__":
    main()
