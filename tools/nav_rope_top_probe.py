# -*- coding: utf-8 -*-
"""Probe jump-off from rope top x2185 with CH9329."""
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
from nav_calibrate_live import (Hardware, JUMP_KEY, PositionTracker,  # noqa: E402
                                _ground_y, climb_rope, ensure_foreground,
                                reset_to_ground, start_vision)


def trial(hw, tracker, mode, target_x=2060.0):
    reset_to_ground(hw, tracker)
    ok, where = climb_rope(hw, tracker)
    if not ok:
        return {"mode": mode, "climb": False, "where": where}
    hw.kb("left", True)
    t0 = time.perf_counter()
    if mode == "hold_left_first":
        time.sleep(0.20)
    hw.tap(JUMP_KEY, 60)
    trace = []
    released = False
    landed = None
    while time.perf_counter() - t0 < 1.6:
        if not ensure_foreground(hw.hwnd):
            hw.release()
            return {"mode": mode, "ok": False, "msg": "lost foreground", "trace": trace}
        item = tracker.sample()
        if item:
            t, feet, st = item
            gy = _ground_y(tracker, feet)
            trace.append([round(time.perf_counter() - t0, 3),
                          round(feet[0], 1), round(feet[1], 1), gy])
            if not released and feet[0] <= target_x:
                hw.kb("left", False)
                released = True
            if (time.perf_counter() - t0 > 0.28 and gy is not None
                    and abs(gy - 1665.0) <= 8.0
                    and abs(feet[1] - gy) <= 6.0):
                time.sleep(0.15)
                settled = tracker.sample()
                if settled:
                    sy = _ground_y(tracker, settled[1])
                    if (sy is not None and abs(sy - 1665.0) <= 8.0
                            and abs(settled[1][1] - sy) <= 6.0):
                        landed = settled[1]
                        break
        time.sleep(0.01)
    hw.kb("left", False)
    return {"mode": mode, "ok": landed is not None,
            "landed": landed, "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--modes", default="immediate,hold_left_first")
    args = ap.parse_args()
    hwnd = window.find_game_window()
    if not hwnd or not ensure_foreground(hwnd):
        raise RuntimeError("cannot foreground game")
    if not start_vision():
        raise RuntimeError("vision not ready")
    hw = Hardware(args.port, hwnd)
    tracker = PositionTracker(hwnd)
    results = []
    try:
        for mode in args.modes.split(","):
            res = trial(hw, tracker, mode)
            results.append(res)
            print("mode", mode, "ok", res.get("ok"), "landed", res.get("landed"),
                  "trace", res.get("trace", [])[-15:], flush=True)
            Path(r"C:\Users\JimJiang\AppData\Local\Temp\rope_top_probe.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        hw.release()
        screen.grabber.stop()


if __name__ == "__main__":
    main()
