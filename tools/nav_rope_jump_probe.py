# -*- coding: utf-8 -*-
"""Probe jumping left off rope x2185 toward platform y1665 with CH9329."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webui'))

from capture import screen, window  # noqa: E402
from nav_calibrate_live import (Hardware, JUMP_KEY, PositionTracker,  # noqa: E402
                                _ground_y, ensure_foreground,
                                move_to_x, reset_to_ground, start_vision)


def rope_climb_to(hw, tracker, rope_x, release_y, timeout=8.0):
    ok, where = move_to_x(hw, tracker, rope_x, tol=8.0, lead=0.0)
    if not ok:
        return False, f"walk to rope: {where}"
    hw.kb("up", True)
    t0 = time.monotonic()
    last_jump = 0.0
    samples = []
    try:
        while time.monotonic() - t0 < timeout:
            if not ensure_foreground(hw.hwnd):
                return False, "lost foreground"
            item = tracker.sample()
            if item:
                feet = item[1]
                samples.append([round(time.monotonic() - t0, 2),
                                round(feet[0], 1), round(feet[1], 1)])
                if feet[1] <= release_y:
                    return True, feet
                if time.monotonic() - last_jump > 0.8:
                    hw.tap(JUMP_KEY, 60)
                    last_jump = time.monotonic()
            time.sleep(0.02)
        return False, f"climb timeout last={samples[-5:]}"
    finally:
        hw.kb("up", False)


def jump_left(hw, tracker, release_target=2060.0):
    hw.kb("left", True)
    t0 = time.perf_counter()
    hw.tap(JUMP_KEY, 60)
    trace = []
    released = False
    landed = None
    while time.perf_counter() - t0 < 1.5:
        if not ensure_foreground(hw.hwnd):
            hw.release()
            return {"ok": False, "msg": "lost foreground", "trace": trace}
        item = tracker.sample()
        if item:
            t, feet, st = item
            gy = _ground_y(tracker, feet)
            trace.append([round(time.perf_counter() - t0, 3),
                          round(feet[0], 1), round(feet[1], 1), gy])
            if not released and feet[0] <= release_target:
                hw.kb("left", False)
                released = True
            if (time.perf_counter() - t0 > 0.28 and gy is not None
                    and abs(gy - 1665.0) <= 8.0 and abs(feet[1] - gy) <= 6.0):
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
    return {"ok": landed is not None, "landed": landed, "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--releases", default="1760,1740,1720,1700")
    ap.add_argument("--target-x", type=float, default=2060.0)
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
        for ry in [float(v) for v in args.releases.split(",") if v]:
            reset_to_ground(hw, tracker)
            ok, where = rope_climb_to(hw, tracker, 2185.0, ry)
            print("release_y", ry, "climb", ok, where, flush=True)
            if not ok:
                results.append({"release_y": ry, "climb": False, "where": where})
                continue
            res = jump_left(hw, tracker, args.target_x)
            results.append({"release_y": ry, "climb": True, **res})
            print("  jump ok", res["ok"], "landed", res.get("landed"),
                  "last", res["trace"][-8:], flush=True)
            Path(r"C:\Users\JimJiang\AppData\Local\Temp\rope_probe.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        hw.release()
        screen.grabber.stop()


if __name__ == "__main__":
    main()
