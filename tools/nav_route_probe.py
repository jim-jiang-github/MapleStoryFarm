# -*- coding: utf-8 -*-
"""Probe the red-line rope and stair route with CH9329 and log trajectories."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav_calibrate_live import (Hardware, JUMP_KEY, PositionTracker, _ground_y,  # noqa: E402
                                climb_rope, ensure_foreground,
                                move_to_x, reset_to_ground,
                                runup_jump_to_platform, start_vision)
from capture import screen, window  # noqa: E402


def sample_while(hw, tracker, duration, extra=None):
    t0 = time.perf_counter()
    trace = []
    while time.perf_counter() - t0 < duration:
        if not extra():
            hw.release()
            raise RuntimeError("game lost foreground")
        item = tracker.sample()
        if item:
            t, feet, st = item
            trace.append([round(t - t0, 3), round(feet[0], 1),
                          round(feet[1], 1),
                          st.get("player_source")])
        time.sleep(0.01)
    return trace


def probe_runup_jump(hw, tracker, direction, trigger_x, target_x=None,
                     target_y=None, max_hold=0.75, jump_ms=60):
    sign = 1.0 if direction == "right" else -1.0
    item = tracker.wait_grounded()
    if not item:
        return {"ok": False, "msg": "not grounded"}
    hw.kb(direction, True)
    t0 = time.perf_counter()
    jumped_at = None
    jumped_x = None
    trace = []
    release_at = None
    landed = None
    while time.perf_counter() - t0 < 2.6:
        if not extra_fg(hw):
            hw.release()
            return {"ok": False, "msg": "lost foreground"}
        item = tracker.sample()
        if item:
            t, feet, st = item
            elapsed = t - t0
            gy = _ground_y(tracker, feet)
            trace.append([round(elapsed, 3), round(feet[0], 1),
                          round(feet[1], 1), gy])
            if jumped_at is None and (feet[0] - trigger_x) * sign >= 0:
                hw.tap(JUMP_KEY, jump_ms)
                jumped_at = elapsed
                jumped_x = feet[0]
            if jumped_at is not None and release_at is None:
                reached = (target_x is not None
                           and (feet[0] - target_x) * sign >= 0)
                if reached or elapsed - jumped_at >= max_hold:
                    hw.kb(direction, False)
                    release_at = elapsed
            if (jumped_at is not None and elapsed - jumped_at > 0.28
                    and target_y is not None and gy is not None
                    and abs(gy - target_y) <= 14):
                time.sleep(0.15)
                settled = tracker.sample()
                sy = _ground_y(tracker, settled[1]) if settled else None
                if settled and sy is not None and abs(sy - target_y) <= 14:
                    landed = settled[1]
                    break
        time.sleep(0.01)
    hw.kb(direction, False)
    return {"ok": landed is not None, "jumped_at": jumped_at,
            "jumped_x": jumped_x, "release_at": release_at,
            "landed": landed, "trace": trace}


def extra_fg(hw):
    import win32gui
    return int(win32gui.GetForegroundWindow()) == int(hw.hwnd)


def get_to_upper(hw, tracker, first_release=2100.0):
    reset_to_ground(hw, tracker)
    ok, info = climb_rope(hw, tracker)
    if not ok:
        raise RuntimeError(f"rope failed: {info}")
    ok, where = move_to_x(hw, tracker, args.first_start, tol=10.0, lead=0.0)
    if not ok:
        raise RuntimeError(f"walk to edge: {where}")
    res = probe_runup_jump(hw, tracker, "left", 2165.0,
                           target_x=first_release, target_y=1665.0)
    if not res["ok"]:
        raise RuntimeError(f"first jump failed: {res['trace'][-10:]}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--triggers", default="2060,2070,2080,2085")
    ap.add_argument("--max-hold", type=float, default=0.75)
    ap.add_argument("--first-release", default="2100")
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--first-trigger", type=float, default=2165.0)
    ap.add_argument("--first-start", type=float, default=2220.0)
    ap.add_argument("--jump-ms", type=int, default=60)
    args = ap.parse_args()
    hwnd = window.find_game_window()
    if not hwnd or not ensure_foreground(hwnd):
        raise RuntimeError("cannot foreground game")
    if not start_vision():
        raise RuntimeError("vision not ready")
    hw = Hardware(args.port, hwnd)
    tracker = PositionTracker(hwnd)
    out = {"first": None, "second": []}
    try:
        if args.first_only:
            for rel in [float(v) for v in args.first_release.split(",") if v]:
                trig, release = (rel, 2050.0) if "," not in args.first_release else (rel, 2050.0)
                reset_to_ground(hw, tracker)
                ok, info = climb_rope(hw, tracker)
                if not ok:
                    raise RuntimeError(f"rope failed: {info}")
                ok, where = move_to_x(hw, tracker, args.first_start, tol=10.0, lead=0.0)
                if not ok:
                    raise RuntimeError(f"walk: {where}")
                res = probe_runup_jump(hw, tracker, "left", args.first_trigger,
                                       target_x=release, target_y=1665.0, jump_ms=args.jump_ms)
                print("first trigger", trig, "release", release, "ok", res["ok"],
                      "jumped_x", res["jumped_x"],
                      "release_at", res["release_at"],
                      "landed", res["landed"],
                      "trace", res["trace"], flush=True)
                out["second"].append({"first_release": rel, **res})
            return
        out["first"] = get_to_upper(hw, tracker, float(args.first_release.split(",")[0]))
        print("first landed", out["first"]["landed"], flush=True)
        for trig in [float(v) for v in args.triggers.split(",") if v]:
            ok, where = move_to_x(hw, tracker, 1980.0, tol=10.0, lead=0.0)
            if not ok:
                raise RuntimeError(f"walk to 1980: {where}")
            res = probe_runup_jump(hw, tracker, "right", trig,
                                   target_x=2130.0, target_y=1605.0,
                                   max_hold=args.max_hold)
            out["second"].append({"trigger": trig, **res})
            print("trigger", trig, "ok", res["ok"],
                  "jumped_x", res["jumped_x"],
                  "landed", res["landed"],
                  "last", res["trace"][-6:], flush=True)
            if res["ok"]:
                break
            if res["trace"] and res["trace"][-1][2] > 1880:
                out["first"] = get_to_upper(hw, tracker)
            Path(r"C:\Users\JimJiang\AppData\Local\Temp\route_probe.json").write_text(
                json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        hw.release()
        screen.grabber.stop()


if __name__ == "__main__":
    main()
