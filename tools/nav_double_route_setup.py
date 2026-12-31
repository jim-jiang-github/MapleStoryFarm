# -*- coding: utf-8 -*-
"""把角色从地面送到中层平台，作为二段跳路线真机测试的固定起点。"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "webui"), str(ROOT / "tools")]

import win32gui  # noqa: E402

from capture import screen, window  # noqa: E402
from inputs.hid import HidKeyboard  # noqa: E402
from nav.driver import AutoRunner  # noqa: E402
from nav_calibrate_live import PositionTracker, start_vision  # noqa: E402
from vision import charfinder  # noqa: E402

from nav_double_route_once import selected_nav_config, build_graph  # noqa: E402


GOAL = (1949.8, 1665.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM5")
    args = parser.parse_args()
    _config_path, cfg = selected_nav_config()
    graph = build_graph(cfg)
    hwnd = window.find_game_window()
    if not hwnd:
        raise RuntimeError("没有找到游戏窗口")
    window.bring_to_front()
    time.sleep(0.3)
    if int(win32gui.GetForegroundWindow()) != int(hwnd):
        raise RuntimeError("游戏窗口不在前台")

    screen.grabber.set_capture_fps(60, persist=False)
    charfinder.CHAR_FPS = 60
    if not start_vision():
        raise RuntimeError("视觉未就绪")
    tracker = PositionTracker(hwnd)
    keyboard = HidKeyboard(args.port)
    faults = []
    for _ in range(4):
        keyboard.release_all(force=True)
        time.sleep(0.025)

    def sample():
        item = tracker.sample(0.25)
        return item[1] if item else None

    def foreground():
        return int(win32gui.GetForegroundWindow()) == int(hwnd)

    def on_event(kind, data):
        if kind == "stuck":
            faults.append(dict(kind=kind, **data))

    started = time.monotonic()
    deadman = threading.Timer(
        35.0, lambda: keyboard.release_all(force=True))
    deadman.daemon = True
    deadman.start()
    runner = AutoRunner(
        graph, sample, keyboard, goal=GOAL, fg=foreground,
        goal_tolerance=(10.0, 10.0), tick=0.033, max_seconds=30.0,
        walk_lead=cfg["walk_lead"], speed_brake=cfg["speed_brake"],
        cruise=True, jump_align=cfg["jump_align"],
        edge_slow=cfg["edge_slow"], rope_jump_dx=cfg["rope_jump_dx"],
        on_event=on_event,
    )
    try:
        result = runner.run(max_frames=1000)
    finally:
        deadman.cancel()
        for _ in range(4):
            keyboard.release_all(force=True)
            time.sleep(0.025)
        screen.grabber.stop()

    ok = result.get("state") == "reached"
    report = {
        "ok": ok,
        "result": result,
        "faults": faults,
        "elapsed": round(time.monotonic() - started, 2),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if ok:
        print(f"[pass] 已到达中层起点 pos={result.get('pos')}", flush=True)
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
