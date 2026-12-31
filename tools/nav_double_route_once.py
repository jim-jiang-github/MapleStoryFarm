# -*- coding: utf-8 -*-
"""在真机上用通用 AutoRunner 执行一次二段跳红色路线。

起点必须位于 102000000 中层平台（y≈1665），终点位于右上平台
（2457,1553）。脚本先把 A* 结果展开并确认它确实选择了二段跳捷径，
随后交给通用 AutoRunner 连续执行，不接受重规划或中途停顿。
"""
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
from nav.mapdata import MapData  # noqa: E402
from nav.navgraph import NavGraph  # noqa: E402
from nav_calibrate_live import PositionTracker, start_vision  # noqa: E402
from vision import charfinder  # noqa: E402


MAP_ID = 102000000
GOAL = (2457.0, 1553.0)


def selected_nav_config():
    root = Path.home() / "AppData" / "Roaming" / "TimeSaver"
    profiles = json.loads((root / "profiles.json").read_text(encoding="utf-8"))
    profile_id = str(profiles["selected"])
    path = root / "profiles" / profile_id / "navdbg.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def build_graph(cfg):
    if not cfg.get("double_jump"):
        raise RuntimeError("当前角色没有启用二段跳，无法规划红色捷径")
    return NavGraph(
        MapData(MAP_ID),
        jump_up=cfg["jump_up"], jump_up_dx=cfg["jump_up_dx"],
        jump_dx=cfg["jump_dx"], jump_air_speed=cfg["jump_air_speed"],
        jump_airtime=cfg["jump_airtime"], double_jump=True,
        double_jump_dx=cfg["double_jump_dx"],
        jump_min_up=cfg["jump_min_up"], land_inset=cfg["land_inset"],
        step_len=cfg["step_len"], climb_cost=cfg["climb_cost"],
        rope_anchor=cfg["rope_anchor"], rope_jump_dx=cfg["rope_jump_dx"],
        drop_dx=(cfg["drop_dx"] or None), drop_through=cfg["drop_through"],
        jump_safety=cfg["jump_safety"], takeoff_inset=cfg["takeoff_inset"],
        jump_shape=cfg["jump_shape"],
    )


def planned_leaves(graph, start, goal=GOAL):
    ids, acts, cost = graph.path(start, goal)
    if ids is None:
        raise RuntimeError(f"从 {start} 到 {goal} 无可行路线")
    steps = graph.steps(
        ids, acts, start_xy=start, goal_xy=goal, continuous=True)
    if not steps:
        raise RuntimeError("规划结果为空")
    leaves = list(steps[0].get("steps") or []) if len(steps) == 1 else steps
    if any(step.get("action") == "climb" for step in leaves):
        raise RuntimeError("规划仍在绕绳梯，没有选择红色捷径")
    if not any(int(step.get("air_jumps") or 1) == 2
               for step in leaves if step.get("action") == "jump"):
        raise RuntimeError("规划没有使用二段跳边")
    if cost > 2000.0 or len(leaves) > 25:
        raise RuntimeError(
            f"规划仍是绕路：cost={cost:.1f} children={len(leaves)}")
    return leaves, cost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM5")
    args = parser.parse_args()

    config_path, cfg = selected_nav_config()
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
    events = []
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
        events.append((kind, data))
        if kind in ("stuck", "replan"):
            faults.append(dict(kind=kind, **data))

    start = None
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and start is None:
        start = sample()
    if start is None:
        raise RuntimeError("没有定位到起点角色")
    if not (1777.0 <= start[0] <= 2093.0
            and abs(start[1] - 1665.0) <= 15.0):
        raise RuntimeError(f"起点不在中层平台：{start}")

    leaves, planned_cost = planned_leaves(graph, start)
    print(
        f"[plan] pose=({start[0]:.1f},{start[1]:.1f}) "
        f"cost={planned_cost:.1f} children={len(leaves)} "
        f"double_jumps={sum(int(s.get('air_jumps') or 1) == 2 for s in leaves)}",
        flush=True,
    )

    started = time.monotonic()
    deadman = threading.Timer(
        32.0, lambda: keyboard.release_all(force=True))
    deadman.daemon = True
    deadman.start()
    runner = AutoRunner(
        graph, sample, keyboard, goal=GOAL, fg=foreground,
        goal_tolerance=(10.0, 10.0), tick=0.033, max_seconds=28.0,
        walk_lead=cfg["walk_lead"], speed_brake=cfg["speed_brake"],
        cruise=True, jump_align=cfg["jump_align"],
        edge_slow=cfg["edge_slow"], rope_jump_dx=cfg["rope_jump_dx"],
        on_event=on_event,
    )
    try:
        result = None
        snapshots = []
        for _ in range(1200):
            result = runner.step_once()
            child_state = runner.pilot._continuous_route_state or {}
            snapshots.append({
                "t": round(time.monotonic() - started, 3),
                "pos": result.get("pos"),
                "state": result.get("state"),
                "index": child_state.get("index"),
                "action": child_state.get("current_action"),
                "failed": child_state.get("failed"),
                "note": runner.pilot.note,
            })
            if result.get("state") in (
                    "reached", "gave_up", "unreachable", "no_progress",
                    "no_focus"):
                break
            if time.monotonic() - started > 28.0:
                result = {"state": "timeout", "pos": result.get("pos")}
                break
            time.sleep(0.033)
    finally:
        deadman.cancel()
        for _ in range(4):
            keyboard.release_all(force=True)
            time.sleep(0.025)
        screen.grabber.stop()

    state = result.get("state") if result else None
    ok = state == "reached" and not faults
    report = {
        "ok": ok,
        "config": str(config_path),
        "start": list(start),
        "goal": list(GOAL),
        "planned_cost": round(planned_cost, 1),
        "planned_children": len(leaves),
        "planned_double_jumps": sum(
            int(s.get("air_jumps") or 1) == 2 for s in leaves),
        "result": result,
        "replans": runner.replans,
        "faults": faults,
        "trace": list(runner.pilot.trace),
        "snapshots": snapshots if not ok else [],
        "elapsed": round(time.monotonic() - started, 2),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
