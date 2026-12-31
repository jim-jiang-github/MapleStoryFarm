import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "webui"), str(ROOT / "tools")]

from capture import screen, window
from nav_calibrate_live import (Hardware, PositionTracker, ensure_foreground,
                                start_vision)


class SoftHardware:
    def __init__(self):
        from inputs import sendinput
        self._send = sendinput.send_key
        self._held = set()

    def kb(self, name, down):
        if self._send(name, bool(down)) < 1:
            raise RuntimeError(f"SendInput 拒绝按键 {name} {down}")
        if down:
            self._held.add(name)
        else:
            self._held.discard(name)

    def release(self):
        for name in list(self._held):
            self._send(name, False)
        self._held.clear()

hwnd = window.find_game_window()
if not hwnd or not ensure_foreground(hwnd) or not start_vision():
    raise RuntimeError("无法准备游戏视觉")
import os
hw = SoftHardware() if os.environ.get("NAV_INPUT") == "soft" else Hardware(os.environ.get("NAV_PORT", "COM5"), hwnd)
if os.environ.get("NAV_INPUT") != "soft":
    for _ in range(4):
        hw.release()
        time.sleep(0.025)
tracker = PositionTracker(hwnd)
item = None
try:
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and item is None:
        item = tracker.sample()
    if item is None:
        raise RuntimeError("无法定位当前角色")
    print("before", item[1], flush=True)
    if item[1][1] < 1900:
        # 从终点平台直接按住左键，从左缘落回地面；不经过绳子和抓取动作。
        hw.kb("left", True)
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            sample = tracker.sample()
            if sample:
                item = sample
                if item[1][1] >= 1900.0 and item[1][0] <= 1785.0:
                    break
        hw.kb("left", False)
        if item[1][1] < 1900.0:
            raise RuntimeError(f"角色落回地面失败: {item[1]}")
    if item[1][0] > 1780:
        hw.kb("left", True)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            item = tracker.sample()
            if item and item[1][0] <= 1780:
                break
        hw.kb("left", False)
    item = tracker.sample()
    print("after", item[1] if item else None, flush=True)
finally:
    for _ in range(4):
        hw.release()
        time.sleep(0.025)
    screen.grabber.stop()
