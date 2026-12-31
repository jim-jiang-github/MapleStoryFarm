import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "tools"))

import cv2
import win32gui

from capture import screen, window
from inputs.hid import HidKeyboard
from nav import NavPipeline
import nav_calibrate_live as live
from nav_calibrate_live import PositionTracker, start_vision
from vision import charfinder

MAP_ID = 102000000
PORT = os.environ.get("NAV_PORT", "COM5")
ROPE_X = 2185.0
TOP_Y = 1725.0
APPROACH_X = ROPE_X - 60.0
UPPER_Y = 1665.0
UPPER_VISUAL_Y = 1679.0
EMPTY_NAMEPLATE = {
    "ok": False, "conf": 0.0, "box": None, "screen": None,
    "scale": None, "ms": 0.0, "tpl": False,
}
ORIGINAL_NAMEPLATE = live._nameplate_provider


def fresh_nameplate():
    """Reject nameplate coordinates older than 80ms so the edge trigger is current."""
    with charfinder.char_lock:
        box = charfinder.char_state.get("box")
        score = charfinder.char_state.get("score") or 0.0
        ts = float(charfinder.char_state.get("ts") or 0.0)
        misses = int(charfinder.char_state.get("misses") or 0)
    if not box or time.time() - ts > 0.06 or misses > 3:
        return dict(EMPTY_NAMEPLATE)
    return ORIGINAL_NAMEPLATE()


class SoftKeyboard:
    def __init__(self):
        from inputs import sendinput
        self._send = sendinput.send_key
        self._held = set()

    def __call__(self, name, down):
        if self._send(name, bool(down)) < 1:
            raise RuntimeError(f"SendInput 拒绝按键 {name} {down}")
        if down:
            self._held.add(name)
        else:
            self._held.discard(name)

    def release_all(self, force=False):
        for name in list(self._held):
            self._send(name, False)
        self._held.clear()


def main():
    hwnd = window.find_game_window()
    if not hwnd:
        raise RuntimeError("找不到游戏窗口")
    window.bring_to_front()
    time.sleep(0.3)
    if int(win32gui.GetForegroundWindow()) != int(hwnd):
        raise RuntimeError("游戏窗口不在前台")

    screen.grabber.set_capture_fps(60, persist=False)
    charfinder.CHAR_FPS = 60
    if not start_vision():
        raise RuntimeError("抓屏或人物定位没有就绪")
    live._nameplate_provider = fresh_nameplate
    tracker = PositionTracker(hwnd)
    kb = (SoftKeyboard() if os.environ.get("NAV_INPUT") == "soft"
          else HidKeyboard(PORT))
    kb.release_all(force=True)
    stages = []
    position_meta = {"age": 0.0, "seen_at": 0.0, "source": ""}

    def foreground():
        try:
            return int(win32gui.GetForegroundWindow()) == int(hwnd)
        except Exception:
            return False

    def require_foreground():
        if not foreground():
            kb.release_all(force=True)
            raise RuntimeError("游戏失去前台，已停止并松开全部按键")

    def set_key(name, down):
        if down:
            require_foreground()
        if hasattr(kb, "set_keys"):
            # 每个方向键抬起都强制发全量 HID 状态，避免一次丢帧后右键
            # 仍留在游戏里与后续左键抵消。
            kb.set_keys((name,), bool(down), force=not down)
            if down and name == "jump" and hasattr(kb, "_flush_state"):
                # 连续重发完整状态，覆盖单帧 HID 上报偶发丢失；左键始终不松。
                for _ in range(2):
                    time.sleep(0.008)
                    with kb._lock:
                        kb._flush_state()
            if not down:
                time.sleep(0.015)
                kb.set_keys((name,), False, force=True)
        else:
            kb(name, down)

    def safe_sleep(seconds):
        deadline = time.monotonic() + float(seconds)
        while time.monotonic() < deadline:
            require_foreground()
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

    def pulse(name, ms):
        set_key(name, True)
        safe_sleep(ms / 1000.0)
        set_key(name, False)

    def sample(timeout=0.2):
        item = tracker.sample(timeout)
        if not item:
            return None
        with charfinder.char_lock:
            ts = float(charfinder.char_state.get("ts") or 0.0)
        position_meta["age"] = max(0.0, time.time() - ts) if ts else 0.0
        position_meta["seen_at"] = time.time()
        position_meta["source"] = str(item[2].get("player_source") or "")
        return float(item[1][0]), float(item[1][1])

    start = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and start is None:
        start = sample(0.35)
    if start is None:
        raise RuntimeError("没有定位到起点角色")
    print(f"[start] feet=({start[0]:.1f},{start[1]:.1f}) rope_x={ROPE_X:.0f}", flush=True)

    try:
        # 1) 地面一口气跑到斜跳窗口，向右上斜跳；飞到绳心前松开右键、
        #    保持上键完成抓取，全程不刹车、不等待定位稳定。
        set_key("right", True)
        t0 = time.monotonic()
        last = start
        while True:
            require_foreground()
            pos = sample(0.08)
            if pos is not None:
                last = pos
            if last is not None and last[0] >= APPROACH_X:
                break
            if time.monotonic() - t0 > 9.0:
                raise RuntimeError(f"地面跑向绳底超时 pos={last}")
        stages.append({"stage": "ground_run", "feet": list(last or start)})
        print(f"[stage] 地面跑入抓绳窗口 pos=({last[0]:.1f},{last[1]:.1f})", flush=True)

        set_key("up", True)
        pulse("jump", 100)

        y0 = last[1]
        best_y = y0
        grabbed = False
        right_held = True
        t_jump = time.monotonic()
        while time.monotonic() - t_jump < 2.5:
            pos = sample(0.02)
            if pos is None:
                continue
            x, y = pos
            last = pos
            best_y = min(best_y, y)
            if right_held and x >= ROPE_X - 45.0:
                set_key("right", False)
                right_held = False
            # 普通斜跳峰值约 78px；越过 90px 仍贴在绳身内，才是真的进入攀爬。
            if y0 - best_y >= 90.0 and abs(x - ROPE_X) <= 22.0:
                grabbed = True
                break
            if x > ROPE_X + 65.0:
                break
        if right_held:
            set_key("right", False)
        if not grabbed:
            raise RuntimeError(f"没有抓到绳子 pos={last} rise={y0 - best_y:.1f}")
        stages.append({"stage": "rope_grab", "feet": list(last)})
        print(f"[stage] 已抓到绳子 pos=({last[0]:.1f},{last[1]:.1f})", flush=True)

        # 在持续上爬时清空可能残留的跳跃键状态；上键始终按住，不停步。
        for _ in range(4):
            set_key("jump", False)
            time.sleep(0.01)
        # 2) 保持按住上，一口气爬到绳顶；不松手、不做微调。
        t_climb = time.monotonic()
        best_climb = last[1]
        still_y = 0.0
        while time.monotonic() - t_climb < 5.0:
            pos = sample(0.08)
            if pos is None:
                continue
            x, y = pos
            last = pos
            if y < best_climb - 1.0:
                best_climb = y
                still_y = 0.0
            else:
                still_y += 0.08
            if abs(x - ROPE_X) <= 28.0 and y <= TOP_Y + 20.0:
                break
        else:
            raise RuntimeError(f"爬绳没有到顶 pos={last}")
        stages.append({"stage": "rope_climb", "feet": list(last)})
        print(f"[stage] 已爬到绳顶 pos=({last[0]:.1f},{last[1]:.1f})", flush=True)

        if os.environ.get("NAV_TOP_HOLD"):
            hold = []
            t_hold = time.monotonic()
            while time.monotonic() - t_hold < 1.2:
                pos = sample(0.04)
                if pos is not None:
                    last = pos
                    hold.append([round(time.monotonic() - t_hold, 3),
                                 round(pos[0], 1), round(pos[1], 1)])
            print(json.dumps({"hold": hold}), flush=True)
            raise RuntimeError("NAV_TOP_HOLD probe finished")

        # 3) 继续按住上键自然站上中间平台，不再做任何反向横移。
        t_land = time.monotonic()
        while time.monotonic() - t_land < 2.0:
            pos = sample(0.02)
            if pos is None:
                continue
            x, y = pos
            last = pos
            if abs(x - ROPE_X) <= 25.0 and abs(y - TOP_Y) <= 5.0:
                break
        else:
            raise RuntimeError(f"没有自然站上中间平台 pos={last}")
        stages.append({"stage": "platform_land", "feet": list(last)})
        set_key("up", False)
        print(f"[stage] 已自然站上平台并继续向左 pos=({last[0]:.1f},{last[1]:.1f})", flush=True)

        jump_x = float(os.environ.get("NAV_JUMP_X", "2148"))
        # 4) 从平台右侧落地后连续左跑，检测到进入边缘起跳窗就立刻起跳。
        set_key("left", True)
        t_wait = time.monotonic()
        motion = []
        while time.monotonic() - t_wait < 1.5:
            pos = sample(0.02)
            now = time.monotonic()
            if pos is not None:
                last = pos
                if position_meta["source"] == "nameplate":
                    captured_at = now - min(position_meta["age"], 0.06)
                    if not motion or captured_at - motion[-1][0] >= 0.008:
                        motion.append((captured_at, pos[0]))
                    cutoff = now - 0.16
                    motion[:] = [item for item in motion if item[0] >= cutoff]
            if len(motion) >= 4:
                mean_t = sum(item[0] for item in motion) / len(motion)
                mean_x = sum(item[1] for item in motion) / len(motion)
                var_t = sum((item[0] - mean_t) ** 2 for item in motion)
                if var_t > 1e-7:
                    velocity = sum((item[0] - mean_t) * (item[1] - mean_x)
                                   for item in motion) / var_t
                    velocity = max(-175.0, min(-80.0, velocity))
                    predicted_x = mean_x + velocity * (now - mean_t)
                    if predicted_x <= jump_x:
                        break
        else:
            raise RuntimeError(f"没有进入左侧起跳窗口 pos={last} motion={motion[-4:]}")
        set_key("jump", True)
        jump_down = True
        t_air = time.monotonic()
        jump_trace = []
        next_jump_resend = 0.0
        while time.monotonic() - t_air < 1.5:
            elapsed = time.monotonic() - t_air
            want_jump = elapsed < 0.32
            # 持续按住阶段周期性重发完整状态，避免单帧 HID 上报丢失。
            now = time.monotonic()
            if want_jump and now >= next_jump_resend and hasattr(kb, "_flush_state"):
                with kb._lock:
                    kb._flush_state()
                next_jump_resend = now + 0.015
            # 一次持续按住完成完整长跳；左键在全程保持，不松方向。
            if want_jump != jump_down:
                set_key("jump", want_jump)
                jump_down = want_jump
            pos = sample(0.02)
            if pos is None:
                continue
            x, y = pos
            last = pos
            jump_trace.append([round(elapsed, 3), round(x, 1), round(y, 1)])
            if x <= 2000.0:
                set_key("left", False)
        set_key("jump", False)
        set_key("up", False)
        set_key("left", False)

        # 5) 只读验收：必须站在目标平台范围内，且连续多帧 y 不再变化。
        #    下落穿过平台时 y 每帧持续增加，不会被误判为落地。
        t_land = time.monotonic()
        landed = 0
        prev_land_y = None
        while time.monotonic() - t_land < 2.0:
            pos = sample(0.04)
            if pos is None:
                continue
            x, y = pos
            last = pos
            jump_trace.append([round(time.monotonic() - t_air, 3), round(x, 1), round(y, 1)])
            on_target = (
                1777.0 <= x <= 2093.0
                and (abs(y - UPPER_Y) <= 12.0
                     or abs(y - UPPER_VISUAL_Y) <= 12.0))
            if on_target and prev_land_y is not None and abs(y - prev_land_y) <= 2.0:
                landed += 1
                if landed >= 5:
                    break
            else:
                landed = 0 if not on_target else landed
            prev_land_y = y
        if landed < 5:
            raise RuntimeError(f"没有落到目标平台 pos={last} trace={jump_trace}")
        stages.append({"stage": "upper_platform", "feet": list(last)})
        print(f"[pass] 已连续完成整段路线 pos=({last[0]:.1f},{last[1]:.1f})", flush=True)
        result = {"ok": True, "elapsed": round(time.monotonic() - t0, 2),
                  "final_feet": list(last), "stages": stages,
                  "jump_trace": jump_trace}
    finally:
        for _ in range(4):
            kb.release_all(force=True)
            time.sleep(0.025)
        screen.grabber.stop()

    shot = Path(os.environ.get("NAV_RESULT_IMAGE")
                or (Path(os.environ.get("TEMP") or ".") /
                    "timesaver-nav-redline-result.png"))
    cv2.imwrite(str(shot), screen.grabber.snapshot())
    result["final_frame"] = str(shot)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
