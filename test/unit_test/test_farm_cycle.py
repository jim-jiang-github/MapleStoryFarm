import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "webui"))

from runtime.farm_cycle import FarmCycleController


class FakeBot:
    def __init__(self):
        self.cfg = {"on": False, "mm_zone": []}
        self.events = []
        self.monsters = 0
        self.pause_owner = ""

    def snapshot(self):
        return dict(self.cfg), {"act": "测试"}

    def update_cfg(self, patch, save=True, source="test"):
        self.cfg.update(patch)
        self.events.append(("cfg", dict(patch)))
        return dict(self.cfg)

    def set_on(self, on, save=True, source="test"):
        self.cfg["on"] = bool(on)
        self.events.append(("on", bool(on)))
        return bool(on)

    def ensure_active(self):
        self.events.append(("ensure",))

    def begin_input_pause(self, owner):
        self.pause_owner = owner
        self.events.append(("pause",))
        return True

    def end_input_pause(self, owner):
        if self.pause_owner == owner:
            self.pause_owner = ""
            self.events.append(("resume",))
            return True
        return False

    def release_all(self):
        self.events.append(("release",))

    def area_monster_count(self):
        return self.monsters


class FakeNav:
    def __init__(self):
        self.lock = threading.RLock()
        self.cfg = {"nav_enabled": False}
        self.goal = (10.0, 20.0)
        self.auto_run = False
        self.mode = "idle"
        self.err = ""
        self._auto_next = False
        self.started = []

    def ensure(self):
        return True

    def start_auto(self, refresh=True):
        self.auto_run = True
        self.mode = "running"
        self.cfg["nav_enabled"] = True
        self.started.append((tuple(self.goal), refresh))
        return True, ""

    def _halt(self, why=""):
        self.auto_run = False
        self._auto_next = False
        self.mode = "idle"


class FarmCycleTest(unittest.TestCase):
    def _controller(self, tmp):
        returns = [
            {"name": "下层", "goal": [100, 200],
             "mm_zone": [0.1, 0.0, 0.5, 1.0], "max_seconds": 30,
             "clear_seconds": 1.0, "monster_threshold": 0},
            {"name": "上层", "goal": [100, 100],
             "mm_zone": [0.5, 0.0, 0.9, 1.0], "max_seconds": 20,
             "clear_seconds": 1.0, "monster_threshold": 0},
        ]
        bot, nav = FakeBot(), FakeNav()
        ctl = FarmCycleController(
            bot, lambda: nav, Path(tmp) / "farm_cycle.json")
        ctl.set_config(returns)
        return ctl, bot, nav

    def test_clear_area_navigates_and_changes_zone(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl, bot, nav = self._controller(tmp)
            ok, msg = ctl.start()
            self.assertTrue(ok, msg)
            deadline = time.monotonic() + 2.0
            while ctl.state()["phase"] != "navigating" and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(ctl.state()["phase"], "navigating")
            self.assertEqual(nav.started[-1][0], (100.0, 100.0))

            # 模拟寻路器到达目标；_finish_arrival 会清 goal 并关标注。
            with nav.lock:
                nav.goal = None
                nav.auto_run = False
                nav.mode = "idle"
                nav.cfg["nav_enabled"] = False
            deadline = time.monotonic() + 2.0
            while ctl.state()["area_index"] != 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            state = ctl.state()
            self.assertTrue(state["running"])
            self.assertEqual(state["phase"], "farming")
            self.assertEqual(state["area_index"], 1)
            self.assertTrue(bot.cfg["on"])
            self.assertEqual(bot.cfg["mm_zone"], [0.5, 0.0, 0.9, 1.0])
            self.assertIn(("release",), bot.events)
            ctl.stop("test")

    def test_config_requires_two_areas_to_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot, nav = FakeBot(), FakeNav()
            ctl = FarmCycleController(
                bot, lambda: nav, Path(tmp) / "farm_cycle.json")
            ok, msg = ctl.start()
            self.assertFalse(ok)
            self.assertIn("两个区域", msg)


if __name__ == "__main__":
    unittest.main()
