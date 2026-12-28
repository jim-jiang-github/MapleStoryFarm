# -*- coding: utf-8 -*-
"""寻路按键出口跟随全局输入模式；测试全程使用替身，不发真键。"""

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
_TMP = tempfile.TemporaryDirectory(prefix="msf-nav-input-")
os.environ["TIMESAVER_DATA_DIR"] = _TMP.name

from navui import debugger as navdebug  # noqa: E402


class _Hid:
    alive = True
    port = "COM9"


class _Sender:
    def __init__(self, route="hid", started=True, hardware=True):
        self._started = started
        self.mode = route
        self.hid = _Hid() if hardware else None
        self.err = ""
        self.events = []
        self.release_all_calls = 0

    def active_route(self):
        return self.mode

    def describe(self):
        return "CH9329F COM9" if self.mode == "hid" else "软件注入"

    def __call__(self, name, down, force=False):
        self.events.append((name, bool(down), bool(force)))
        return True, self.mode

    def release_all(self):
        self.release_all_calls += 1


class _Bot:
    def __init__(self, sender, on=False):
        self.sender = sender
        self.on = on

    def snapshot(self):
        return {"on": self.on}, {}


def _runtime_modules(sender, on=False):
    botrun = types.ModuleType("runtime.botrun")
    botrun.game_bot = _Bot(sender, on)
    runtime = types.ModuleType("runtime")
    runtime.botrun = botrun
    return {"runtime": runtime, "runtime.botrun": botrun}


class NavGlobalInputTests(unittest.TestCase):
    def setUp(self):
        self.dbg = navdebug.NavDebugger()
        self.dbg.cfg["input"] = "global"

    def test_default_and_legacy_config_follow_global(self):
        self.assertEqual(self.dbg.cfg["input"], "global")
        legacy = navdebug._merge_saved(dict(self.dbg.cfg), {"input": "none"})
        self.assertEqual(legacy["input"], "global")
        explicit = navdebug._merge_saved(
            dict(self.dbg.cfg),
            {"input": "none", "input_choice_v2": True},
        )
        self.assertEqual(explicit["input"], "none")

    def test_global_hid_sender_reuses_current_hardware(self):
        sender = _Sender()
        with patch.dict(sys.modules, _runtime_modules(sender)):
            nav_sender, release, desc, _ = self.dbg._make_sender()
            nav_sender("right", True)
            nav_sender("jump", True)
            release()
        self.assertCountEqual(sender.events, [
            ("right", True, False),
            ("jump", True, False),
            ("right", False, True),
            ("jump", False, True),
        ])
        self.assertEqual(sender.release_all_calls, 0)
        self.assertIn("CH9329F", desc)

    def test_running_bot_blocks_navigation(self):
        sender = _Sender()
        with patch.dict(sys.modules, _runtime_modules(sender, on=True)):
            with self.assertRaises(RuntimeError):
                self.dbg._make_sender()
        self.assertEqual(sender.events, [])

    def test_unstarted_global_input_stays_readonly(self):
        sender = _Sender(started=False)
        with patch.dict(sys.modules, _runtime_modules(sender)):
            nav_sender, _release, desc, _ = self.dbg._make_sender()
            nav_sender("right", True)
        self.assertEqual(sender.events, [])
        self.assertTrue(desc.startswith("只读"))

    def test_missing_hardware_reports_error(self):
        sender = _Sender(hardware=False)
        with patch.dict(sys.modules, _runtime_modules(sender)):
            with self.assertRaises(RuntimeError):
                self.dbg._make_sender()
        self.assertEqual(sender.events, [])

    def test_explicit_readonly_is_respected(self):
        sender = _Sender()
        self.dbg.cfg["input"] = "none"
        with patch.dict(sys.modules, _runtime_modules(sender)):
            nav_sender, _release, desc, _ = self.dbg._make_sender()
            nav_sender("right", True)
        self.assertEqual(sender.events, [])
        self.assertEqual(desc, "只读（不发真键）")


if __name__ == "__main__":
    unittest.main()
