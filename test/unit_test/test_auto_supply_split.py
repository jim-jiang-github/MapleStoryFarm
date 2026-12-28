# -*- coding: utf-8 -*-
"""自动补 HP / MP 分离以及拾取只跟随挂机运行。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

TEST_DATA = tempfile.TemporaryDirectory(prefix="timesaver-auto-supply-")
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))

from bot import config  # noqa: E402
from bot.brain import Bot  # noqa: E402

CHAR = [600, 300, 660, 320]


class AutoSupplySplitTest(unittest.TestCase):
    def make(self, calls, **patch):
        bot = Bot(
            get_state=lambda: {
                "fg": True,
                "hp": 10.0,
                "mp": 10.0,
                "char": CHAR,
                "size": (1280, 720),
                "monsters": [],
            },
            sender=lambda name, down: calls.append((name, down)),
        )
        bot.cfg = config.clamp_cfg({
            "on": False,
            "bot_mode": "fixed",
            "auto_supplies": False,
            "auto_hp": False,
            "auto_mp": False,
            "pick": False,
            "pot_key": "KeyH",
            "mp_key": "KeyM",
            "pick_key": "KeyP",
            **patch,
        })
        bot._ensure_thread = lambda: None
        bot._was_fg = True
        return bot

    def test_auto_potion_switches_are_independent(self):
        calls = []
        bot = self.make(calls)
        bot.set_auto_potion("hp", True, save=False)
        self.assertTrue(bot.cfg["auto_hp"])
        self.assertFalse(bot.cfg["auto_mp"])
        self.assertTrue(bot.cfg["auto_supplies"])
        self.assertFalse(bot.cfg["pick"])

        bot.set_auto_potion("mp", True, save=False)
        bot.set_auto_potion("hp", False, save=False)
        self.assertFalse(bot.cfg["auto_hp"])
        self.assertTrue(bot.cfg["auto_mp"])
        self.assertFalse(bot.cfg["pick"])

    def test_starting_farm_enables_both_potions_and_pickup(self):
        calls = []
        bot = self.make(calls)
        bot.set_on(True, save=False)
        self.assertTrue(bot.cfg["auto_hp"])
        self.assertTrue(bot.cfg["auto_mp"])
        self.assertTrue(bot.cfg["pick"])

    def test_runtime_respects_each_potion_switch(self):
        for hp_on, mp_on in ((True, False), (False, True)):
            calls = []
            bot = self.make(calls, auto_hp=hp_on, auto_mp=mp_on,
                            auto_supplies=hp_on or mp_on)
            bot._step(bot.cfg, now=10.0)
            called = {name for name, down in calls if down}
            self.assertEqual("KeyH" in called, hp_on)
            self.assertEqual("KeyM" in called, mp_on)

    def test_pickup_only_runs_while_farm_is_on(self):
        calls = []
        bot = self.make(calls, pick=True)
        bot._step(bot.cfg, now=10.0)
        self.assertNotIn("KeyP", {name for name, down in calls if down})

        calls.clear()
        bot.cfg["on"] = True
        bot._step(bot.cfg, now=10.0)
        self.assertIn("KeyP", {name for name, down in calls if down})


if __name__ == "__main__":
    unittest.main()
