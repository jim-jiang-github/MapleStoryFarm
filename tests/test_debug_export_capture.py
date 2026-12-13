# -*- coding: utf-8 -*-
"""Debug export must keep the bot loop alive on hardware input."""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

import bot


class ExportCaptureTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.b = bot.Bot(
            get_state=lambda: {
                "fg": False, "hp": 100.0, "mp": 100.0,
                "char": None, "size": (1366, 768),
                "monsters": [], "dot": None, "view": None, "hud": None,
            },
            sender=lambda name, down: self.calls.append((name, down)),
        )
        self.b.cfg = dict(bot.DEFAULTS)
        self.b.cfg["on"] = True
        self.b.cfg["auto_supplies"] = False
        self.b.cfg["bot_mode"] = "patrol"

    def test_without_export_capture_lost_focus_stops(self):
        self.b._step(self.b.cfg, now=time.time())
        self.assertEqual(self.b.snapshot()[1]["act"], "游戏不在前台")
        self.assertFalse(self.b.diag_snapshot()["export_capture"])

    def test_export_capture_continues_decision_with_lost_focus(self):
        self.b.set_export_capture(True)
        try:
            self.b._step(self.b.cfg, now=time.time())
            status = self.b.snapshot()[1]
            diag = self.b.diag_snapshot()
        finally:
            self.b.set_export_capture(False)

        self.assertNotEqual(status["act"], "游戏不在前台")
        self.assertTrue(diag["export_capture"])
        self.assertFalse(self.b.diag_snapshot()["export_capture"])


if __name__ == "__main__":
    unittest.main()
