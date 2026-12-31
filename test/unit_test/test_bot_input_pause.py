"""聊天发送期间暂停挂机与自动补给输入的回归测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TIMESAVER_DATA_DIR",
    tempfile.mkdtemp(prefix="timesaver-bot-pause-"),
)
sys.path.insert(0, str(ROOT / "webui"))

from bot import Bot, DEFAULTS  # noqa: E402


class BotInputPauseTest(unittest.TestCase):
    def test_pause_releases_keys_and_resumes_after_chat(self):
        calls = []

        def sender(name, down):
            calls.append((name, bool(down)))
            return True

        bot = Bot(get_state=lambda: {}, sender=sender)
        bot.cfg = dict(DEFAULTS)
        bot.cfg["on"] = True
        bot._down.add("right")
        bot._held = 1
        bot._jcast = ("skill", "KeyQ", time.time() + 1)
        steps = []
        bot._step = lambda _cfg: steps.append(True)
        bot._ensure_thread()
        try:
            self.assertTrue(bot.begin_input_pause("chat"))
            self.assertIn(("right", False), calls)
            self.assertFalse(bot._down)
            self.assertEqual(bot._held, 0)
            self.assertIsNone(bot._jcast)
            self.assertFalse(bot.begin_input_pause("other"))

            paused_at = len(steps)
            time.sleep(0.08)
            self.assertEqual(len(steps), paused_at)

            self.assertTrue(bot.end_input_pause("chat"))
            deadline = time.monotonic() + 0.5
            while len(steps) <= paused_at and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreater(len(steps), paused_at)
        finally:
            bot.stop()


if __name__ == "__main__":
    unittest.main()
