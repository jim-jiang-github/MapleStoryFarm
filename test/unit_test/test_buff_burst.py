"""Buff 到期后 5 次、100ms 间隔连发的决策测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TIMESAVER_DATA_DIR",
    tempfile.mkdtemp(prefix="timesaver-buff-burst-"),
)
sys.path.insert(0, str(ROOT / "webui"))

from bot import Bot, DEFAULTS  # noqa: E402


class BuffBurstTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def sender(name, down):
            self.calls.append((name, bool(down)))
            return True

        self.bot = Bot(get_state=lambda: {}, sender=sender)
        self.bot.cfg = dict(DEFAULTS)
        self.bot.cfg["on"] = True
        self.bot.cfg["buffs"] = [{
            "key": "KeyQ", "interval_ms": 60000,
            "hp_min_pct": 0, "mp_min_pct": 0,
        }]

    def _step(self, now, hp=100.0, mp=100.0):
        self.calls.clear()
        self.bot._buff_step(self.bot.cfg, hp, mp, now)
        return [name for name, down in self.calls if down]

    def test_due_buff_is_sent_five_times_with_100ms_gaps(self):
        with patch("bot.brain.time.sleep"):
            self.assertEqual(self._step(1.0), ["KeyQ"])
            self.assertEqual(self._step(1.05), [])
            for now in (1.1, 1.2, 1.3, 1.4):
                with self.subTest(now=now):
                    self.assertEqual(self._step(now), ["KeyQ"])
            self.assertEqual(self._step(1.5), [])

    def test_started_burst_continues_while_other_actions_are_running(self):
        self.bot.cfg["buffs"][0].update({
            "hp_min_pct": 50.0,
            "mp_min_pct": 50.0,
        })
        with patch("bot.brain.time.sleep"):
            self.assertEqual(self._step(1.0, hp=60.0, mp=60.0), ["KeyQ"])
            # 连发已经开始后，即使血量条件瞬间不满足也继续完成 5 次重发。
            for now in (1.1, 1.2, 1.3, 1.4):
                self.assertEqual(self._step(now, hp=20.0, mp=20.0), ["KeyQ"])
            self.assertEqual(self._step(1.5, hp=20.0, mp=20.0), [])


if __name__ == "__main__":
    unittest.main()
