# -*- coding: utf-8 -*-
"""范围挂机定时回点（ToGo）的配置与执行流程。"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-togo-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from bot import brain, config  # noqa: E402


class _Sender:
    def __init__(self):
        self.keys = []

    def __call__(self, key, down):
        self.keys.append((key, down))
        return True


class TogoTest(unittest.TestCase):
    def test_defaults_and_clamps(self):
        cfg = config.clamp_cfg({})
        self.assertFalse(cfg["togo_enabled"])
        self.assertEqual(cfg["togo_x"], 0.5)
        self.assertEqual(cfg["togo_interval"], 60)
        self.assertEqual(cfg["togo_stay"], 10)
        clamped = config.clamp_cfg({
            "togo_enabled": True,
            "togo_x": 2.0,
            "togo_interval": 9999,
            "togo_stay": -5,
        })
        self.assertTrue(clamped["togo_enabled"])
        self.assertEqual(clamped["togo_x"], 1.0)
        self.assertEqual(clamped["togo_interval"], 3600)
        self.assertEqual(clamped["togo_stay"], 0)

    def test_return_walk_and_stay_then_resume(self):
        bot = brain.Bot(lambda: {}, sender=_Sender())
        cfg = config.clamp_cfg({
            "bot_mode": "area",
            "togo_enabled": True,
            "togo_x": 0.5,
            "togo_interval": 60,
            "togo_stay": 10,
        })
        bot._reset_togo(cfg, now=1000.0)
        bot._togo_speed_u_s = 1.0
        dirs = []
        with patch.object(bot, "_set_dir", side_effect=dirs.append), \
             patch.object(bot, "_move_jump_step"), \
             patch.object(bot, "_set_status"):
            self.assertFalse(bot._togo_step(cfg, {"dot": [0.2, 0.5]}, 1054.1))
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.2, 0.5]}, 1054.2))
            self.assertEqual(bot._togo_phase, "return")
            self.assertEqual(dirs[-1], 1)
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.51, 0.5]}, 1054.3))
            self.assertEqual(bot._togo_phase, "stay")
            self.assertEqual(dirs[-1], 0)
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.51, 0.5]}, 1060.0))
            self.assertEqual(bot._togo_phase, "stay")
            self.assertFalse(bot._togo_step(cfg, {"dot": [0.51, 0.5]}, 1064.3))
            self.assertEqual(bot._togo_phase, "")
            self.assertEqual(bot._togo_next_at, 1120.0)

    def test_fixed_schedule_does_not_accumulate_drift(self):
        bot = brain.Bot(lambda: {}, sender=_Sender())
        cfg = config.clamp_cfg({
            "bot_mode": "area",
            "togo_enabled": True,
            "togo_x": 0.5,
            "togo_interval": 60,
            "togo_stay": 10,
        })
        bot._reset_togo(cfg, now=1000.0)
        bot._togo_speed_u_s = 1.0
        with patch.object(bot, "_set_dir"), \
             patch.object(bot, "_move_jump_step"), \
             patch.object(bot, "_set_status"):
            # 第一次提前出发晚了 0.05 秒，Buff 时刻与下一轮起点都不漂。
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.2, 0.5]}, 1054.25))
            self.assertEqual(bot._togo_next_at, 1060.0)
            # 这趟直到 1060.1 才到达并停留 10 秒，下一轮 Buff 仍固定在 1120 秒。
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.5, 0.5]}, 1060.1))
            self.assertFalse(bot._togo_step(cfg, {"dot": [0.5, 0.5]}, 1070.1))
            self.assertEqual(bot._togo_next_at, 1120.0)
            self.assertTrue(bot._togo_step(cfg, {"dot": [0.2, 0.5]}, 1114.5))
            self.assertEqual(bot._togo_next_at, 1120.0)

    def test_reset_time_sets_new_cycle_anchor(self):
        bot = brain.Bot(lambda: {}, sender=_Sender())
        cfg = config.clamp_cfg({
            "bot_mode": "area",
            "togo_enabled": True,
            "togo_interval": 60,
            "togo_stay": 10,
        })
        bot.update_cfg(cfg, save=False)
        bot.reset_togo_time(now=1000.0)
        self.assertEqual(bot._togo_anchor_at, 1000.0)
        self.assertEqual(bot._togo_next_at, 1060.0)


if __name__ == "__main__":
    unittest.main()
