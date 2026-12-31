# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from bot import config  # noqa: E402
from runtime.ability_probe import AbilityPanelProbe  # noqa: E402
from vision import ability_panel  # noqa: E402


FIXTURE = (ROOT / "test" / "unit_test" / "assets" / "ability_panel"
           / "stats_100.png")


def _scene_with_panel(x, y):
    frame = np.full((768, 1366, 3), 190, np.uint8)
    panel = cv2.imread(str(FIXTURE))
    frame[y:y + panel.shape[0], x:x + panel.shape[1]] = panel
    return frame


class AbilityPanelTest(unittest.TestCase):
    def test_reads_100_percent_at_different_positions(self):
        for x, y in ((860, 390), (120, 90), (1050, 500)):
            with self.subTest(x=x, y=y):
                result = ability_panel.read_ability_panel(
                    _scene_with_panel(x, y))
                self.assertTrue(result["found"])
                self.assertEqual(result["move_speed"], 100)
                self.assertEqual(result["jump_power"], 100)
                self.assertTrue(result["move_speed_percent"])
                self.assertTrue(result["jump_power_percent"])

    def test_default_shortcut_is_s(self):
        self.assertEqual(config.DEFAULTS["ability_key"], "KeyS")
        self.assertIn("KeyS", config.ENUMS["ability_key"])
        self.assertEqual(config.clamp_cfg({})["ability_key"], "KeyS")


class FakeProbe:
    def __init__(self, states):
        self.states = list(states)
        self.clock = 0.0
        self.seq = 0

    def waiter(self, after, timeout):
        if self.seq >= len(self.states):
            return None
        self.seq += 1
        return self.seq, self.states[self.seq - 1]

    def time(self):
        return self.clock


def _observed(open_panel, readable=True):
    return {"found": open_panel,
            "move_speed": 100 if open_panel and readable else None,
            "jump_power": 100 if open_panel and readable else None,
            "move_speed_percent": bool(open_panel and readable),
            "jump_power_percent": bool(open_panel and readable),
            "confidence": 0.97,
            "box": [1, 2, 3, 4]}


class AbilityProbeTest(unittest.TestCase):
    def test_open_read_close_is_confirmed(self):
        fake = FakeProbe([False, False, False, True, False, False])
        opened = []

        def tap(key):
            opened.append(key)
            return True

        probe = AbilityPanelProbe(
            fake.waiter, lambda: True,
            reader=lambda frame: _observed(frame), clock=fake.time)
        probe.begin()
        results = [probe.step(tap, "KeyS") for _ in range(6)]
        self.assertEqual(opened, ["KeyS", "KeyS"])
        self.assertEqual(results[-1]["state"], "done")
        self.assertEqual(results[-1]["metrics"]["move_speed"], 100)
        self.assertEqual(results[-1]["metrics"]["jump_power"], 100)

    def test_preopened_panel_is_closed_before_own_cycle(self):
        # Pre-opened -> close -> closed confirm x2 -> open press -> open/read
        # -> close -> closed confirm x2.
        fake = FakeProbe([True, False, False, False, True, False, False])
        taps = []

        def tap(key):
            taps.append(key)
            return True

        probe = AbilityPanelProbe(
            fake.waiter, lambda: True,
            reader=lambda frame: _observed(frame), clock=fake.time)
        probe.begin()
        results = [probe.step(tap, "KeyS") for _ in range(7)]
        self.assertEqual(len(taps), 3)
        self.assertEqual(results[-1]["state"], "done")

    def test_never_completes_before_close_confirmation(self):
        fake = FakeProbe([False, False, False, True, False])
        probe = AbilityPanelProbe(
            fake.waiter, lambda: True,
            reader=lambda frame: _observed(frame), clock=fake.time)
        probe.begin()
        results = [probe.step(lambda key: True, "KeyS")
                   for _ in range(5)]
        self.assertNotEqual(results[-1]["state"], "done")


if __name__ == "__main__":
    unittest.main()
