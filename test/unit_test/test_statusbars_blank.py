# -*- coding: utf-8 -*-
"""选角等无血条画面不能被当成三条约 0% 的有效读数。"""
import copy
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
_TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-bars-blank-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

import cv2  # noqa: E402

from vision import statusbars  # noqa: E402


class _FakeWorker:
    def __init__(self, *values):
        self._values = list(values)
        self.stopping = SimpleNamespace(
            is_set=lambda: self._values.pop(0) if self._values else True)


class StatusBarsBlankTest(unittest.TestCase):
    def setUp(self):
        self._state = copy.deepcopy(statusbars.bar_state)
        self._worker = statusbars._worker
        with statusbars.bar_lock:
            statusbars.bar_state["enabled"] = True
            statusbars.bar_state["values"] = {"hp": 80.0, "mp": 70.0, "exp": 10.0}
            statusbars.bar_state["valid"] = {"hp": True, "mp": True, "exp": True}
            statusbars.bar_state["valid_at"] = {
                kind: time.time() for kind in statusbars.BAR_KINDS}

    def tearDown(self):
        statusbars._worker = self._worker
        with statusbars.bar_lock:
            statusbars.bar_state.clear()
            statusbars.bar_state.update(self._state)

    def test_character_select_frame_is_not_a_valid_bar_reading(self):
        frame = cv2.imread(
            str(ROOT / "test" / "unit_test" / "assets" / "char_select_no_hp.png"),
            cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        cfg = statusbars.bar_snapshot()
        h, w = frame.shape[:2]
        limits = {kind: statusbars._bar_x_limits(kind, cfg, w, h)
                  for kind in statusbars.BAR_KINDS}
        raw = {kind: statusbars.measure_bar(
            frame, cfg[kind], cfg[kind].get("hue"), limits.get(kind))
               for kind in statusbars.BAR_KINDS}
        self.assertTrue(statusbars.bars_valid(frame, cfg)[0])
        self.assertTrue(all(value == 0.0 for value in raw.values()))

        statusbars._worker = _FakeWorker(False, True)
        with (
            patch.object(statusbars.screen.grabber, "window_found", True),
            patch.object(statusbars.screen.grabber, "snapshot", return_value=frame),
            patch.object(statusbars, "maybe_autolocate", return_value=False),
            patch.object(statusbars.time, "sleep"),
            patch.object(statusbars.explog, "exp_record"),
        ):
            statusbars.bars_loop()

        with statusbars.bar_lock:
            valid = dict(statusbars.bar_state["valid"])
            valid_at = dict(statusbars.bar_state["valid_at"])
        self.assertFalse(valid["hp"])
        self.assertFalse(valid["mp"])
        self.assertFalse(valid["exp"])
        self.assertEqual(valid_at["hp"], 0.0)
        self.assertFalse(statusbars.hp_active())


if __name__ == "__main__":
    unittest.main()
