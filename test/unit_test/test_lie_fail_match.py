# -*- coding: utf-8 -*-
"""测谎失败画面匹配：光标和模拟器叠加层不应影响识别。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault(
    "MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="maplestoryfarm-lie-match-")
)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


class LieFailMatchTest(unittest.TestCase):
    def setUp(self):
        self.tpl = np.full((600, 1000, 3), (18, 18, 18), dtype=np.uint8)
        cv2.rectangle(self.tpl, (350, 200), (650, 400),
                      (45, 35, 25), thickness=-1)
        cv2.rectangle(self.tpl, (380, 230), (620, 370),
                      (60, 90, 120), thickness=2)
        # 模板里也有一枚亮色光标；它会在加载时被动态排除。
        cv2.circle(self.tpl, (120, 100), 12, (255, 255, 255), -1)

    def _match(self, frame):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "die_failed.png"
            bgra = cv2.cvtColor(self.tpl, cv2.COLOR_BGR2BGRA)
            self.assertTrue(cv2.imwrite(str(path), bgra))
            with (
                patch.object(lie, "FAIL_TEMPLATE", path),
                patch.object(lie, "_fail_tpl_cache", None),
            ):
                return lie._match_fail_screen_frame(frame)

    def test_moving_cursor_and_simulator_overlay_are_ignored(self):
        for cursor in ((850, 500), (280, 470)):
            frame = self.tpl.copy()
            cv2.circle(frame, cursor, 12, (255, 255, 255), -1)
            cv2.line(frame, (500, 180), (500, 220), (0, 0, 255), 3)
            cv2.putText(frame, "493/640", (20, 580),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            score = self._match(frame)
            self.assertIsNotNone(score)
            self.assertGreaterEqual(score, lie.FAIL_MATCH_THRESH)

    def test_unrelated_dark_frame_is_not_failed_scene(self):
        frame = np.zeros_like(self.tpl)
        cv2.circle(frame, (500, 300), 120, (255, 255, 255), -1)
        self.assertIsNone(self._match(frame))


if __name__ == "__main__":
    unittest.main()
