"""Range-mode yellow dot fallback when nav template matching fails."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-mm-test-"))
sys.path.insert(0, str(ROOT / "webui"))

from vision import minimap  # noqa: E402


class MinimapDotFallbackTest(unittest.TestCase):
    def setUp(self):
        minimap._last_direct_dot = None
        self.old_frame_source = minimap._frame_source[0]
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)
        # 玩家黄点面积最大；另一个小黄标记不应被误选。
        cv2.circle(self.frame, (50, 60), 4, (0, 230, 250), -1)
        cv2.circle(self.frame, (140, 30), 2, (0, 230, 250), -1)
        minimap.set_frame_source(lambda: self.frame)

    def tearDown(self):
        minimap.set_frame_source(self.old_frame_source)
        minimap._last_direct_dot = None

    def test_direct_dot_is_used_when_nav_match_fails(self):
        nav = {"dot": None, "hud": [0, 0, 200, 100], "px": None,
               "view": [0.1, 0.2, 0.9, 0.8]}
        resolved = minimap._resolve_nav(nav)
        self.assertIsNotNone(resolved["dot"])
        self.assertAlmostEqual(resolved["dot"][0], 0.25, delta=0.03)
        self.assertAlmostEqual(resolved["dot"][1], 0.60, delta=0.03)
        self.assertAlmostEqual(resolved["px"][0], 50, delta=2)
        self.assertAlmostEqual(resolved["px"][1], 60, delta=2)
        self.assertEqual(resolved["view"], [0.1, 0.2, 0.9, 0.8])

    def test_nav_dot_still_has_priority(self):
        nav = {"dot": [0.1, 0.2], "hud": [0, 0, 200, 100],
               "px": [20, 20], "view": [0, 0, 1, 1]}
        self.assertIs(minimap._resolve_nav(nav), nav)

    def test_failed_detection_clears_previous_dot_immediately(self):
        old_state = dict(minimap.mm_state)
        try:
            self.assertTrue(minimap._publish_detection({
                "dot": [0.8, 0.5], "px": [160, 50],
                "hud": [0, 0, 200, 100], "view": [0.1, 0.2, 0.9, 0.8],
            }))
            self.assertEqual(minimap.mm_state["dot"], [0.8, 0.5])
            self.assertGreater(minimap.mm_state["ts"], 0.0)

            self.assertFalse(minimap._publish_detection({
                "dot": None, "hud": [0, 0, 200, 100],
                "px": None, "view": None,
            }))
            self.assertIsNone(minimap.mm_state["dot"])
            self.assertIsNone(minimap.mm_state["px"])
            self.assertEqual(minimap.mm_state["ts"], 0.0)
        finally:
            with minimap.mm_lock:
                minimap.mm_state.clear()
                minimap.mm_state.update(old_state)

    def test_empty_hud_crop_returns_no_pixel_instead_of_raising(self):
        from navui import debugger as navdebug
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        st = {"mini": {"ok": True, "hud": [200, 200, 300, 300],
                       "dot": [0.5, 0.5]}}
        self.assertIsNone(navdebug._mini_dot_px(frame, st))


if __name__ == "__main__":
    unittest.main()
