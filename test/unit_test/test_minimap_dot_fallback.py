"""Range-mode yellow dot fallback when nav template matching fails."""
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-mm-test-"))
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

    def test_template_dot_is_normalized_to_full_hud_not_the_inset_match_box(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        full_hud = [10, 20, 110, 70]
        match_hud = [14, 24, 104, 64]

        class Locator:
            @staticmethod
            def _target_size(_crop):
                return 90, 40

        dot, px = minimap._locator_dot(
            frame, Locator(),
            {"hud": full_hud, "match_hud": match_hud, "dot": [45, 20]},
        )
        self.assertEqual(px, [59.0, 44.0])
        self.assertAlmostEqual(dot[0], 49 / 100, places=6)
        self.assertAlmostEqual(dot[1], 24 / 50, places=6)

    def test_direct_dot_estimates_view_when_template_match_fails(self):
        class Locator:
            cw = 200
            ch = 100
            player_frac = (0.5, 0.5)
            _last_win = None

            @staticmethod
            def _target_size(_crop):
                return 200, 100

            @staticmethod
            def canvas_to_world(px, py):
                return px * 10.0, py * 10.0

            @staticmethod
            def world_to_canvas(wx, wy):
                return wx / 10.0, wy / 10.0

        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        view = minimap._fallback_view_from_direct_dot(
            frame, Locator(),
            {"match_hud": [20, 30, 220, 130], "hud": [20, 30, 220, 130]},
            [120, 80],
        )
        self.assertIsNotNone(view)
        expected = [0.25, 0.35, 0.35, 0.45]
        for actual, wanted in zip(view, expected):
            self.assertAlmostEqual(actual, wanted, places=6)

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

    def test_purple_circle_uses_current_frame_and_does_not_mutate_detector(self):
        from navui import debugger as navdebug

        hud = np.zeros((40, 40, 3), dtype=np.uint8)
        cv2.circle(hud, (20, 20), 4, (0, 225, 240), -1)
        mini = types.SimpleNamespace(
            dot_thr=(230, 200, 110, 6),
            _prev_dot=(5.0, 5.0),
            _hud_crop=lambda frame, normalize=True: (
                hud, [100, 100, 140, 140], 1.0, 1.0),
        )
        dbg = types.SimpleNamespace(nav=types.SimpleNamespace(mini=mini))
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        stale_st = {"mini": {"ok": True, "dot": [5.0, 5.0]}}
        with patch.object(navdebug, "dbg", dbg):
            pos = navdebug._detect_mini_dot_px(frame, stale_st)
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 120.0, delta=1.5)
        self.assertAlmostEqual(pos[1], 120.0, delta=1.5)
        self.assertEqual(mini._prev_dot, (5.0, 5.0))

    def test_display_detector_escapes_weak_yellow_decoration(self):
        from navui import debugger as navdebug

        hud = np.zeros((100, 100, 3), dtype=np.uint8)
        # 旧位置附近是一个很小的地图黄色装饰；右侧才是完整玩家黄点。
        cv2.circle(hud, (20, 50), 1, (0, 230, 250), -1)
        cv2.circle(hud, (30, 50), 2, (0, 230, 250), -1)
        mini = types.SimpleNamespace(dot_thr=(230, 200, 110, 6))
        dbg = types.SimpleNamespace(nav=types.SimpleNamespace(mini=mini))
        st = {"mini": {"dot": [0.2, 0.5]}}
        with patch.object(navdebug, "dbg", dbg):
            pos = navdebug._detect_mini_dot_px(
                hud, st, hud_box=(hud, [0, 0, 100, 100]))
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 30.0, delta=1.0)

    def test_display_detector_converts_normalized_prior_to_hud_pixels(self):
        from navui import debugger as navdebug

        hud = np.zeros((100, 100, 3), dtype=np.uint8)
        # 远处一块更大的米黄色地图纹理，不应压过旧点附近的玩家黄点。
        cv2.circle(hud, (20, 50), 8, (90, 170, 220), -1)
        cv2.circle(hud, (80, 50), 2, (0, 230, 250), -1)
        mini = types.SimpleNamespace(dot_thr=(230, 200, 110, 6))
        dbg = types.SimpleNamespace(nav=types.SimpleNamespace(mini=mini))
        st = {"mini": {"dot": [0.8, 0.5]}}
        with patch.object(navdebug, "dbg", dbg):
            pos = navdebug._detect_mini_dot_px(
                hud, st, hud_box=(hud, [0, 0, 100, 100]))
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 80.0, delta=1.0)

    def test_display_detector_does_not_merge_dot_with_adjacent_terrain(self):
        from navui import debugger as navdebug

        hud = np.zeros((100, 100, 3), dtype=np.uint8)
        # 米黄色石块贴着黄点，宽松阈值会把两者连成一个块并把质心拉向左上。
        cv2.circle(hud, (27, 50), 8, (90, 160, 210), -1)
        cv2.circle(hud, (36, 50), 2, (0, 230, 250), -1)
        mini = types.SimpleNamespace(dot_thr=(230, 200, 110, 6))
        dbg = types.SimpleNamespace(nav=types.SimpleNamespace(mini=mini))
        with patch.object(navdebug, "dbg", dbg):
            pos = navdebug._detect_mini_dot_px(
                hud, {"mini": {"dot": [0.36, 0.5]}},
                hud_box=(hud, [0, 0, 100, 100]))
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 36.0, delta=1.0)
        self.assertAlmostEqual(pos[1], 50.0, delta=1.0)

    def test_navigation_detector_escapes_weak_yellow_decoration(self):
        from nav.minilocator import MinimapLocator

        locator = MinimapLocator.__new__(MinimapLocator)
        locator.dot_thr = (230, 200, 110, 6)
        locator._prev_dot = (20.0, 50.0)
        locator._last_dot_seen = time.perf_counter()
        hud = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(hud, (20, 50), 2, (0, 230, 250), -1)
        cv2.circle(hud, (30, 50), 3, (0, 230, 250), -1)
        found = locator._player_dot(hud)
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found[0], 30.0, delta=1.0)

    def test_view_projection_prefers_measured_camera_over_smooth_view(self):
        from navui import debugger as navdebug

        class Mini:
            last = {}

            @staticmethod
            def world_to_canvas(wx, wy):
                return wx / 2.0, wy / 2.0

            @staticmethod
            def _target_size(crop):
                return crop.shape[1], crop.shape[0]

        nav = types.SimpleNamespace(mini=Mini())
        dbg = types.SimpleNamespace(
            nav=nav,
            info={"cam_M": [[1.0, 0.0, 200.0], [0.0, 1.0, 0.0]]},
            _last_st={"view_M": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        mini = {"match_hud": [0, 0, 200, 100], "win": [0, 0]}
        with patch.object(navdebug, "dbg", dbg):
            view = navdebug._mini_view_norm(frame, mini=mini)
        self.assertIsNotNone(view)
        self.assertAlmostEqual(view[0], 0.5, delta=0.02)
        self.assertAlmostEqual(view[2], 1.0, delta=0.02)

    def test_display_view_holds_small_static_jitter(self):
        from navui import debugger as navdebug

        previous = [0.0325, 0.1439, 0.0950, 0.2064]
        jittered = [0.0326, 0.1438, 0.0951, 0.2063]
        self.assertEqual(
            navdebug._stabilize_mini_view(previous, jittered), previous)

    def test_display_view_smooths_slow_motion_and_snaps_large_motion(self):
        from navui import debugger as navdebug

        previous = [0.0325, 0.1439, 0.0950, 0.2064]
        moved = [0.0330, 0.1444, 0.0955, 0.2069]
        smoothed = navdebug._stabilize_mini_view(previous, moved)
        self.assertGreater(smoothed[0], previous[0])
        self.assertLess(smoothed[0], moved[0])

        jumped = [0.0525, 0.1639, 0.1150, 0.2264]
        self.assertEqual(navdebug._stabilize_mini_view(previous, jumped), jumped)

    def test_full_view_projection_does_not_clip_at_minimap_edge(self):
        from navui import debugger as navdebug

        class Mini:
            last = {}

            @staticmethod
            def world_to_canvas(wx, wy):
                return wx / 2.0, wy / 2.0

            @staticmethod
            def _target_size(crop):
                return crop.shape[1], crop.shape[0]

        nav = types.SimpleNamespace(mini=Mini())
        dbg = types.SimpleNamespace(
            nav=nav,
            info={"cam_M": [[1.0, 0.0, -100.0], [0.0, 1.0, 0.0]]},
            _last_st={},
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        mini = {"match_hud": [0, 0, 200, 100], "win": [0, 0]}
        with patch.object(navdebug, "dbg", dbg):
            clipped = navdebug._mini_view_norm(frame, mini=mini, clip=True)
            full = navdebug._mini_view_norm(frame, mini=mini, clip=False)
        self.assertAlmostEqual(clipped[0], 0.0, delta=0.02)
        self.assertAlmostEqual(full[0], -0.25, delta=0.02)
        self.assertAlmostEqual(full[2], 0.25, delta=0.02)

    def test_legacy_navdbg_state_still_supplies_mm_info(self):
        from navui import feature as navfeature

        old_state = dict(minimap.mm_state)
        minimap.reset_profile_state()
        dbg = types.SimpleNamespace(
            lock=threading.Lock(),
            _last_st={"mini": {"ok": True, "hud": [0, 0, 100, 100]}},
            info={"mini_dot_px": [50.0, 50.0]},
        )
        try:
            with patch.object(navfeature, "navdbg",
                              types.SimpleNamespace(dbg=dbg)):
                info = minimap.mm_info()
            self.assertTrue(info["ok"])
            self.assertAlmostEqual(info["u"], 0.5)
            self.assertAlmostEqual(info["v"], 0.5)
        finally:
            minimap.reset_profile_state()
            with minimap.mm_lock:
                minimap.mm_state.update(old_state)


if __name__ == "__main__":
    unittest.main()
