"""HUD box refinement: radial white-line scan and texture-border fallback."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
os.environ.setdefault("MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-hud-box-test-"))
sys.path.insert(0, str(ROOT))

from nav.minilocator import (  # noqa: E402
    HUD_REF_SIZE, MinimapLocator, hud_automatic_seed_box,
    hud_automatic_seed_point, hud_seed_box_from_point, refine_hud_box,
    refine_hud_content_box,
)
from nav.minidata import _bbox_from_coord  # noqa: E402


HUD_REGRESSION_SHOTS = (
    "hud_box_regression_clipboard.png",
    "hud_box_regression_screenshot.png",
)


class HudBoxRefineTest(unittest.TestCase):
    def test_minimap_canvas_bbox_is_included_in_world_mapping(self):
        coord = {
            "world_to_minimap":
                "minimap_px = ((world + (1414.0, -949.0)) / 16.0)"
                " * (1.0, 1.0) - (3.0, 10.0)",
        }
        self.assertEqual(_bbox_from_coord(coord), (3.0, 10.0))

        locator = MinimapLocator.__new__(MinimapLocator)
        locator.scale = 16.0
        locator.cx, locator.cy = 1414.0, -949.0
        locator.bbox_x, locator.bbox_y = 3.0, 10.0
        locator.meta_sx = locator.meta_sy = 1.0
        locator._bias = (0.0, 0.0)
        wx, wy = locator.canvas_to_world(219.5, 37.4)
        self.assertAlmostEqual(wx, 2146.0, places=1)
        self.assertAlmostEqual(wy, 1707.4, places=1)
        px, py = locator.world_to_canvas(wx, wy)
        self.assertAlmostEqual(px, 219.5, places=1)
        self.assertAlmostEqual(py, 37.4, places=1)

    def test_real_1366x768_frames_need_no_point_selection(self):
        cases = (
            ("hud_box_golden_island.png", [6, 69, 225, 147]),
            ("hud_box_river_frame.png", [6, 72, 225, 143]),
            ("hud_box_blackforest_frame.jpg", [6, 72, 136, 186]),
        )
        for filename, expected in cases:
            with self.subTest(filename=filename):
                frame = cv2.imread(str(ASSETS / filename))
                self.assertIsNotNone(frame, filename)
                point = hud_automatic_seed_point(frame)
                self.assertEqual(point, [100, 110])
                box = refine_hud_content_box(
                    frame, hud_automatic_seed_box(frame))
                self.assertEqual(box, expected)

    def test_point_expands_to_outer_white_border_not_internal_line(self):
        frame = np.full((300, 360, 3), 40, np.uint8)
        x0, y0, x1, y1 = 50, 70, 238, 206
        frame[y0:y1, x0:x1] = np.random.default_rng(7).integers(
            30, 160, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
        white = (255, 255, 255)
        frame[y0 - 2:y0 + 2, x0 - 2:x1 + 2] = white
        frame[y1:y1 + 2, x0 - 2:x1 + 2] = white
        frame[y0 - 2:y1 + 2, x0 - 2:x0 + 2] = white
        frame[y0 - 2:y1 + 2, x1:x1 + 2] = white
        frame[160:162, x0:x1] = white
        box = refine_hud_box(frame, hud_seed_box_from_point((154, 145), frame))
        self.assertIsNotNone(box)
        self.assertLessEqual(box[0], 52)
        self.assertGreaterEqual(box[2], 238)
        self.assertLessEqual(box[1], 72)
        self.assertGreater(box[3], 162)

    def test_skips_white_header_and_finds_texture_content_edges(self):
        frame = np.full((300, 400, 3), 40, np.uint8)
        frame[51:56, 50:309] = 255
        frame[66:134, 53:307] = np.random.default_rng(9).integers(
            20, 180, (68, 254, 3), dtype=np.uint8)
        box = refine_hud_box(
            frame, [50, 50, 309, 135], (254, 69),
            scan_x=HUD_REF_SIZE[0] + 32,
            scan_y=HUD_REF_SIZE[1] + 32)
        self.assertIsNotNone(box)
        self.assertLessEqual(abs(box[0] - 53), 1, box)
        self.assertLessEqual(abs(box[1] - 65), 1, box)
        self.assertLessEqual(abs(box[2] - 307), 1, box)
        self.assertLessEqual(abs(box[3] - 134), 1, box)

    def test_real_screenshots_keep_full_minimap_with_green_overlay(self):
        for filename in HUD_REGRESSION_SHOTS:
            frame = cv2.imread(str(ASSETS / filename))
            self.assertIsNotNone(frame, filename)
            for point in ((100, 100), (120, 70), (180, 105),
                          (200, 120), (250, 100), (250, 120)):
                with self.subTest(filename=filename, point=point):
                    box = refine_hud_box(
                        frame,
                        hud_seed_box_from_point(point, frame),
                        scan_x=HUD_REF_SIZE[0] + 32,
                        scan_y=HUD_REF_SIZE[1] + 32,
                    )
                    self.assertEqual(box, [54, 46, 308, 145])
                    self.assertEqual(
                        refine_hud_box(
                            frame,
                            box,
                            scan_x=HUD_REF_SIZE[0] + 32,
                            scan_y=HUD_REF_SIZE[1] + 32,
                        ),
                        box,
                    )

    def test_real_screenshots_align_to_actual_minimap_canvas(self):
        for filename in HUD_REGRESSION_SHOTS:
            frame = cv2.imread(str(ASSETS / filename))
            self.assertIsNotNone(frame, filename)
            outer = refine_hud_box(
                frame,
                hud_seed_box_from_point((100, 100), frame),
                scan_x=HUD_REF_SIZE[0] + 32,
                scan_y=HUD_REF_SIZE[1] + 32,
            )
            self.assertEqual(outer, [54, 46, 308, 145])

            expected = frame[56:144, 57:302]
            locator = MinimapLocator.__new__(MinimapLocator)
            locator.canvas = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY)
            locator.ch, locator.cw = locator.canvas.shape[:2]
            locator.ref_cw, locator.ref_ch = HUD_REF_SIZE
            locator._manual_box = outer
            locator._refined_box = outer
            locator._hud_patch_offset = None
            locator._canvas_b = None
            locator._last_win = None

            with self.subTest(filename=filename):
                crop, box, _, _ = locator._hud_crop(frame, normalize=True)
                self.assertEqual(box, [57, 56, 302, 144])
                self.assertEqual(crop.shape, (88, 245, 3))
                self.assertTrue(np.array_equal(crop, expected))
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                conf, win = locator._match_window(gray)
                self.assertGreaterEqual(conf, 0.7)
                self.assertEqual(win, (0.0, 0.0))



    def test_locate_keeps_full_hud_when_match_canvas_is_inset(self):
        frame = np.full((300, 320, 3), 35, np.uint8)
        full_box = [6, 72, 246, 151]
        match_box = [9, 81, 244, 149]
        frame[72:151, 6:246] = np.random.default_rng(11).integers(
            20, 180, (79, 240, 3), dtype=np.uint8)
        frame[93:99, 18:24] = (60, 230, 255)

        locator = MinimapLocator.__new__(MinimapLocator)
        locator.canvas = cv2.cvtColor(
            frame[81:149, 9:244].copy(), cv2.COLOR_BGR2GRAY)
        locator.ch, locator.cw = locator.canvas.shape[:2]
        locator.ref_cw, locator.ref_ch = HUD_REF_SIZE
        locator._manual_box = list(full_box)
        locator._refined_box = list(full_box)
        locator._hud_patch_offset = None
        locator._canvas_b = None
        locator._last_win = None
        locator._prev_dot = None
        locator._last_dot_seen = 0.0
        locator.dot_thr = (230, 200, 110, 6)
        locator.scale = 1.0
        locator.cx = locator.cy = 0.0
        locator._bias = (0.0, 0.0)
        locator.player_frac = (0.5, 0.5)
        locator.last = {}

        out = locator.locate(frame)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["hud"], full_box)
        self.assertEqual(out["match_hud"], match_box)

    def test_blackforest_frame_uses_inner_edge_of_white_border(self):
        frame = cv2.imread(str(ASSETS / "hud_box_blackforest_frame.jpg"))
        self.assertIsNotNone(frame, "hud_box_blackforest_frame.jpg")
        box = refine_hud_box(
            frame, hud_seed_box_from_point((68, 111), frame))
        self.assertEqual(box, [6, 72, 136, 186])
        self.assertEqual(refine_hud_box(frame, box), box)



    def test_river_frame_ignores_title_bar_white_frame(self):
        frame = cv2.imread(str(ASSETS / "hud_box_river_frame.png"))
        self.assertIsNotNone(frame, "hud_box_river_frame.png")
        box = refine_hud_box(
            frame, hud_seed_box_from_point((125, 100), frame))
        self.assertEqual(box, [6, 72, 225, 143])
        self.assertEqual(refine_hud_box(frame, box), box)

    def test_golden_island_uses_white_border_inner_edge_with_red_annotation(self):
        frame = cv2.imread(str(ASSETS / "hud_box_golden_island.png"))
        self.assertIsNotNone(frame, "hud_box_golden_island.png")
        box = refine_hud_content_box(
            frame, hud_seed_box_from_point((100, 110), frame))
        self.assertEqual(box, [6, 69, 225, 147])
        self.assertEqual(refine_hud_content_box(frame, box), box)

    def test_swamp_red_frame_includes_top_and_bottom_black_bands(self):
        frame = cv2.imread(str(ASSETS / "hud_box_swamp_red.png"))
        self.assertIsNotNone(frame, "hud_box_swamp_red.png")
        box = refine_hud_content_box(
            frame, hud_seed_box_from_point((140, 120), frame))
        # The white frame's inner edge includes the dark bands above and
        # below the map viewport. The old result [38, 92, 244, 153] cropped
        # those bands away, which broke map identification.
        self.assertEqual(box, [38, 81, 244, 168])
        self.assertEqual(refine_hud_content_box(frame, box), box)

    def test_river_frame_recovers_from_wrong_title_bar_box(self):
        frame = cv2.imread(str(ASSETS / "hud_box_river_frame.png"))
        self.assertIsNotNone(frame, "hud_box_river_frame.png")
        self.assertEqual(
            refine_hud_box(frame, [2, 19, 229, 143]),
            [6, 72, 225, 143])



    def test_golden_island_verify_matches_hand_marked_region(self):
        frame = cv2.imread(str(ASSETS / "hud_box_golden_island_verify.png"))
        self.assertIsNotNone(frame, "hud_box_golden_island_verify.png")
        for point in ((100, 100), (100, 110), (120, 110), (140, 120)):
            with self.subTest(point=point):
                box = refine_hud_content_box(
                    frame, hud_seed_box_from_point(point, frame))
                # The hand-drawn red border covers x=3..215, y=68..158.
                # The white frame's inner edge is x=6..212, y=68..159.
                self.assertEqual(box, [6, 68, 212, 159])
        self.assertEqual(
            refine_hud_content_box(frame, [6, 68, 212, 159]),
            [6, 68, 212, 159])


if __name__ == "__main__":
    unittest.main()
