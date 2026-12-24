import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from nav.locator import (  # noqa: E402
    DEFAULT_PATCH_COUNT,
    PATCH_COUNTS,
    Locator,
    load_fullmap,
    normalize_patch_count,
)
from nav.overlay import COLOR_LADDER, COLOR_ROPE, Overlay  # noqa: E402
from nav.navgraph import NavGraph  # noqa: E402
from nav.pipeline import CLAMP_APPLY_MAX, NavPipeline  # noqa: E402
from navui import debugger as navdebug  # noqa: E402
from navui.debugger import NavDebugger  # noqa: E402


def make_texture(height=1200, width=1800):
    rng = np.random.default_rng(20261218)
    gray = rng.integers(20, 235, (height, width), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def make_locator(panorama, minx=0.0, miny=0.0):
    locator = Locator.__new__(Locator)
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    locator.pano = gray
    locator.valid = np.full(gray.shape, 255, dtype=np.uint8)
    locator.pano_edge = cv2.Canny(gray, 50, 130)
    locator.minx = float(minx)
    locator.miny = float(miny)
    locator.M = None
    locator.patch_count = DEFAULT_PATCH_COUNT
    locator.frames = 0
    locator.last_conf = 0.0
    locator.last_ms = 0.0
    return locator


def hint_for(tx, ty, dx=12.0, dy=-9.0):
    return {
        "ok": True,
        "camera_M": [[1.0, 0.0, tx + dx], [0.0, 1.0, ty + dy]],
    }


class PanoramaLocatorTests(unittest.TestCase):
    def test_precision_setting_uses_requested_number_of_regions(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama)

        for count in PATCH_COUNTS:
            locator.patch_count = count
            result = locator.locate(frame, hint=hint_for(250, 180))
            self.assertTrue(result["ok"], (count, result))
            self.assertEqual(result["patches"], count)
            self.assertEqual(result["matches"], count)
            self.assertEqual(result["required"], max(2, (count + 1) // 2))

    def test_locator_reports_selected_regions_and_consensus(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama)
        locator.patch_count = 8

        result = locator.locate(frame, hint=hint_for(250, 180))
        boxes = result["patch_boxes"]

        self.assertTrue(result["ok"])
        self.assertEqual(len(boxes), 8)
        self.assertEqual(sum(1 for box in boxes if box["used"]),
                         result["matches"])
        self.assertTrue(all(len(box["rect"]) == 4 for box in boxes))

    def test_selected_regions_are_drawn_on_preview(self):
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        cam = {"patch_boxes": [
            {"id": 1, "rect": [10, 10, 40, 30],
             "conf": 0.91, "used": True},
            {"id": 2, "rect": [80, 20, 30, 25],
             "conf": 0.4, "used": False},
        ]}
        out = navdebug._draw_patch_boxes(frame.copy(), cam)
        self.assertGreater(np.count_nonzero(out), 0)

    def test_rope_is_line_and_ladder_is_rectangle(self):
        class LocatorStub:
            M = np.eye(3)

            def view_rect(self, w, h):
                return (0, 0, w, h)

            def to_screen(self, wx, wy):
                return (float(wx), float(wy))

        geo = {
            "foothold": [],
            "rope": [{"x": 50, "y1": 10, "y2": 100, "pad": 7}],
            "ladder": [{"x": 100, "y1": 20, "y2": 80, "pad": 14}],
        }
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        out = Overlay(LocatorStub()).draw(frame, geo=geo, alpha=1.0)

        np.testing.assert_array_equal(out[50, 50], COLOR_ROPE)
        np.testing.assert_array_equal(out[50, 114], COLOR_LADDER)
        np.testing.assert_array_equal(out[50, 100], np.zeros(3, np.uint8))

    def test_precision_values_are_normalized_to_supported_levels(self):
        self.assertEqual(normalize_patch_count(None), DEFAULT_PATCH_COUNT)
        self.assertEqual(normalize_patch_count(1), 4)
        self.assertEqual(normalize_patch_count(7), 6)
        self.assertEqual(normalize_patch_count(14), 12)
        self.assertEqual(normalize_patch_count(999), 16)

    def test_higher_precision_rejects_insufficient_consensus(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama)
        locator.patch_count = 8
        locator._patch_rects = lambda shape: [
            (273, 284, 342, 200),
            (765, 284, 341, 200),
        ]
        response = np.zeros((30, 30), dtype=np.float32)
        response[4, 4] = 0.95

        with patch("nav.locator.cv2.matchTemplate", return_value=response):
            result = locator.locate(frame, hint=hint_for(250, 180))

        self.assertFalse(result["ok"])

    def test_multiple_patches_recover_absolute_translation(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama, minx=-400.0, miny=-300.0)
        expected_tx, expected_ty = -150.0, -120.0

        result = locator.locate(frame, hint=hint_for(expected_tx, expected_ty))

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["mode"], "panorama")
        self.assertGreaterEqual(result["matches"], 2)
        self.assertAlmostEqual(result["M"][0][2], expected_tx, delta=0.5)
        self.assertAlmostEqual(result["M"][1][2], expected_ty, delta=0.5)

    def test_each_frame_is_absolute_and_does_not_accumulate_drift(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama, minx=-400.0, miny=-300.0)

        first = locator.locate(frame, hint=hint_for(-150, -120, dx=40, dy=30))
        second = locator.locate(frame, hint=hint_for(-150, -120, dx=-25, dy=18))

        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        self.assertAlmostEqual(first["M"][0][2], second["M"][0][2], delta=0.2)
        self.assertAlmostEqual(first["M"][1][2], second["M"][1][2], delta=0.2)

    def test_without_any_hint_locator_fails_closed(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        result = make_locator(panorama).locate(frame)

        self.assertFalse(result["ok"])
        self.assertEqual(result["mode"], "lost")
        self.assertIsNone(result["M"])

    def test_plain_frame_is_rejected(self):
        panorama = make_texture()
        frame = np.full((768, 1366, 3), 120, dtype=np.uint8)
        locator = make_locator(panorama)
        result = locator.locate(frame, hint=hint_for(100, 100))

        self.assertFalse(result["ok"])
        self.assertEqual(result["lost"], 1)

    def test_single_patch_can_fallback_only_with_high_confidence(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama)
        locator._patch_rects = lambda shape: [(273, 284, 342, 200)]

        accepted = locator.locate(frame, hint=hint_for(250, 180))
        self.assertTrue(accepted["ok"], accepted)
        self.assertEqual(accepted["matches"], 1)

        weak = np.zeros((24, 24), dtype=np.float32)
        weak[10, 10] = 0.55
        with patch("nav.locator.cv2.matchTemplate", return_value=weak):
            rejected = locator.locate(frame, hint=hint_for(250, 180))
        self.assertFalse(rejected["ok"])

    def test_disagreeing_patches_are_not_accepted_as_single_fallback(self):
        panorama = make_texture()
        frame = panorama[180:948, 250:1616]
        locator = make_locator(panorama)
        locator._patch_rects = lambda shape: [
            (273, 284, 342, 200),
            (765, 284, 341, 200),
        ]
        responses = []
        for loc in ((2, 2), (24, 24)):
            response = np.zeros((30, 30), dtype=np.float32)
            response[loc[1], loc[0]] = 0.95
            responses.append(response)

        with patch("nav.locator.cv2.matchTemplate", side_effect=responses):
            result = locator.locate(frame, hint=hint_for(250, 180))

        self.assertFalse(result["ok"])


class MapResourceTests(unittest.TestCase):
    def test_fullmap_alpha_is_composited_with_white(self):
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[:, :, :3] = 90
        rgba[10:50, 10:50, 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(cv2.imwrite(str(path / "fullmap.png"), rgba))
            pano, valid = load_fullmap(path)

        self.assertEqual(pano.shape, (64, 64))
        self.assertEqual(int(pano[30, 30]), 90)
        self.assertGreaterEqual(int(pano[5, 5]), 240)
        self.assertEqual(int(valid[30, 30]), 255)
        self.assertEqual(int(valid[5, 5]), 0)


class PipelineTests(unittest.TestCase):
    def test_pipeline_uses_minimap_as_hint_then_panorama_as_absolute_fix(self):
        panorama = make_texture(height=1200, width=1800)
        frame = panorama[220:988, 300:1666]
        true_tx, true_ty = 300.0, 220.0
        minimap = Mock()
        minimap._manual_box = [6, 72, 217, 184]
        minimap.scale = 16.0
        minimap.locate.return_value = {
            "ok": True,
            "conf": 0.9,
            "world": [true_tx + frame.shape[1] / 2.0,
                      true_ty + frame.shape[0] / 2.0],
            "camera_M": None,
        }
        md = Mock(dir=Path("."), minx=0.0, miny=0.0)
        md.camera_bounds.return_value = (0.0, 0.0, 1800.0, 1200.0)
        md.visible.return_value = {}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(cv2.imwrite(str(path / "fullmap.png"), panorama))
            md.dir = path
            current_name = {
                "ok": True,
                "conf": 0.95,
                "screen": [680.0, 380.0],
            }
            with (
                patch("nav.pipeline.MinimapLocator", return_value=minimap),
                patch("nav.locator.MapData", return_value=md),
            ):
                pipe = NavPipeline(
                    1, quiet=True, char_provider=lambda: current_name
                )

            first = pipe.update(frame)
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["mode"], "panorama")
            self.assertEqual(first["player_source"], "nameplate")
            self.assertAlmostEqual(first["cam"]["M"][0][2], true_tx, delta=0.5)
            self.assertAlmostEqual(first["cam"]["M"][1][2], true_ty, delta=0.5)
            self.assertAlmostEqual(first["player_world"][0], true_tx + 680, delta=0.5)
            self.assertAlmostEqual(first["player_world"][1], true_ty + 380, delta=0.5)

            current_name["ok"] = False
            minimap.locate.return_value["world"] = [
                true_tx + frame.shape[1] / 2.0 + 3,
                true_ty + frame.shape[0] / 2.0 - 2,
            ]
            fallback = pipe.update(frame)
            self.assertTrue(fallback["ok"])
            self.assertEqual(fallback["player_source"], "minimap")
            self.assertAlmostEqual(fallback["cam"]["M"][0][2], true_tx, delta=0.5)

            # 全景相机高置信时也不能无条件相信名牌：名牌与小地图相差近 200px
            # 明显是锁到了别的白字，必须继续用小地图粗坐标兜底。
            current_name.update(ok=True, conf=0.95, screen=[870.0, 450.0])
            mismatched = pipe.update(frame)
            self.assertTrue(mismatched["ok"])
            self.assertEqual(mismatched["player_source"], "minimap")
            self.assertAlmostEqual(mismatched["player_world"][0], 986.0, delta=1.0)
            self.assertAlmostEqual(mismatched["player_world"][1], 602.0, delta=1.0)
            self.assertFalse(mismatched["consistent"])


class CameraBoundaryTests(unittest.TestCase):
    def make_pipe(self, bounds=(0.0, 0.0, 1800.0, 1000.0), edge=0.0):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.mini_edge_on = edge != 0.0
        pipe.mini_edge = edge
        pipe.md = type("Map", (), {"camera_bounds": lambda self: bounds})()
        pipe.loc = Mock()
        pipe.loc.view_rect.return_value = [0, 0, 1366, 768]
        return pipe

    def test_camera_limits_apply_viewport_once(self):
        pipe = self.make_pipe(edge=10.0)
        self.assertEqual(
            pipe._camera_limits((768, 1366, 3)),
            (10.0, 10.0, 424.0, 222.0),
        )

    def test_small_boundary_error_is_corrected(self):
        pipe = self.make_pipe()
        cam = {"ok": True, "mode": "panorama",
               "M": [[1, 0, 470], [0, 1, 220]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], 434)
        self.assertEqual(out["M"][1][2], 220)
        np.testing.assert_array_equal(pipe.loc.M[:, 2], [434, 220])

    def test_large_boundary_error_is_not_forced_to_model(self):
        pipe = self.make_pipe()
        tx = 470.0 + CLAMP_APPLY_MAX + 10.0
        cam = {"ok": True, "mode": "panorama",
               "M": [[1, 0, tx], [0, 1, 220]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], tx)
        pipe.loc.M.assert_not_called()

    def test_in_range_camera_is_unchanged(self):
        pipe = self.make_pipe()
        cam = {"ok": True, "mode": "panorama",
               "M": [[1, 0, 5], [0, 1, 100]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], 5)
        self.assertEqual(out["M"][1][2], 100)
        pipe.loc.M.assert_not_called()


class SafetyTests(unittest.TestCase):
    def test_vertical_foothold_does_not_replace_jump_with_impossible_walk(self):
        class MiniMapData:
            def __init__(self):
                self.footholds = [
                    {"id": 1, "x1": 0.0, "y1": 100.0, "x2": 100.0,
                     "y2": 100.0, "prev": 0, "next": 2},
                    {"id": 2, "x1": 100.0, "y1": 100.0, "x2": 100.0,
                     "y2": 40.0, "prev": 1, "next": 3},
                    {"id": 3, "x1": 100.0, "y1": 40.0, "x2": 200.0,
                     "y2": 40.0, "prev": 2, "next": 0},
                ]
                self.ropes = []
                self.ladders = []
                self._by_id = {s["id"]: s for s in self.footholds}

            @staticmethod
            def seg_y_at(s, x):
                x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
                if not (min(x1, x2) <= x <= max(x1, x2)):
                    return None
                if abs(x2 - x1) < 1e-6:
                    return y1
                return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

        g = NavGraph(MiniMapData(), jump_up=78, jump_dx=105,
                     jump_min_up=30, land_inset=20, step_len=40,
                     jump_up_dx=58, jump_safety=12, jump_shape=True,
                     takeoff_inset=12)
        ids, acts, _ = g.path((50, 100), (180, 40))
        self.assertIsNotNone(ids)
        self.assertIn("jump", acts)
        steps = g.steps(ids, acts)
        self.assertFalse(any(s["action"] == "walk" and abs(s["dy"]) > 10
                             for s in steps))

    def setUp(self):
        self.dbg = NavDebugger.__new__(NavDebugger)
        self.dbg.info = {"loc_ok": True, "stab_bad": False}
        self.dbg._last_localization_at = 10.0

    def test_failed_rejected_and_stale_localizations_block_navigation(self):
        with patch("navui.debugger.time.monotonic", return_value=10.4):
            self.assertTrue(self.dbg._localization_safe())
            self.dbg.info["stab_bad"] = True
            self.assertFalse(self.dbg._localization_safe())
            self.dbg.info["stab_bad"] = False
            self.dbg.info["loc_ok"] = False
            self.assertFalse(self.dbg._localization_safe())
        self.dbg.info["loc_ok"] = True
        with patch("navui.debugger.time.monotonic", return_value=10.6):
            self.assertFalse(self.dbg._localization_safe())

    def test_frozen_frame_halts_running_pilot(self):
        dbg = self.dbg
        dbg.lock = threading.RLock()
        dbg.mode = "running"
        dbg.auto_run = True
        dbg._auto_next = True
        dbg._stream_nav_t = dbg._navdbg_page_t = 0
        dbg._last_grab_ts = 1
        dbg.grabber = Mock()
        dbg.grabber.stamp.return_value = 1
        dbg._halt = Mock()
        with patch("navui.debugger.time.monotonic", return_value=11):
            dbg._tick(0.1)
        dbg._halt.assert_called_once_with("画面或定位已过期")
        self.assertFalse(dbg.auto_run)


if __name__ == "__main__":
    unittest.main()
