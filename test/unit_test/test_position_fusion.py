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

from navui.debugger import NavDebugger

from nav.flowlocator import FlowLocator
from nav.fusion import PositionFusion
from nav.pipeline import CLAMP_APPLY_MAX, NavPipeline


def mini(x=110, y=220, conf=0.9):
    return {"ok": True, "world": [x, y], "conf": conf}


def name(fresh=True):
    return {"ok": True, "fresh": fresh, "screen": [10, 20]}


def camera(independent=True):
    return {"M": [[1, 0, 100], [0, 1, 200]], "independent": independent}


class FusionTests(unittest.TestCase):
    def test_precise_fix_and_short_occlusion(self):
        fusion = PositionFusion()
        first = fusion.update(mini(112, 221), name(), camera(), 0)
        self.assertEqual(first["position"], [110, 220])
        self.assertTrue(first["safe"])
        held = fusion.update(mini(115, 224), name(False), camera(), 0.5)
        self.assertEqual(held["position"], [113, 223])
        self.assertEqual(held["source"], "minimap_delta")
        self.assertTrue(held["safe"])
        expired = fusion.update(mini(116, 225), name(False), camera(), 1.1)
        self.assertFalse(expired["safe"])
        self.assertEqual(expired["position"], [116, 225])
        recovered = fusion.update(mini(), name(), camera(), 1.2)
        self.assertTrue(recovered["safe"])

    def test_coarse_seed_is_not_independent_or_safe(self):
        fusion = PositionFusion()
        result = fusion.update(mini(), name(), camera(False), 1)
        self.assertEqual(result["source"], "minimap")
        self.assertFalse(result["safe"])

    def test_disagreement_and_loss_discard_previous_fix(self):
        fusion = PositionFusion()
        fusion.update(mini(), name(), camera(), 0)
        result = fusion.update(mini(300, 220), name(), camera(), 0.1)
        self.assertFalse(result["safe"])
        self.assertFalse(fusion.update(mini(), name(False), camera(), 0.2)["safe"])
        fusion.update(mini(), name(), camera(), 1)
        self.assertFalse(fusion.update(mini(), name(False), camera(False), 1.1)["safe"])
        self.assertFalse(fusion.update(mini(), name(False), camera(), 1.2)["safe"])

    def test_low_confidence_minimap_cannot_drive_navigation(self):
        fusion = PositionFusion()
        fusion.update(mini(), name(), camera(), 0)
        self.assertFalse(
            fusion.update(mini(conf=0.1), name(False), camera(), 0.1)["safe"]
        )

    def test_held_dot_or_unreasonable_jump_cannot_drive_navigation(self):
        fusion = PositionFusion()
        fusion.update(mini(), name(), camera(), 0)
        held = dict(mini(), dot_held=True)
        self.assertFalse(fusion.update(held, name(False), camera(), 0.1)["safe"])
        fusion.update(mini(), name(), camera(), 1)
        self.assertFalse(fusion.update(mini(200), name(False), camera(), 1.1)["safe"])


class MapResourceTests(unittest.TestCase):
    def test_flow_locator_uses_fullmap_alpha_without_valid_mask(self):
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[:, :, :3] = 90
        rgba[10:50, 10:50, 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(cv2.imwrite(str(path / "fullmap.png"), rgba))
            self.assertFalse((path / "valid_mask.png").exists())
            md = Mock(dir=path, minx=0.0, miny=0.0, size=(64, 64))
            with patch("nav.flowlocator.MapData", return_value=md):
                locator = FlowLocator(1, quiet=True)
            self.assertEqual(locator.valid.shape, (64, 64))
            self.assertGreater(locator.valid[30, 30], 128)
            self.assertEqual(locator.valid[5, 5], 0)


class CameraTests(unittest.TestCase):
    def test_pipeline_acquires_real_image_match_and_tracks_through_occlusion(self):
        rng = np.random.default_rng(42)
        panorama = rng.integers(30, 230, (900, 1200), dtype=np.uint8)
        frame = cv2.cvtColor(panorama[200:680, 300:940], cv2.COLOR_GRAY2BGR)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(cv2.imwrite(str(path / "fullmap.png"), panorama))
            md = Mock(dir=path, minx=0.0, miny=0.0, size=(1200, 900))
            md.visible.return_value = {}
            minimap = Mock()
            minimap.locate.return_value = mini(650, 420)
            minimap._bias = (0, 0)
            minimap.scale = 16
            current_name = {"ok": True, "fresh": True, "screen": [350, 220]}
            with (
                patch("nav.pipeline.MinimapLocator", return_value=minimap),
                patch("nav.locator.MapData", return_value=md),
                patch("nav.flowlocator.MapData", return_value=md),
            ):
                pipe = NavPipeline(1, quiet=True, char_provider=lambda: current_name)
            pipe.fusion_enabled = True
            first = pipe.update(frame)
            self.assertTrue(first["localization"]["safe"], first)
            self.assertAlmostEqual(first["player_world"][0], 650, delta=2)
            self.assertAlmostEqual(first["player_world"][1], 420, delta=2)
            current_name["fresh"] = False
            minimap.locate.return_value = mini(652, 420)
            hidden = pipe.update(frame)
            self.assertTrue(hidden["localization"]["safe"], hidden)
            self.assertEqual(hidden["player_source"], "minimap_delta")
            self.assertAlmostEqual(
                hidden["player_world"][0] - first["player_world"][0], 2, delta=0.01
            )
            self.assertAlmostEqual(
                hidden["player_world"][1] - first["player_world"][1], 0, delta=0.01
            )

    def test_verify_uses_maximum_match_and_updates_flow_anchors(self):
        flow = FlowLocator.__new__(FlowLocator)
        flow.M = np.array([[1.0, 0, 100], [0, 1.0, 100]])
        flow.minx = flow.miny = 0
        flow.pano = np.zeros((600, 600), np.uint8)
        flow.valid = np.full((600, 600), 255, np.uint8)
        flow._patch_shape = (400, 400)
        flow._patch_grid = [(100, 100, 10, 10), (150, 100, 10, 10), (200, 100, 10, 10)]
        flow._world = np.array([[110.0, 120.0]])
        response = np.full((25, 25), -0.5, np.float32)
        response[14, 13] = 0.9
        with patch("nav.flowlocator.cv2.matchTemplate", return_value=response):
            self.assertTrue(flow._verify(np.zeros((400, 400), np.uint8)))
        np.testing.assert_array_equal(flow.M[:, 2], [101, 102])
        np.testing.assert_array_equal(flow._world[0], [111, 122])

    def test_raw_camera_is_separate_from_render_offset_and_seed(self):
        class Locator:
            def __init__(self):
                self.M = None
                self.inputs = []

            def locate(self, frame, hint=None):
                self.inputs.append(None if self.M is None else self.M.copy())
                return {
                    "locked": True,
                    "ok": True,
                    "conf": 0.9,
                    "mode": "track",
                    "M": camera()["M"],
                }

            def view_rect(self, w, h):
                return [100, 200, 100 + w, 200 + h]

        class Flow:
            def seed(self, matrix):
                pass

            def locate(self, frame):
                return {"locked": True, "ok": True, "mode": "flow", "M": camera()["M"]}

        pipe = NavPipeline.__new__(NavPipeline)
        pipe.loc = Locator()
        pipe.flow = Flow()
        pipe.fusion = PositionFusion()
        pipe._fusion_camera_time = pipe._fusion_verify_time = (
            pipe._fusion_raw_camera
        ) = None
        pipe.cam_dx, pipe.cam_dy = 10, 20
        pipe._air_frames = 0
        pipe.md = type("Map", (), {"visible": lambda self, view: {}})()
        frame = np.zeros((32, 32, 3), np.uint8)
        with patch("nav.pipeline.time.monotonic", side_effect=[10, 12]):
            first = pipe._update_fusion(frame, mini(), name(), mini(), False, 0)
            second = pipe._update_fusion(frame, mini(), name(), mini(), False, 0)
        self.assertEqual(first["player_world"], [110, 220])
        self.assertEqual(second["player_world"], [110, 220])
        np.testing.assert_array_equal(pipe.loc.inputs[1], camera()["M"])
        self.assertEqual(second["cam"]["M"][0][2], 110)

    def test_seed_only_is_not_treated_as_independent(self):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.loc = Mock()
        pipe.loc.locate.return_value = {
            "locked": False,
            "ok": True,
            "conf": 0.9,
            "mode": "seed",
            "M": camera()["M"],
        }
        pipe.loc.view_rect.return_value = [0, 0, 32, 32]
        pipe.flow = Mock()
        pipe.fusion = PositionFusion()
        pipe._fusion_camera_time = pipe._fusion_verify_time = (
            pipe._fusion_raw_camera
        ) = None
        pipe.cam_dx = pipe.cam_dy = 0
        pipe._air_frames = 0
        pipe.md = Mock()
        hint = dict(mini(), camera_M=camera()["M"])
        result = pipe._update_fusion(
            np.zeros((32, 32, 3), np.uint8), mini(), name(), hint, False, 0
        )
        self.assertFalse(result["localization"]["safe"])
        self.assertFalse(result["cam"]["independent"])
        pipe.flow.seed.assert_not_called()


class CameraBoundaryTests(unittest.TestCase):
    def make_pipe(self, bounds=(0.0, 0.0, 1800.0, 1000.0), edge=0.0):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.mini_edge_on = edge != 0.0
        pipe.mini_edge = edge
        pipe.md = type("Map", (), {"camera_bounds": lambda self: bounds})()
        pipe.loc = Mock()
        pipe.loc.view_rect.return_value = [0, 0, 1366, 768]
        pipe.flow = Mock()
        return pipe

    def test_camera_limits_apply_viewport_once(self):
        pipe = self.make_pipe(edge=10.0)
        self.assertEqual(
            pipe._camera_limits((768, 1366, 3)),
            (10.0, 10.0, 424.0, 222.0),
        )

    def test_small_boundary_error_is_corrected(self):
        pipe = self.make_pipe()
        cam = {"ok": True, "mode": "flow", "M": [[1, 0, 470], [0, 1, 220]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], 434)
        self.assertEqual(out["M"][1][2], 220)
        np.testing.assert_array_equal(pipe.loc.M[:, 2], [434, 220])

    def test_large_boundary_error_is_left_to_tracker(self):
        pipe = self.make_pipe()
        tx = 470.0 + CLAMP_APPLY_MAX + 10.0
        cam = {"ok": True, "mode": "flow", "M": [[1, 0, tx], [0, 1, 220]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], tx)
        pipe.loc.M.assert_not_called()

    def test_in_range_camera_is_unchanged(self):
        pipe = self.make_pipe()
        cam = {"ok": True, "mode": "flow", "M": [[1, 0, 5], [0, 1, 100]]}
        out = pipe._apply_measured_camera_clamp(cam, (768, 1366, 3))
        self.assertEqual(out["M"][0][2], 5)
        self.assertEqual(out["M"][1][2], 100)
        pipe.loc.M.assert_not_called()


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.dbg = NavDebugger.__new__(NavDebugger)
        self.dbg.cfg = {"fusion_enabled": True}
        self.dbg.info = {"localization": {"safe": True}, "stab_bad": False}
        self.dbg._last_localization_at = 10.0

    def test_stale_and_rejected_localizations_block_navigation(self):
        with patch("navui.debugger.time.monotonic", return_value=10.4):
            self.assertTrue(self.dbg._localization_safe())
            self.dbg.info["stab_bad"] = True
            self.assertFalse(self.dbg._localization_safe())
        self.dbg.info["stab_bad"] = False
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
