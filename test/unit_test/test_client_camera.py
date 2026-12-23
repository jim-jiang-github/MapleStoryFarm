"""Regression tests for the client Camera.cpp edge-clamp model."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nav.client_camera import ClientCamera  # noqa: E402
from nav.pipeline import NavPipeline  # noqa: E402


class ClientCameraTests(unittest.TestCase):
    SHAPE = (768, 1366)
    BOUNDS = (0.0, 0.0, 2000.0, 1000.0)

    def advance(self, camera, x, y, t, reset=False):
        height, width = self.SHAPE
        return camera.advance((x, y), self.BOUNDS, width, height, t, reset)

    def test_center_target_and_deadzone_match_camera_cpp(self):
        camera = ClientCamera()
        left, _, clamped_x, _ = self.advance(camera, 1000, 600, 0.0, reset=True)
        self.assertAlmostEqual(left, 317.0)
        self.assertFalse(clamped_x)

        # 4px is below Camera.cpp's 5px dead zone.
        left, _, _, _ = self.advance(camera, 1004, 600, 0.008)
        self.assertAlmostEqual(left, 317.0)

        # 200px error moves by error * 12 / VWIDTH in one 8ms tick.
        left, _, _, _ = self.advance(camera, 1200, 600, 0.016)
        self.assertAlmostEqual(left, 317.0 + 200.0 * 12.0 / 1366.0)

    def test_between_samples_uses_interpolated_player_position(self):
        camera = ClientCamera()
        self.advance(camera, 1000, 600, 0.0, reset=True)
        left, _, _, _ = self.advance(camera, 1200, 600, 0.064)

        expected = 317.0
        for index in range(1, 9):
            player_x = 1000.0 + 200.0 * index / 8.0
            expected += ((player_x - 683.0) - expected) * 12.0 / 1366.0
        self.assertAlmostEqual(left, expected, places=6)
        endpoint_each_tick = 317.0
        for _ in range(8):
            endpoint_each_tick += (517.0 - endpoint_each_tick) * 12.0 / 1366.0
        self.assertLess(left, endpoint_each_tick - 5.0)

    def test_edge_clamps_to_exact_map_boundary(self):
        camera = ClientCamera()
        self.advance(camera, 700, 600, 0.0, reset=True)
        result = None
        for tick in range(1, 1600):
            result = self.advance(camera, 200, 600, tick / 125.0)
        self.assertEqual(result[0], 0.0)
        self.assertTrue(result[2])

        # With the camera at world-left 0, the yellow dot projects exactly to
        # the player's screen x, rather than 20px left of it.
        self.assertEqual(200.0 - result[0], 200.0)

    def test_jump_moves_vertical_camera_with_player_position(self):
        camera = ClientCamera()
        self.advance(camera, 1000, 600, 0.0, reset=True)
        _, top, _, _ = self.advance(camera, 1000, 400, 0.008)
        self.assertAlmostEqual(top, 216.0 + (16.0 - 216.0) * 12.0 / 768.0)

    def test_narrow_map_stays_at_left_boundary(self):
        camera = ClientCamera()
        height, width = self.SHAPE
        left, _, clamped, _ = camera.advance(
            (500, 500), (0, 0, 1000, 1000), width, height, 0.0)
        self.assertEqual(left, 0.0)
        self.assertTrue(clamped)


class ClientCameraPipelineTests(unittest.TestCase):
    def test_pipeline_replaces_only_the_clamped_axis(self):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.loc = Mock()
        pipe.loc.view_rect.return_value = [0, 0, 1366, 768]
        pipe._client_clamp = (0.0, 321.0, True, False)
        cam = {
            "ok": True,
            "mode": "panorama",
            "M": [[1.0, 0.0, 23.0], [0.0, 1.0, 444.0]],
        }

        changed = pipe._apply_client_camera_clamp(cam, (768, 1366, 3))

        self.assertTrue(changed)
        self.assertEqual(cam["M"][0][2], 0.0)
        self.assertEqual(cam["M"][1][2], 444.0)
        np.testing.assert_array_equal(pipe.loc.M[:, 2], [0.0, 444.0])

    def test_pipeline_leaves_unclamped_camera_unchanged(self):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.loc = Mock()
        pipe._client_clamp = (0.0, 0.0, False, False)
        cam = {
            "ok": True,
            "mode": "panorama",
            "M": [[1.0, 0.0, 123.0], [0.0, 1.0, 234.0]],
        }
        self.assertFalse(
            pipe._apply_client_camera_clamp(cam, (768, 1366, 3)))
        self.assertEqual(cam["M"][0][2], 123.0)
        pipe.loc.view_rect.assert_not_called()

    def test_pipeline_does_not_apply_vertical_model_correction(self):
        pipe = NavPipeline.__new__(NavPipeline)
        pipe.loc = Mock()
        pipe._client_clamp = (0.0, 100.0, False, True)
        cam = {
            "ok": True,
            "mode": "panorama",
            "M": [[1.0, 0.0, 123.0], [0.0, 1.0, 234.0]],
        }
        self.assertFalse(
            pipe._apply_client_camera_clamp(cam, (768, 1366, 3)))
        self.assertEqual(cam["M"][1][2], 234.0)


if __name__ == "__main__":
    unittest.main()
