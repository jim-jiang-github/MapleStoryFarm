"""DPI-independent frame capture for lie-detector tracking."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


class LieCaptureTest(unittest.TestCase):
    def test_native_preview_frame_maps_roi_to_physical_screen(self):
        source = np.zeros((768, 1366, 3), dtype=np.uint8)
        region = {"left": 100, "top": 200, "width": 2049, "height": 1152}
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "game_client_region", return_value=region),
        ):
            model_frame, frame_roi, screen_roi = lie._tracking_capture(
                source, None, lie.window.screen_region())

        self.assertEqual(model_frame.shape, (500, 750, 3))
        self.assertEqual(frame_roi, (308, 138, 750, 500))
        self.assertEqual(screen_roi, {
            "left": 562.0, "top": 407.0, "width": 1125.0, "height": 750.0,
        })

    def test_tracking_capture_requests_only_scaled_screen_roi(self):
        source_shape = (768, 1366, 3)
        frame_roi = (308, 138, 750, 500)
        region = {"left": 100, "top": 200, "width": 2049, "height": 1152}
        sct = Mock()
        sct.grab.return_value = np.zeros((750, 1125, 4), dtype=np.uint8)
        with (
            patch.object(lie.screen.grabber, "prefer", "screen"),
            patch.object(lie.screen.grabber, "mode", "screen"),
            patch.object(lie.window, "screen_region", return_value=region),
        ):
            frame = lie._capture_tracking_frame(
                frame_roi, source_shape, region, sct)

        sct.grab.assert_called_once_with({
            "left": 562, "top": 407, "width": 1125, "height": 750,
        })
        self.assertEqual(frame.shape, (500, 750, 3))

    def test_tracking_capture_uses_partial_game_window_dc(self):
        frame_roi = (308, 138, 750, 500)
        crop = np.zeros((500, 750, 3), dtype=np.uint8)
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "find_game_window", return_value=123),
            patch.object(lie.screen, "grab_window", return_value=crop) as grab,
        ):
            frame = lie._capture_tracking_frame(
                frame_roi, (768, 1366, 3), None, Mock())

        grab.assert_called_once_with(123, frame_roi)
        self.assertEqual(frame.shape, (500, 750, 3))

    def test_record_crop_keeps_full_game_frame_at_1366x768(self):
        source = np.zeros((768, 1366, 3), dtype=np.uint8)
        record = lie._prepare_record_crop(source)
        self.assertEqual(record.shape, (768, 1366, 3))

    def test_record_crop_rescales_dpi_scaled_full_game_frame(self):
        source = np.zeros((1152, 2049, 3), dtype=np.uint8)
        record = lie._prepare_record_crop(source)
        self.assertEqual(record.shape, (768, 1366, 3))

    def test_high_resolution_source_is_resized_without_aspect_distortion(self):
        source = np.zeros((910, 1147, 3), dtype=np.uint8)
        region = {"left": 0, "top": 0, "width": 1366, "height": 768}
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "game_client_region", return_value=region),
        ):
            model_frame, frame_roi, _ = lie._tracking_capture(
                source, None, lie.window.screen_region())

        self.assertEqual(model_frame.shape, (500, 750, 3))
        self.assertAlmostEqual(frame_roi[2] / frame_roi[3], 1.5, places=2)


if __name__ == "__main__":
    unittest.main()
