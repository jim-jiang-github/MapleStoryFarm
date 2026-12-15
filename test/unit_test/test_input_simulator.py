"""Mouse-script event capture for the local input simulator."""
import asyncio
import json
import sys
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "tools"))

import input_simulator

from web.routes import input_test


class InputSimulatorEventsTest(unittest.TestCase):
    def test_normal_mode_does_not_enable_simulator(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        with patch.object(input_test, "_debug_mode_enabled", return_value=False):
            response = asyncio.run(input_test.register(request, {}))

        self.assertEqual(response.status_code, 409)
        self.assertIn("调试模式", response.body.decode("utf-8"))

    def test_event_feed_returns_only_events_after_cursor(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        with (
            patch.object(input_test, "_debug_mode_enabled", return_value=True),
            patch.object(input_test, "_get_session", return_value={
                "hwnd": 1, "pid": 2, "expires": time.monotonic() + 10,
            }),
            patch.object(input_test, "_valid_target", return_value=True),
            patch.object(input_test, "_mouse_events", deque([
                {"id": 1, "x": 1}, {"id": 2, "x": 2},
            ])),
            patch.object(input_test, "_mouse_event_id", 2),
        ):
            response = asyncio.run(input_test.mouse_events(request, after=1))

        result = json.loads(response.body.decode("utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["events"], [{"id": 2, "x": 2}])
        self.assertEqual(result["cursor"], 2)


class InputSimulatorFrameRenderTest(unittest.TestCase):
    def test_full_game_frame_is_rendered_without_tracking_crop(self):
        image = np.zeros((768, 1366, 3), dtype=np.uint8)
        image[:, :] = (12, 34, 56)
        image[10:20, 20:30] = (200, 100, 50)
        meta = {
            "source_size": [1366, 768],
            "source_roi": [308, 138, 750, 500],
        }

        result = input_simulator._compose_frame_canvas(
            image, meta, input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertEqual(result.shape, (768, 1366, 3))
        np.testing.assert_array_equal(result, image)

    def test_legacy_tracking_frame_uses_recorded_position(self):
        image = np.full((500, 750, 3), 77, dtype=np.uint8)
        meta = {
            "source_size": [1366, 768],
            "source_roi": [308, 138, 750, 500],
        }

        result = input_simulator._compose_frame_canvas(
            image, meta, input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertEqual(result.shape, (768, 1366, 3))
        self.assertTrue(np.all(result[:138] == 0))
        self.assertTrue(np.all(result[638:] == 0))
        self.assertTrue(np.all(result[138:638, :308] == 0))
        self.assertTrue(np.all(result[138:638, 1058:] == 0))
        np.testing.assert_array_equal(result[138:638, 308:1058], image)

    def test_legacy_tracking_frame_falls_back_to_offset_position(self):
        image = np.full((500, 750, 3), 91, dtype=np.uint8)

        result = input_simulator._compose_frame_canvas(
            image, {"source_size": [1366, 768]},
            input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertTrue(np.all(result[116:138] == 0))
        np.testing.assert_array_equal(result[138:638, 308:1058], image)


if __name__ == "__main__":
    unittest.main()
