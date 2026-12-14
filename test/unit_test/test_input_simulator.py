"""Mouse-script event capture for the local input simulator."""
import asyncio
import json
import sys
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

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


if __name__ == "__main__":
    unittest.main()
