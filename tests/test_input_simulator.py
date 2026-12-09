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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from web.routes import input_test, vminput


class InputSimulatorEventsTest(unittest.TestCase):
    def test_normal_mode_does_not_enable_simulator(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        with patch.object(input_test, "_debug_mode_enabled", return_value=False):
            response = asyncio.run(input_test.register(request, {}))

        self.assertEqual(response.status_code, 409)
        self.assertIn("调试模式", response.body.decode("utf-8"))

    def test_vm_mode_can_connect_as_mouse_monitor_only(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        sender = SimpleNamespace(mode="vm")
        with (
            patch.object(input_test, "_debug_mode_enabled", return_value=True),
            patch.object(input_test, "_bot_is_on", return_value=False),
            patch.object(input_test.botrun.game_bot, "sender", sender),
            patch.object(input_test, "_window_identity",
                         return_value=(2, input_test.SIMULATOR_TITLE)),
            patch.object(input_test, "_is_foreground", return_value=True),
            patch.object(input_test, "_input_info", return_value={"now": "VM"}),
            patch.object(input_test, "_session", None),
            patch.object(input_test, "_mouse_events", deque(maxlen=200)),
            patch.object(input_test, "_mouse_event_id", 0),
        ):
            response = asyncio.run(input_test.register(
                request, {"hwnd": 1, "pid": 2},
            ))

        result = json.loads(response.body.decode("utf-8"))
        self.assertEqual(response.status_code, 200)
        self.assertFalse(result["can_send"])

    def test_vm_mode_rejects_local_key_send(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        sender = SimpleNamespace(mode="vm")
        session = {"hwnd": 1, "pid": 2, "expires": time.monotonic() + 10}
        with (
            patch.object(input_test, "_debug_mode_enabled", return_value=True),
            patch.object(input_test, "_bot_is_on", return_value=False),
            patch.object(input_test.botrun.game_bot, "sender", sender),
            patch.object(input_test, "_get_session", return_value=session),
            patch.object(input_test, "_valid_target", return_value=True),
            patch.object(input_test, "_is_foreground", return_value=True),
        ):
            response = asyncio.run(input_test.send_test_key(
                request, {"key": "left"},
            ))

        self.assertEqual(response.status_code, 409)

    def test_vminput_mouse_request_is_listed_with_original_data(self):
        payload = {"x": 123, "y": 45, "btn": "left", "down": False}
        session = {
            "hwnd": 1,
            "pid": 2,
            "expires": time.monotonic() + 10,
        }
        fake_agent = SimpleNamespace(mouse=lambda *args: None)
        with (
            patch.object(input_test, "_debug_mode_enabled", return_value=True),
            patch.object(input_test, "_session", session),
            patch.object(input_test, "_mouse_events", deque(maxlen=200)),
            patch.object(input_test, "_mouse_event_id", 0),
            patch.object(vminput.screen, "grabber",
                         SimpleNamespace(client_size=(800, 600))),
            patch.object(vminput, "_get_agent", return_value=fake_agent),
        ):
            response = asyncio.run(vminput.vminput_mouse(payload))
            self.assertEqual(response.status_code, 200)
            events = list(input_test._mouse_events)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["x"], 123)
        self.assertEqual(events[0]["y"], 45)
        self.assertFalse(events[0]["down"])
        self.assertEqual(events[0]["data"], payload)
        self.assertEqual((events[0]["width"], events[0]["height"]), (800, 600))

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
