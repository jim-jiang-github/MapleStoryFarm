import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from bot import config
from bot.brain import Bot
from runtime import botrun, lie
from web.routes import launcher as launcher_route
from web.routes import lie as lie_route


class LaunchInputTests(unittest.TestCase):
    def test_selected_mode_overrides_saved_input_without_rewriting_it(self):
        sender = Mock()
        with patch.object(config, "load_cfg", return_value=dict(config.DEFAULTS)), \
             patch.object(config, "save_cfg") as save:
            bot = Bot(lambda: {}, sender=sender)
            for mode, saved in (("hid", "soft"), ("soft", "hid")):
                bot.set_input_override(mode)
                bot.update_cfg({"input": saved}, save=False)
                self.assertEqual(sender.configure.call_args.args[0], mode)
                self.assertEqual(bot.snapshot()[0]["input"], saved)
            bot.set_input_override(None)
            self.assertEqual(sender.configure.call_args.args[0], "hid")
            save.assert_not_called()

    def test_start_applies_selected_input_before_sender_starts(self):
        for mode, expected in (("normal", "hid"), ("admin", "soft"), ("debug", None)):
            bot = Mock()
            with self.subTest(mode=mode), \
                 patch.object(botrun, "game_bot", bot), \
                 patch.object(botrun, "_launch_mode", mode):
                botrun.start()
                self.assertEqual(bot.method_calls[:2], [
                    unittest.mock.call.set_input_override(expected),
                    unittest.mock.call.sender.start(),
                ])

    def test_launcher_sets_mode_before_starting_services(self):
        events = []
        app = FastAPI()
        app.state.resources_ready_at_boot = True
        app.state.set_launch_mode = lambda mode: events.append(("mode", mode))
        app.state.services = Mock()
        app.state.services.ensure_started.side_effect = lambda: events.append(("start",))
        app.include_router(launcher_route.router)
        with patch.object(launcher_route.resources, "validate", return_value={"ready": True}), \
             TestClient(app) as client:
            response = client.post("/api/launcher/start", json={"mode": "normal"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(events, [("mode", "normal"), ("start",)])


class LieControlsTests(unittest.TestCase):
    def test_manual_start_and_validation_endpoints_are_unavailable(self):
        app = FastAPI()
        app.include_router(lie_route.router)
        with patch.object(lie, "start_tracker") as start, TestClient(app) as client:
            self.assertEqual(client.post("/api/lie/start").status_code, 410)
            self.assertEqual(client.get("/api/lie/validation/config").status_code, 404)
            start.assert_not_called()

    def test_waiting_for_start_and_shape_does_not_poll_stop_hotkeys(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        with patch.object(lie, "_key_pressed", side_effect=AssertionError("unexpected key poll")), \
             patch.object(lie, "_capture_tracking_frame", return_value=frame), \
             patch.object(lie, "_match_fail_screen_frame", return_value=False), \
             patch.object(lie, "_match_start", return_value=(0.0, None)), \
             patch.object(lie, "_detect_lie_shape_start", return_value=(0.9, None)), \
             patch.object(lie, "_log"):
            lie._stop_track.clear()
            self.assertEqual(lie._wait_start_dialog_gone(None, None, None, None), "gone")
            self.assertEqual(lie._wait_lie_shape(None, None, None, None), "found")


if __name__ == "__main__":
    unittest.main()
