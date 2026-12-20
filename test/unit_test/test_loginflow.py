# -*- coding: utf-8 -*-
"""登录自动点击：背景门控、登录窗口识别与“连接”按钮点击。"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-loginflow-")
os.environ.setdefault("MAPLE_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from capture import login_overlay, screen  # noqa: E402
from runtime import loginflow, partyinvite  # noqa: E402


def _fake_worker(*runs):
    values = list(runs)
    return SimpleNamespace(stopping=SimpleNamespace(
        is_set=lambda: values.pop(0) if values else True))


class LoginFlowTest(unittest.TestCase):
    def setUp(self):
        login_overlay.reset_state()
        self._state = dict(loginflow._state)
        loginflow._state.update(
            last_score=0.0, last_box=None, clicks=0, last_click=None, error="")
        self.panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(self.panel)
        self.rect = {"left": 766, "top": 376, "width": 442, "height": 404}
        self.match = (1.0, 170, 190, 105, 55, 1.0)

    def tearDown(self):
        login_overlay.reset_state()
        loginflow._state.clear()
        loginflow._state.update(self._state)

    def test_click_connect_maps_button_center_to_login_window_screen_point(self):
        with patch.object(partyinvite, "click_point", return_value="hid") as click:
            point, route = loginflow._click_connect(self.panel, self.rect, self.match)

        self.assertEqual(route, "hid")
        self.assertEqual(point, (988, 594))
        click.assert_called_once()
        self.assertEqual(click.call_args.args[0], (988, 594))
        self.assertEqual(click.call_args.args[1], "login-connect")
        self.assertEqual(click.call_args.kwargs["frame_point"], (222.5, 217.5))
        self.assertFalse(click.call_args.kwargs["focus"])
        self.assertEqual(loginflow._state["clicks"], 1)
        self.assertIsNotNone(loginflow._state["last_click"])

    def test_loop_skips_window_scan_outside_login_background(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=False),
            patch.object(login_overlay, "_stop_window_capture") as stop,
            patch.object(login_overlay, "login_hwnd") as scan,
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        stop.assert_called_once_with()
        scan.assert_not_called()
        click.assert_not_called()
        self.assertIsNone(loginflow._state["last_box"])

    def test_loop_recognizes_login_window_and_clicks_connect_button(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "match_connect_button",
                         return_value=self.match),
            patch.object(loginflow, "_focus_login") as focus,
            patch.object(partyinvite, "_uipi_would_block_click", return_value=False),
            patch.object(partyinvite, "click_point", return_value="hid") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        focus.assert_called_once_with(77)
        click.assert_called_once()
        self.assertEqual(loginflow._state["clicks"], 1)
        self.assertEqual(loginflow._state["last_score"], 1.0)

    def test_loop_does_not_double_click_during_cooldown(self):
        loginflow._state["last_click"] = time.time()
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "match_connect_button",
                         return_value=self.match),
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        click.assert_not_called()
        self.assertEqual(loginflow._state["clicks"], 0)

    def test_uipi_block_records_error_without_clicking(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "match_connect_button",
                         return_value=self.match),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=True),
            patch.object(partyinvite, "_uipi_error_message", return_value="权限不足"),
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        click.assert_not_called()
        self.assertEqual(loginflow._state["error"], "权限不足")

    def test_loop_does_not_click_when_panel_template_does_not_match(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "login_panel_matched", return_value=False),
            patch.object(login_overlay, "match_connect_button") as button_match,
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        button_match.assert_not_called()
        click.assert_not_called()

    def test_worker_can_restart_without_game(self):
        with (
            patch.dict(os.environ, {"MAPLE_HEADLESS": "0"}),
            patch.object(screen.grabber, "window_found", False),
        ):
            try:
                for _ in range(2):
                    loginflow.start()
                    self.assertTrue(loginflow._worker.is_alive())
                    loginflow.stop()
                    self.assertFalse(loginflow._worker.is_alive())
            finally:
                loginflow.stop()


if __name__ == "__main__":
    unittest.main()
