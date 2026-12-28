# -*- coding: utf-8 -*-
"""账号登录自动点击与“登录页消失且服务器页出现”过渡测试。"""
import copy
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
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from capture import login_overlay, screen  # noqa: E402
from runtime import loginflow, partyinvite, reconnect  # noqa: E402


def _fake_worker(*runs):
    values = list(runs)
    return SimpleNamespace(stopping=SimpleNamespace(
        is_set=lambda: values.pop(0) if values else True))


class LoginFlowTest(unittest.TestCase):
    def setUp(self):
        login_overlay.reset_state()
        self._state = copy.deepcopy(loginflow._state)
        loginflow._state.update(
            last_score=0.0, last_box=None, clicks=0, last_click=None,
            account_clicks=0, last_account_click=None, error="")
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
            point, route = loginflow._click_connect(
                self.panel, self.rect, self.match)

        self.assertEqual(route, "hid")
        self.assertEqual(point, (988, 594))
        click.assert_called_once()
        self.assertEqual(click.call_args.args[0], (988, 594))
        self.assertEqual(click.call_args.args[1], "login-connect")
        self.assertEqual(click.call_args.kwargs["frame_point"], (222.5, 217.5))
        self.assertFalse(click.call_args.kwargs["focus"])
        self.assertEqual(loginflow._state["clicks"], 1)
        self.assertIsNotNone(loginflow._state["last_click"])

    def test_click_account_maps_selected_row_to_login_window_screen_point(self):
        with patch.object(partyinvite, "click_point", return_value="hid") as click:
            point, route = loginflow._click_account(
                self.panel, self.rect, 2)

        self.assertEqual(route, "hid")
        self.assertEqual(point, (966, 470))
        click.assert_called_once()
        self.assertEqual(click.call_args.args[0], (966, 470))
        self.assertEqual(click.call_args.args[1], "login-account")
        self.assertEqual(click.call_args.kwargs["frame_point"], (200.0, 94.5))
        self.assertFalse(click.call_args.kwargs["focus"])
        self.assertEqual(loginflow._state["account_clicks"], 1)
        self.assertIsNotNone(loginflow._state["last_account_click"])

    def test_verify_login_to_server_requires_window_gone_and_server_page(self):
        cases = (
            (77, (1.0, 0, 0, 148, 56, 1.0), False),
            (0, None, False),
            (0, (1.0, 0, 0, 148, 56, 1.0), True),
        )
        with patch.object(loginflow.screen.grabber, "snapshot",
                          return_value=object()):
            for hwnd, header, expected in cases:
                with (
                    self.subTest(hwnd=hwnd, header=header),
                    patch.object(login_overlay, "login_hwnd", return_value=hwnd),
                    patch.object(reconnect, "match_login_header",
                                 return_value=header),
                ):
                    ok, _detail = loginflow._verify_login_to_server(
                        77, timeout=0)
                    self.assertEqual(ok, expected)

    def test_loop_skips_window_scan_outside_login_background(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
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

    def test_loop_skips_until_reconnect_enters_abnormal_mode(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=False),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow.screen.grabber, "snapshot") as snapshot,
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        snapshot.assert_not_called()
        click.assert_not_called()

    def test_loop_skips_while_reconnect_waits_for_retry(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=True),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow.screen.grabber, "snapshot") as snapshot,
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        snapshot.assert_not_called()
        click.assert_not_called()

    def test_loop_skips_when_reconnect_is_disabled(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=False),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow.screen.grabber, "snapshot") as snapshot,
            patch.object(partyinvite, "click_point") as click,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        snapshot.assert_not_called()
        click.assert_not_called()

    def test_loop_clicks_connect_and_reports_step_success_after_transition(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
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
            patch.object(loginflow, "_verify_login_to_server",
                         return_value=(True, "已进入选择服务器页面")),
            patch.object(reconnect, "report_step") as report,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        focus.assert_called_once_with(77)
        self.assertEqual(click.call_count, 2)
        self.assertEqual(
            [call.args[1] for call in click.call_args_list],
            ["login-account", "login-connect"])
        self.assertEqual(loginflow._state["account_clicks"], 1)
        self.assertEqual(loginflow._state["clicks"], 1)
        self.assertEqual(loginflow._state["last_score"], 1.0)
        self.assertTrue(any(
            call.args[:2] == ("account_login", "success")
            for call in report.call_args_list))

    def test_loop_uses_configured_account_index_before_connect(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
            patch.object(reconnect, "selected_account", return_value=3),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "match_connect_button",
                         return_value=self.match),
            patch.object(loginflow, "_focus_login"),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=False),
            patch.object(partyinvite, "click_point", return_value="hid") as click,
            patch.object(loginflow, "_verify_login_to_server",
                         return_value=(True, "已进入选择服务器页面")),
            patch.object(reconnect, "report_step") as report,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        self.assertEqual(
            [call.args[1] for call in click.call_args_list],
            ["login-account", "login-connect"])
        self.assertEqual(
            click.call_args_list[0].kwargs["frame_point"], (200.0, 119.5))
        self.assertTrue(any(
            "第 3 个账号" in str(call.args[2])
            for call in report.call_args_list if len(call.args) > 2))

    def test_loop_marks_account_login_failed_when_server_page_missing(self):
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
            patch.object(loginflow.screen.grabber, "window_found", True),
            patch.object(loginflow, "_lie_running", return_value=False),
            patch.object(loginflow.screen.grabber, "snapshot", return_value=object()),
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77),
            patch.object(login_overlay, "capture_login",
                         return_value=(self.panel, self.rect)),
            patch.object(login_overlay, "match_connect_button",
                         return_value=self.match),
            patch.object(loginflow, "_focus_login"),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=False),
            patch.object(partyinvite, "click_point", return_value="hid"),
            patch.object(loginflow, "_verify_login_to_server",
                         return_value=(False, "登录窗口已关闭，但没有出现选择服务器页面")),
            patch.object(reconnect, "report_step") as report,
            patch.object(loginflow.time, "sleep"),
        ):
            loginflow._loop()

        self.assertTrue(any(
            call.args[:2] == ("account_login", "failed")
            for call in report.call_args_list))
        self.assertEqual(
            loginflow._state["error"], "登录窗口已关闭，但没有出现选择服务器页面")

    def test_loop_does_not_double_click_during_cooldown(self):
        loginflow._state["last_click"] = time.time()
        with (
            patch.object(loginflow, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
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
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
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
            patch.object(reconnect, "is_enabled", return_value=True),
            patch.object(reconnect, "is_abnormal", return_value=True),
            patch.object(reconnect, "is_retrying", return_value=False),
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
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "0"}),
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
