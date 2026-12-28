# -*- coding: utf-8 -*-
"""断线重连四步流程、页面识别与确认点击测试。

不触碰真实游戏、HID 或用户配置。
"""
import asyncio
import copy
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msfarm-reconnect-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)
sys.path.insert(0, str(_ROOT / "webui"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from bot import config as botconfig  # noqa: E402
from capture import login_overlay, screen  # noqa: E402
from runtime import botrun, partyinvite, reconnect  # noqa: E402
from vision import statusbars  # noqa: E402
from web.routes import status as status_route  # noqa: E402

DEFAULT_RECONNECT_ENABLED = reconnect._state["enabled"]


class _FakeStopEvent:
    def __init__(self, values):
        self._values = list(values)

    def is_set(self):
        if not self._values:
            return True
        return self._values.pop(0)


def _fake_worker(*runs):
    return SimpleNamespace(stopping=_FakeStopEvent(runs))


def _asset(name):
    frame = cv2.imread(str(reconnect.ROOT / "assets" / name), cv2.IMREAD_COLOR)
    if frame is None:
        raise AssertionError(f"测试素材不存在: {name}")
    return frame


class ReconnectTest(unittest.TestCase):
    def setUp(self):
        self._saved_state = copy.deepcopy(reconnect._state)
        self._focus_patch = patch.object(
            reconnect, "_focus_game_for_flow", return_value=(True, "已前置"))
        self._focus_mock = self._focus_patch.start()
        login_overlay.reset_state()
        reconnect._state.clear()
        reconnect._state.update({
            "enabled": True,
            "server": reconnect.DEFAULT_SERVER,
            "server_clicks": 0,
            "last_server_click": None,
            "channel": reconnect.DEFAULT_CHANNEL,
            "account": reconnect.DEFAULT_ACCOUNT,
            "account_clicks": 0,
            "last_account_click": None,
            "channel_clicks": 0,
            "last_channel_click": None,
            "channel_confirm_clicks": 0,
            "last_channel_confirm_click": None,
            "start_clicks": 0,
            "last_start_click": None,
            "last_score": 0.0,
            "last_box": None,
            "clicks": 0,
            "last_click": None,
            "error": "",
            "flow_active": False,
            "flow_started_at": None,
            "flow_finished_at": None,
            "abnormal": False,
            "hp_missing_since": None,
            "retry_at": None,
            "retry_count": 0,
            "steps": reconnect._new_steps(),
        })

    def tearDown(self):
        self._focus_patch.stop()
        login_overlay.reset_state()
        reconnect._state.clear()
        reconnect._state.update(self._saved_state)

    def test_template_matches_disconnect_dialog(self):
        frame = _asset("error.png")
        match = reconnect.match_disconnect(frame)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.99)
        self.assertLessEqual(abs(x - reconnect.DIALOG_BOX[0]), 2)
        self.assertLessEqual(abs(y - reconnect.DIALOG_BOX[1]), 2)
        self.assertEqual((width, height), (340, 205))
        self.assertEqual(scale, 1.0)

    def test_other_prelogin_pages_do_not_match_disconnect_dialog(self):
        for name in ("login_background.png", "server.png", "select_channel.png"):
            with self.subTest(name=name):
                self.assertIsNone(reconnect.match_disconnect(_asset(name)))

    def test_unrelated_frame_does_not_match(self):
        frame = np.zeros((320, 420, 3), dtype="uint8")
        self.assertIsNone(reconnect.match_disconnect(frame))

    def test_page_templates_separate_server_and_channel_pages(self):
        server = _asset("server.png")
        channel = _asset("select_channel.png")
        char = _asset("select_char.png")
        login = _asset("login_background.png")
        error = _asset("error.png")

        self.assertIsNotNone(reconnect.match_server_page(server))
        self.assertIsNone(reconnect.match_channel_page(server))
        self.assertIsNone(reconnect.match_server_page(channel))
        self.assertIsNotNone(reconnect.match_channel_page(channel))
        self.assertIsNotNone(reconnect.match_char_page(char))
        changed = channel.copy()
        # 世界名和频道人数会变，页面仍应识别为频道选择。
        changed[316:350, 540:720] = 0
        for x in range(510, 850, 40):
            for y in range(365, 540, 12):
                cv2.rectangle(changed, (x, y), (x + 18, y + 5),
                              (0, 0, 255), -1)
        self.assertIsNone(reconnect.match_server_page(changed))
        self.assertIsNotNone(reconnect.match_channel_page(changed))
        for name, frame in (
            ("error", error), ("login", login),
            ("server", server), ("channel", channel), ("char", char),
        ):
            with self.subTest(name=name):
                self.assertFalse(reconnect.is_game_frame(frame))

    def test_char_template_ignores_other_pages(self):
        for name in ("error.png", "login_background.png", "server.png",
                     "select_channel.png"):
            with self.subTest(name=name):
                self.assertIsNone(reconnect.match_char_page(_asset(name)))

    def test_status_exposes_five_named_steps(self):
        with (
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.status()
        self.assertEqual(
            [step["label"] for step in data["steps"]],
            ["服务器错误", "账号登录", "选择服务器", "选择频道", "开始游戏"],
        )
        self.assertTrue(all(step["state"] == "pending" for step in data["steps"]))

    def test_enabled_flag_defaults_off_and_can_be_toggled(self):
        self.assertFalse(DEFAULT_RECONNECT_ENABLED)
        reconnect._state["enabled"] = DEFAULT_RECONNECT_ENABLED
        with (
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.status()
            self.assertFalse(data["enabled"])
            self.assertEqual(data["server"], "蓝蜗牛")
            self.assertEqual(data["channel"], 1)
            self.assertEqual(data["account"], 1)
            data = reconnect.set_enabled(False)
            self.assertFalse(data["enabled"])
            data = reconnect.set_enabled(True)
            self.assertTrue(data["enabled"])

    def test_disabling_reconnect_clears_visible_steps(self):
        reconnect._state["flow_active"] = True
        reconnect._state["steps"] = reconnect._new_steps()
        for step in reconnect._state["steps"]:
            step["state"] = "success"
        with (
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.set_enabled(False)
        self.assertFalse(data["enabled"])
        self.assertFalse(data["flow_active"])
        self.assertTrue(all(step["state"] == "pending"
                            for step in data["steps"]))

    def test_server_setting_validates_and_persists(self):
        with (
            patch.object(botconfig, "load_cfg", return_value={}),
            patch.object(botconfig, "save_cfg") as save,
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.set_server("蘑菇仔")
        self.assertEqual(data["server"], "蘑菇仔")
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0]["reconnect_server"], "蘑菇仔")
        with self.assertRaises(ValueError):
            reconnect.set_server("不存在")

    def test_channel_setting_validates_and_persists(self):
        with (
            patch.object(botconfig, "load_cfg", return_value={}),
            patch.object(botconfig, "save_cfg") as save,
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.set_channel(12)
        self.assertEqual(data["channel"], 12)
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0]["reconnect_channel"], 12)
        for bad in (0, 21, True, "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reconnect.set_channel(bad)

    def test_account_setting_validates_and_persists(self):
        with (
            patch.object(botconfig, "load_cfg", return_value={}),
            patch.object(botconfig, "save_cfg") as save,
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.set_account(3)
        self.assertEqual(data["account"], 3)
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0]["reconnect_account"], 3)
        for bad in (0, 6, True, "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reconnect.set_account(bad)

    def test_server_coordinates_are_normalized(self):
        self.assertEqual(set(reconnect.SERVER_POINTS), set(reconnect.SERVER_NAMES))
        for name, (x, y) in reconnect.SERVER_POINTS.items():
            with self.subTest(name=name):
                self.assertTrue(0.0 < x < 1.0)
                self.assertTrue(0.0 < y < 1.0)

    def test_channel_coordinates_cover_one_to_twenty(self):
        self.assertEqual(set(reconnect.CHANNEL_POINTS),
                         set(range(1, 21)))
        for number, (x, y) in reconnect.CHANNEL_POINTS.items():
            with self.subTest(number=number):
                self.assertTrue(0.0 < x < 1.0)
                self.assertTrue(0.0 < y < 1.0)

    def test_status_and_set_routes_are_wired(self):
        with patch.object(status_route.reconnect, "status",
                          return_value={"enabled": True}):
            response = asyncio.run(status_route.reconnect_status())
        self.assertEqual(response.status_code, 200)
        self.assertTrue(json.loads(response.body)["enabled"])

        with patch.object(status_route.reconnect, "configure",
                          return_value={"enabled": False}) as configure:
            response = asyncio.run(status_route.reconnect_set({"enabled": False}))
        configure.assert_called_once_with(enabled=False, server=None, channel=None, account=None)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(json.loads(response.body)["enabled"])

        with patch.object(status_route.reconnect, "configure",
                          return_value={"server": "蘑菇仔"}) as configure:
            response = asyncio.run(
                status_route.reconnect_set({"server": "蘑菇仔"}))
        configure.assert_called_once_with(
            enabled=None, server="蘑菇仔", channel=None, account=None)
        self.assertEqual(json.loads(response.body)["server"], "蘑菇仔")

        with patch.object(status_route.reconnect, "configure",
                          return_value={"channel": 20}) as configure:
            response = asyncio.run(
                status_route.reconnect_set({"channel": 20}))
        configure.assert_called_once_with(
            enabled=None, server=None, channel=20, account=None)
        self.assertEqual(json.loads(response.body)["channel"], 20)

        with patch.object(status_route.reconnect, "configure",
                          return_value={"account": 3}) as configure:
            response = asyncio.run(
                status_route.reconnect_set({"account": 3}))
        configure.assert_called_once_with(
            enabled=None, server=None, channel=None, account=3)
        self.assertEqual(json.loads(response.body)["account"], 3)

        with patch.object(status_route.reconnect, "configure",
                          side_effect=ValueError("服务器无效")):
            bad = asyncio.run(status_route.reconnect_set({"server": "bad"}))
        self.assertEqual(bad.status_code, 400)
        self.assertFalse(json.loads(bad.body)["ok"])

    def test_frontend_renders_step_control(self):
        html = (_ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="reconnectAuto"', html)
        self.assertIn('id="reconnectServer"', html)
        self.assertIn('option value="蓝蜗牛"', html)
        self.assertIn('option value="红螃蟹"', html)
        self.assertIn('id="reconnectChannel"', html)
        self.assertIn('<option value="1">1</option>', html)
        self.assertIn('<option value="20">20</option>', html)
        self.assertIn('id="reconnectAccount"', html)
        self.assertIn('<option value="1">第 1 个</option>', html)
        self.assertIn('<option value="5">第 5 个</option>', html)
        self.assertIn("/api/reconnect/set", html)
        self.assertIn("{ account: selected }", html)
        self.assertIn('id="reconnectSteps"', html)
        self.assertIn('type="checkbox">断线重连', html)
        self.assertIn("/api/reconnect/status", html)
        self.assertIn("/api/reconnect/set", html)
        self.assertIn("重连完成 · 已进入游戏", html)
        self.assertIn("秒后从头重试", html)
        self.assertIn('id="reconnectHpTimer"', html)
        self.assertIn("s 后开始检测", html)
        self.assertIn("body.no-hp #navHudMask", html)
        self.assertIn('reconnectSteps.style.display = s.enabled ? "" : "none"', html)
        self.assertIn(".lierow > span:last-child { margin-left: auto;", html)

    def test_click_point_is_confirm_center(self):
        match = (0.99, 100, 120, 340, 205, 1.0)
        with (
            patch.object(reconnect, "_screen_point",
                         return_value=(700, 500)) as screen_point,
            patch.object(partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            route = reconnect._click_confirm(object(), match)

        screen_point.assert_called_once()
        self.assertEqual(screen_point.call_args.args[1:], (270.0, 286.0))
        click.assert_called_once()
        self.assertEqual(click.call_args.args[0], (700, 500))
        self.assertEqual(click.call_args.args[1], "reconnect-confirm")
        self.assertEqual(click.call_args.kwargs["frame_point"], (270.0, 286.0))
        self.assertEqual(route, "hid")
        self.assertEqual(reconnect._state["clicks"], 1)
        self.assertIsNotNone(reconnect._state["last_click"])

    def test_click_server_uses_normalized_coordinate(self):
        frame = np.zeros((768, 1366, 3), dtype="uint8")
        with (
            patch.object(reconnect, "_screen_point",
                         return_value=(700, 500)) as screen_point,
            patch.object(partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            route = reconnect._click_server(frame, "蓝蜗牛")
        self.assertEqual(route, "hid")
        screen_point.assert_called_once()
        self.assertAlmostEqual(screen_point.call_args.args[1], 496.0, places=1)
        self.assertAlmostEqual(screen_point.call_args.args[2], 168.0, places=1)
        click.assert_called_once()
        self.assertEqual(click.call_args.args[0], (700, 500))
        self.assertEqual(click.call_args.args[1], "reconnect-server")
        self.assertEqual(reconnect._state["server_clicks"], 1)
        self.assertIsNotNone(reconnect._state["last_server_click"])

    def test_click_channel_uses_twenty_tile_coordinates(self):
        frame = np.zeros((768, 1366, 3), dtype="uint8")
        with (
            patch.object(reconnect, "_screen_point",
                         return_value=(700, 500)) as screen_point,
            patch.object(partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            route = reconnect._click_channel(frame, 20)
        self.assertEqual(route, "hid")
        screen_point.assert_called_once()
        self.assertAlmostEqual(screen_point.call_args.args[1], 834.0, places=1)
        self.assertAlmostEqual(screen_point.call_args.args[2], 504.0, places=1)
        click.assert_called_once()
        self.assertEqual(click.call_args.args[1], "reconnect-channel")
        self.assertEqual(reconnect._state["channel_clicks"], 1)
        self.assertIsNotNone(reconnect._state["last_channel_click"])

    def test_click_channel_confirm_uses_fixed_button_coordinate(self):
        frame = np.zeros((768, 1366, 3), dtype="uint8")
        with (
            patch.object(reconnect, "_screen_point",
                         return_value=(900, 500)) as screen_point,
            patch.object(partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            route = reconnect._click_channel_confirm(frame)
        self.assertEqual(route, "hid")
        screen_point.assert_called_once()
        self.assertAlmostEqual(screen_point.call_args.args[1], 831.0, places=1)
        self.assertAlmostEqual(screen_point.call_args.args[2], 338.0, places=1)
        click.assert_called_once()
        self.assertEqual(click.call_args.args[1], "reconnect-channel-confirm")
        self.assertEqual(reconnect._state["channel_confirm_clicks"], 1)

    def test_click_start_game_uses_fixed_button_coordinate(self):
        frame = np.zeros((768, 1366, 3), dtype="uint8")
        with (
            patch.object(reconnect, "_screen_point",
                         return_value=(1000, 400)) as screen_point,
            patch.object(partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            route = reconnect._click_start_game(frame)
        self.assertEqual(route, "hid")
        screen_point.assert_called_once()
        self.assertAlmostEqual(screen_point.call_args.args[1], 1015.0, places=1)
        self.assertAlmostEqual(screen_point.call_args.args[2], 282.0, places=1)
        click.assert_called_once()
        self.assertEqual(click.call_args.args[1], "reconnect-start-game")
        self.assertEqual(reconnect._state["start_clicks"], 1)

    def test_stop_bot_uses_disconnect_source(self):
        with (
            patch.object(botrun.game_bot, "snapshot",
                         return_value=({"on": True}, {})),
            patch.object(botrun.game_bot, "set_on") as setter,
        ):
            self.assertTrue(reconnect._stop_bot())
        setter.assert_called_once_with(False, save=True, source="disconnect")

        with (
            patch.object(botrun.game_bot, "snapshot",
                         return_value=({"on": False}, {})),
            patch.object(botrun.game_bot, "set_on") as setter,
        ):
            self.assertFalse(reconnect._stop_bot())
        setter.assert_not_called()

    def test_report_step_requires_previous_step_success(self):
        reconnect._state["flow_active"] = True
        self.assertFalse(reconnect.report_step("account_login", "running", "x"))
        reconnect._set_step("error_dialog", "success", "first done")
        self.assertTrue(reconnect.report_step("account_login", "running", "x"))

    def test_failure_schedules_retry_after_ten_seconds(self):
        now = time.time()
        with patch.object(reconnect.time, "time", return_value=now):
            reconnect._set_step("server_select", "failed", "点击失败")
            self.assertEqual(reconnect._state["retry_at"], now + 10.0)
            self.assertEqual(reconnect._state["retry_count"], 1)
            self.assertFalse(reconnect.report_step(
                "server_select", "success", "迟到结果"))
            self.assertTrue(reconnect.is_retrying())
            data = reconnect.status()
            self.assertTrue(data["retrying"])
            self.assertAlmostEqual(data["retry_in_s"], 10.0, places=1)

    def test_retry_restarts_flow_from_first_step(self):
        now = time.time()
        reconnect._state["flow_active"] = True
        with patch.object(reconnect.time, "time", return_value=now):
            reconnect._set_step("channel_select", "failed", "识别失败")
            self.assertEqual(reconnect._check_retry(), "wait")
        with patch.object(reconnect.time, "time", return_value=now + 11.0):
            self.assertEqual(reconnect._check_retry(), "restarted")
        self.assertIsNone(reconnect._state["retry_at"])
        self.assertFalse(reconnect._state["flow_active"])
        self.assertTrue(all(step["state"] == "pending"
                            for step in reconnect._state["steps"]))
        self.assertEqual(reconnect._state["retry_count"], 1)

    def test_loop_does_not_snapshot_while_waiting_for_retry(self):
        reconnect._state["abnormal"] = True
        reconnect._state["retry_at"] = time.time() + 10.0
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot") as snapshot,
            patch.object(reconnect, "match_disconnect") as match,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        snapshot.assert_not_called()
        match.assert_not_called()

    def test_running_hp_loss_with_bot_off_does_not_enter_abnormal(self):
        reconnect._state["abnormal"] = False
        worker = _fake_worker(False, False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(reconnect, "_hp_valid", side_effect=[True, False]),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_enter_abnormal") as enter,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()
        enter.assert_not_called()
        self.assertFalse(reconnect.is_abnormal())
        self.assertIsNone(reconnect.status()["hp_missing_since"])

    def test_disabling_clears_retry_timer(self):
        reconnect._state["retry_at"] = time.time() + 10.0
        reconnect._state["retry_count"] = 3
        with (
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.set_enabled(False)
        self.assertFalse(data["retrying"])
        self.assertIsNone(reconnect._state["retry_at"])
        self.assertEqual(reconnect._state["retry_count"], 0)

    def test_verify_error_to_login_requires_both_pages(self):
        cases = (
            ((1.0, 10, 20, 340, 205, 1.0), True, 77, False),
            (None, False, 0, False),
            (None, True, 0, False),
            (None, True, 77, True),
        )
        with (
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect.time, "sleep"),
        ):
            for dialog, background, hwnd, expected in cases:
                with (
                    self.subTest(dialog=dialog, background=background, hwnd=hwnd),
                    patch.object(reconnect, "match_disconnect",
                                 return_value=dialog),
                    patch.object(reconnect.login_overlay,
                                 "is_login_background",
                                 return_value=background),
                    patch.object(reconnect.login_overlay,
                                 "login_hwnd", return_value=hwnd),
                ):
                    ok, _detail = reconnect._verify_error_to_login(timeout=0)
                    self.assertEqual(ok, expected)

    def test_verify_server_to_channel_requires_both_pages(self):
        cases = (
            ((1.0, 0, 0, 452, 252, 1.0),
             (1.0, 0, 0, 148, 56, 1.0), False),
            (None, (1.0, 0, 0, 148, 56, 1.0), False),
            ((1.0, 0, 0, 452, 252, 1.0), None, True),
        )
        with (
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect.time, "sleep"),
        ):
            for channel, server, expected in cases:
                with (
                    self.subTest(channel=channel, server=server),
                    patch.object(reconnect, "match_channel_page",
                                 return_value=channel),
                    patch.object(reconnect, "match_server_page",
                                 return_value=server),
                ):
                    ok, _detail = reconnect._verify_server_to_channel(timeout=0)
                    self.assertEqual(ok, expected)

    def test_verify_channel_to_char_requires_both_pages(self):
        cases = (
            ((1.0, 0, 0, 452, 252, 1.0), None, False),
            (None, None, False),
            (None, (1.0, 0, 0, 1366, 768, 1.0), True),
        )
        with (
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect.time, "sleep"),
        ):
            for channel, char, expected in cases:
                with (
                    self.subTest(channel=channel, char=char),
                    patch.object(reconnect, "match_channel_page",
                                 return_value=channel),
                    patch.object(reconnect, "match_char_page",
                                 return_value=char),
                ):
                    ok, _detail = reconnect._verify_channel_to_char(timeout=0)
                    self.assertEqual(ok, expected)

    def test_verify_char_to_game_requires_hp_back(self):
        with (
            patch.object(reconnect, "_hp_valid", side_effect=[False, True]),
            patch.object(reconnect.time, "sleep"),
        ):
            ok, detail = reconnect._verify_char_to_game(timeout=0)
            self.assertFalse(ok)
            self.assertIn("血条", detail)
            ok, detail = reconnect._verify_char_to_game(timeout=0)
            self.assertTrue(ok)
            self.assertIn("血条", detail)

    def test_hp_valid_requires_fresh_measured_hp(self):
        saved = copy.deepcopy(statusbars.bar_state)
        now = time.time()
        try:
            with statusbars.bar_lock:
                statusbars.bar_state["valid"] = {
                    "hp": True, "mp": True, "exp": True}
                statusbars.bar_state["values"] = {
                    "hp": 90.0, "mp": 80.0, "exp": 0.0}
                statusbars.bar_state["updated"] = now
            with patch.object(reconnect.time, "time", return_value=now + 1.0):
                self.assertTrue(reconnect._hp_valid())
            with patch.object(
                    reconnect.time, "time",
                    return_value=now + reconnect.HP_STATE_FRESH_S + 0.1):
                self.assertFalse(reconnect._hp_valid())
            with statusbars.bar_lock:
                statusbars.bar_state["valid"]["hp"] = False
            with patch.object(reconnect.time, "time", return_value=now + 1.0):
                self.assertFalse(reconnect._hp_valid())
        finally:
            with statusbars.bar_lock:
                statusbars.bar_state.clear()
                statusbars.bar_state.update(saved)

    def test_hp_active_needs_recent_measured_hp(self):
        saved = copy.deepcopy(statusbars.bar_state)
        now = time.time()
        try:
            with statusbars.bar_lock:
                statusbars.bar_state["valid_at"] = {
                    "hp": 0.0, "mp": 0.0, "exp": 0.0}
            self.assertFalse(statusbars.hp_active(now=now))
            with statusbars.bar_lock:
                statusbars.bar_state["valid_at"]["hp"] = now
            self.assertTrue(statusbars.hp_active(now=now + 1.0))
            self.assertFalse(statusbars.hp_active(
                now=now + statusbars.HP_ACTIVE_GRACE_S + 0.1))
        finally:
            with statusbars.bar_lock:
                statusbars.bar_state.clear()
                statusbars.bar_state.update(saved)

    def test_track_pages_clicks_selected_server_then_channel_and_confirm(self):
        frame = object()
        reconnect._state["flow_active"] = True
        reconnect._state["server"] = "蘑菇仔"
        reconnect._state["steps"] = reconnect._new_steps()
        reconnect._set_step("error_dialog", "success", "first done")
        reconnect._set_step("account_login", "success", "second done")

        with (
            patch.object(reconnect, "match_channel_page", return_value=None),
            patch.object(reconnect, "match_login_header",
                         return_value=(1.0, 0, 0, 148, 56, 1.0)),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_click_server",
                         return_value="hid") as click_server,
            patch.object(reconnect, "_verify_server_to_channel",
                         return_value=(True, "已进入频道选择界面")),
        ):
            reconnect._track_pages(frame)
        click_server.assert_called_once_with(frame, "蘑菇仔")
        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["server_select"], "success")
        self.assertEqual(states["channel_select"], "running")

        with (
            patch.object(reconnect, "match_channel_page",
                         return_value=(1.0, 470, 306, 452, 252, 1.0)),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_click_channel",
                         return_value="hid") as click_channel,
            patch.object(reconnect, "_click_channel_confirm",
                         return_value="hid") as click_confirm,
            patch.object(reconnect, "_verify_channel_to_char",
                         return_value=(True, "已进入角色选择页")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._track_pages(frame)
        click_channel.assert_called_once_with(frame, 1)
        click_confirm.assert_called_once_with(frame)
        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["channel_select"], "success")
        self.assertEqual(states["start_game"], "running")
        self.assertTrue(reconnect._state["flow_active"])

    def test_track_pages_starts_from_server_page_without_prior_flow(self):
        frame = object()
        with (
            patch.object(reconnect, "match_channel_page", return_value=None),
            patch.object(reconnect, "match_server_page",
                         return_value=(1.0, 0, 0, 148, 56, 1.0)),
            patch.object(reconnect, "match_login_header",
                         return_value=(1.0, 0, 0, 148, 56, 1.0)),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_click_server",
                         return_value="hid") as click_server,
            patch.object(reconnect, "_verify_server_to_channel",
                         return_value=(True, "已进入频道选择界面")),
        ):
            reconnect._track_pages(frame)

        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["error_dialog"], "success")
        self.assertEqual(states["account_login"], "success")
        self.assertEqual(states["server_select"], "success")
        self.assertEqual(states["channel_select"], "running")
        self.assertTrue(reconnect._state["flow_active"])
        click_server.assert_called_once_with(frame, reconnect.DEFAULT_SERVER)

    def test_track_pages_starts_from_channel_page_and_reaches_char_page(self):
        channel = (1.0, 470, 306, 452, 252, 1.0)
        frame = object()
        with (
            patch.object(reconnect, "match_channel_page", return_value=channel),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_click_channel",
                         return_value="hid") as click_channel,
            patch.object(reconnect, "_click_channel_confirm",
                         return_value="hid") as click_confirm,
            patch.object(reconnect, "_verify_channel_to_char",
                         return_value=(True, "已进入角色选择页")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._track_pages(frame)

        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["error_dialog"], "success")
        self.assertEqual(states["account_login"], "success")
        self.assertEqual(states["server_select"], "success")
        self.assertEqual(states["channel_select"], "success")
        self.assertEqual(states["start_game"], "running")
        self.assertTrue(reconnect._state["flow_active"])
        click_channel.assert_called_once_with(frame, 1)
        click_confirm.assert_called_once_with(frame)

    def test_track_pages_clicks_start_game_on_char_page(self):
        frame = object()
        char = (1.0, 0, 0, 1366, 768, 1.0)
        with (
            patch.object(reconnect, "match_channel_page", return_value=None),
            patch.object(reconnect, "match_char_page", return_value=char),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_click_start_game",
                         return_value="hid") as click_start,
            patch.object(reconnect, "_verify_char_to_game",
                         return_value=(True, "已进入游戏")),
        ):
            reconnect._track_pages(frame)

        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["channel_select"], "success")
        self.assertEqual(states["start_game"], "success")
        self.assertFalse(reconnect._state["flow_active"])
        click_start.assert_called_once_with(frame)

    def test_track_pages_recognizes_login_page_independently(self):
        with (
            patch.object(reconnect, "match_channel_page", return_value=None),
            patch.object(reconnect, "match_server_page", return_value=None),
            patch.object(reconnect.login_overlay, "is_login_background",
                         return_value=True),
            patch.object(reconnect.login_overlay, "login_hwnd", return_value=77),
        ):
            reconnect._track_pages(object())

        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["error_dialog"], "success")
        self.assertEqual(states["account_login"], "running")
        self.assertEqual(states["server_select"], "pending")
        self.assertTrue(reconnect._state["flow_active"])

    def test_track_pages_recognizes_error_page_independently(self):
        dialog = (0.99, 520, 255, 340, 205, 1.0)
        with (
            patch.object(reconnect, "match_channel_page", return_value=None),
            patch.object(reconnect, "match_server_page", return_value=None),
            patch.object(reconnect.login_overlay, "is_login_background",
                         return_value=False),
        ):
            reconnect._track_pages(object(), dialog)

        states = {s["key"]: s["state"] for s in reconnect._state["steps"]}
        self.assertEqual(states["error_dialog"], "running")
        self.assertEqual(states["account_login"], "pending")
        self.assertTrue(reconnect._state["flow_active"])

    def test_loop_stops_bot_before_click_and_requires_transition(self):
        events = []
        bot_on = [True]
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        reconnect._state["abnormal"] = True

        def stop():
            bot_on[0] = False
            events.append("stop")
            return True

        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect, "_bot_on", side_effect=lambda: bot_on[0]),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect, "match_disconnect", return_value=match),
            patch.object(reconnect, "_stop_bot", side_effect=stop),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_screen_point", return_value=(300, 400)),
            patch.object(partyinvite, "click_point",
                         side_effect=lambda *a, **k: events.append("click")),
            patch.object(reconnect, "_verify_error_to_login",
                         return_value=(True, "已切换到登录界面")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(events, ["stop", "click"])
        self.assertEqual(reconnect._state["clicks"], 1)
        self.assertEqual(reconnect._state["steps"][0]["state"], "success")
        self.assertTrue(reconnect._state["flow_active"])

    def test_loop_focuses_game_before_snapshot(self):
        events = []
        self._focus_mock.side_effect = (
            lambda: events.append("focus") or (True, "已前置"))
        reconnect._state["abnormal"] = True
        with (
            patch.object(reconnect, "_worker", _fake_worker(False, True)),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(
                reconnect.screen.grabber, "snapshot",
                side_effect=lambda: events.append("snapshot") or object()),
            patch.object(reconnect, "match_disconnect", return_value=None),
            patch.object(reconnect, "_track_pages"),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()
        self.assertEqual(events[:2], ["focus", "snapshot"])

    def test_loop_does_not_click_when_bot_is_still_on(self):
        events = []
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        reconnect._state["abnormal"] = True
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=True),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect, "match_disconnect", return_value=match),
            patch.object(reconnect, "_stop_bot",
                         side_effect=lambda: events.append("stop")),
            patch.object(partyinvite, "click_point",
                         side_effect=lambda *a, **k: events.append("click")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(events, ["stop"])
        self.assertEqual(reconnect._state["steps"][0]["state"], "failed")
        self.assertIn("挂机仍处于开启状态", reconnect._state["error"])

    def test_uipi_block_still_stops_bot_without_click(self):
        events = []
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        reconnect._state["abnormal"] = True
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect, "match_disconnect", return_value=match),
            patch.object(reconnect, "_stop_bot",
                         side_effect=lambda: events.append("stop")),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=True),
            patch.object(partyinvite, "_uipi_error_message",
                         return_value="权限不足"),
            patch.object(partyinvite, "click_point",
                         side_effect=lambda *a, **k: events.append("click")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(events, ["stop"])
        self.assertEqual(reconnect._state["error"], "权限不足")
        self.assertEqual(reconnect._state["steps"][0]["state"], "failed")

    def test_loop_does_not_snapshot_when_disabled(self):
        reconnect._state["enabled"] = False
        reconnect._state["abnormal"] = True
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot") as snapshot,
            patch.object(reconnect, "_stop_bot") as stop,
            patch.object(partyinvite, "click_point") as click,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        snapshot.assert_not_called()
        stop.assert_not_called()
        click.assert_not_called()

    def test_loop_runs_when_enabled_even_if_bot_is_off(self):
        events = []
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        reconnect._state["abnormal"] = True
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect, "match_disconnect", return_value=match),
            patch.object(reconnect, "_stop_bot",
                         side_effect=lambda: events.append("stop")),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_screen_point", return_value=(300, 400)),
            patch.object(partyinvite, "click_point",
                         side_effect=lambda *a, **k: events.append("click")),
            patch.object(reconnect, "_verify_error_to_login",
                         return_value=(True, "已切换到登录界面")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(events, ["stop", "click"])
        self.assertEqual(reconnect._state["steps"][0]["state"], "success")

    def test_initial_missing_hp_enters_abnormal_without_waiting_or_bot(self):
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(reconnect, "_hp_valid", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot", return_value=object()) as snapshot,
            patch.object(reconnect, "match_disconnect", return_value=None),
            patch.object(reconnect, "_track_pages"),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()
        self.assertTrue(reconnect.is_abnormal())
        snapshot.assert_called_once()

    def test_loop_waits_ten_seconds_of_missing_hp_before_abnormal(self):
        worker = _fake_worker(False, False, False, False, True)
        snapshots = []
        clock = [100.0, 105.0, 110.0]

        def monotonic():
            return clock.pop(0) if clock else 110.0

        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=True),
            patch.object(reconnect, "_hp_valid", side_effect=[True, False, False, False]),
            patch.object(reconnect.time, "monotonic", side_effect=monotonic),
            patch.object(reconnect.screen.grabber, "snapshot",
                         side_effect=lambda: snapshots.append(1) or object()),
            patch.object(reconnect, "match_disconnect", return_value=None),
            patch.object(reconnect, "_track_pages"),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(len(snapshots), 1)
        self.assertTrue(reconnect._state["abnormal"])

    def test_loop_normal_mode_with_hp_never_snapshots(self):
        worker = _fake_worker(False, False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_hp_valid", return_value=True),
            patch.object(reconnect.screen.grabber, "snapshot") as snapshot,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        snapshot.assert_not_called()
        self.assertFalse(reconnect._state["abnormal"])

    def test_loop_exposes_hp_missing_countdown_before_abnormal(self):
        worker = _fake_worker(False, False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_bot_on", return_value=True),
            patch.object(reconnect, "_hp_valid", side_effect=[True, False]),
            patch.object(reconnect.time, "monotonic", return_value=100.0),
            patch.object(reconnect.screen.grabber, "snapshot") as snapshot,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        snapshot.assert_not_called()
        self.assertEqual(reconnect._state["hp_missing_since"], 100.0)
        self.assertFalse(reconnect._state["abnormal"])
        with (
            patch.object(reconnect.time, "monotonic", return_value=104.0),
            patch.object(reconnect, "_bot_on", return_value=False),
            patch.object(partyinvite, "input_route", return_value="hid"),
        ):
            data = reconnect.status()
        self.assertTrue(data["enabled"])
        self.assertEqual(data["hp_missing_for_s"], 4.0)
        self.assertEqual(data["hp_abnormal_in_s"], 6.0)
        self.assertEqual(data["abnormal_threshold_s"], 10.0)

    def test_loop_hp_back_completes_flow_and_leaves_abnormal(self):
        reconnect._state["abnormal"] = True
        reconnect._state["flow_active"] = True
        reconnect._state["steps"] = reconnect._new_steps()
        reconnect._set_step("error_dialog", "running", "已识别服务器错误弹窗")
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect, "_hp_valid", return_value=True),
            patch.object(reconnect.screen.grabber, "snapshot") as snapshot,
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        snapshot.assert_not_called()
        self.assertFalse(reconnect._state["abnormal"])
        self.assertFalse(reconnect._state["flow_active"])
        self.assertTrue(all(step["state"] == "success"
                            for step in reconnect._state["steps"]))


class ReconnectFocusTest(unittest.TestCase):
    def setUp(self):
        self._saved_state = copy.deepcopy(reconnect._state)
        reconnect._state.clear()
        reconnect._state.update({
            "enabled": True,
            "focus_ok": False,
            "focus_msg": "",
            "last_focus": None,
            "error": "",
            "steps": reconnect._new_steps(),
            "hp_missing_since": None,
        })

    def tearDown(self):
        reconnect._state.clear()
        reconnect._state.update(self._saved_state)

    def test_focus_game_uses_bring_to_front_and_throttles(self):
        with patch.object(
            reconnect.window, "bring_to_front",
            return_value=(True, "已前置"),
        ) as focus:
            ok, msg = reconnect._focus_game_for_flow()
            ok2, _msg2 = reconnect._focus_game_for_flow()
        self.assertTrue(ok)
        self.assertEqual(msg, "已前置")
        self.assertTrue(ok2)
        focus.assert_called_once()
        self.assertTrue(reconnect._state["focus_ok"])

    def test_focus_failure_is_visible_in_status(self):
        with patch.object(
            reconnect.window, "bring_to_front",
            return_value=(False, "前置被拒绝"),
        ):
            ok, msg = reconnect._focus_game_for_flow(force=True)
        self.assertFalse(ok)
        self.assertEqual(msg, "前置被拒绝")
        self.assertIn("前置被拒绝", reconnect.status()["error"])
if __name__ == "__main__":
    unittest.main()
