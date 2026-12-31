# -*- coding: utf-8 -*-
"""游戏内切换频道：模板、坐标、配置、接口和前端接线测试。

测试只使用截图和替身输入，不操作真实游戏、HID 或用户配置。
"""
import copy
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-channel-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from bot import config as botconfig  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from runtime import channelswitch  # noqa: E402
from web.routes import channelswitch as route  # noqa: E402


def _image(name):
    image = cv2.imread(str(ASSETS / name), cv2.IMREAD_COLOR)
    if image is None:
        raise AssertionError(f"测试图片不存在: {ASSETS / name}")
    return image


class ChannelSwitchTest(unittest.TestCase):
    def setUp(self):
        with channelswitch._lock:
            self._state = copy.deepcopy(channelswitch._state)
        with channelswitch._lock:
            channelswitch._state.clear()
            channelswitch._state.update({
                "channel": 1,
                "human_mouse": True,
                "busy": False,
                "last_action": "",
                "last_score": 0.0,
                "last_box": None,
                "clicks": 0,
                "last_click": None,
                "error": "",
            })

    def tearDown(self):
        with channelswitch._lock:
            channelswitch._state.clear()
            channelswitch._state.update(self._state)

    def test_templates_match_original_screenshots(self):
        cases = (
            (channelswitch.match_menu_button, "channel_button_frame.png",
             (1771, 1095, 129, 57)),
            (channelswitch.match_game_menu, "channel_menu_frame.png",
             (1759, 780, 151, 297)),
            (channelswitch.match_channel_dialog, "channel_dialog_frame.png",
             (688, 423, 672, 307)),
        )
        for match_func, name, expected in cases:
            with self.subTest(name=name):
                match = match_func(_image(name))
                self.assertIsNotNone(match)
                self.assertEqual(
                    (match[1], match[2], match[3], match[4]), expected)
                self.assertGreater(match[0], 0.99)

    def test_templates_match_1366x768_scaled_frames(self):
        cases = (
            (channelswitch.match_menu_button, "channel_button_frame.png",
             (1181, 730, 86, 38)),
            (channelswitch.match_game_menu, "channel_menu_frame.png",
             (1173, 520, 100, 198)),
            (channelswitch.match_channel_dialog, "channel_dialog_frame.png",
             (459, 282, 448, 205)),
        )
        for match_func, name, expected in cases:
            with self.subTest(name=name):
                frame = cv2.resize(
                    _image(name), (1366, 768), interpolation=cv2.INTER_AREA)
                match = match_func(frame)
                self.assertIsNotNone(match)
                self.assertEqual((match[1], match[2], match[3], match[4]),
                                 expected)
                self.assertAlmostEqual(match[5], 2.0 / 3.0)
                self.assertGreater(match[0], 0.97)

    def test_dialog_template_masks_variable_parts(self):
        raw = cv2.imread(
            str(ROOT / "assets" / "channel_dialog_template.png"),
            cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(raw)
        self.assertEqual(int(raw[60, 50, 3]), 0)
        self.assertEqual(int(raw[110, 167, 3]), 0)
        self.assertEqual(int(raw[285, 500, 3]), 255)

    def test_wrong_template_does_not_match(self):
        blank = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.assertIsNone(channelswitch.match_menu_button(blank))
        self.assertIsNone(channelswitch.match_channel_dialog(blank))

    def test_menu_match_accepts_floor_rounded_width_at_1366(self):
        raw = cv2.imread(
            str(ROOT / "assets" / "channel_menu_template.png"),
            cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(raw)
        # 151 * 2/3 = 100.67：游戏实际控件可能落在 100 px，而旧实现只试 101 px。
        width = int(np.floor(raw.shape[1] * 2.0 / 3.0))
        height = int(round(raw.shape[0] * 2.0 / 3.0))
        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        alpha = cv2.resize(
            raw[:, :, 3], (width, height), interpolation=cv2.INTER_NEAREST) > 0
        crop = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        region = frame[100:100 + height, 200:200 + width, 0]
        region[alpha] = crop[alpha]
        frame[100:100 + height, 200:200 + width, 1] = frame[
            100:100 + height, 200:200 + width, 0]
        frame[100:100 + height, 200:200 + width, 2] = frame[
            100:100 + height, 200:200 + width, 0]

        match = channelswitch.match_game_menu(frame)

        self.assertIsNotNone(match)
        self.assertEqual((match[1], match[2], match[3], match[4]),
                         (200, 100, width, height))
        self.assertGreater(match[0], 0.99)

    def test_channel_grid_coordinates(self):
        self.assertEqual(channelswitch._channel_relative(1), (62.0, 106.0))
        self.assertEqual(channelswitch._channel_relative(6), (587.0, 106.0))
        self.assertEqual(channelswitch._channel_relative(7), (62.0, 139.0))
        self.assertEqual(channelswitch._channel_relative(30), (587.0, 238.0))

    def test_config_default_and_clamp(self):
        self.assertEqual(botconfig.DEFAULTS["switch_channel"], 1)
        self.assertTrue(botconfig.DEFAULTS["switch_channel_human_mouse"])
        self.assertEqual(botconfig.clamp_cfg({})["switch_channel"], 1)
        self.assertTrue(botconfig.clamp_cfg({})["switch_channel_human_mouse"])
        self.assertEqual(botconfig.clamp_cfg({"switch_channel": 99})["switch_channel"], 30)
        self.assertEqual(botconfig.clamp_cfg({"switch_channel": 0})["switch_channel"], 1)

    def test_configure_saves_channel(self):
        with patch.object(botconfig, "save_cfg") as save:
            data = channelswitch.configure(12)
        self.assertEqual(data["channel"], 12)
        self.assertEqual(save.call_args.args[0]["switch_channel"], 12)
        self.assertTrue(save.call_args.args[0]["switch_channel_human_mouse"])
        with patch.object(botconfig, "save_cfg") as save:
            data = channelswitch.configure(human_mouse=False)
        self.assertFalse(data["human_mouse"])
        self.assertFalse(save.call_args.args[0]["switch_channel_human_mouse"])
        with self.assertRaises(ValueError):
            channelswitch.configure(31)

    def test_switch_from_open_dialog_clicks_channel_and_confirm(self):
        frame = _image("channel_dialog_frame.png")
        blank = np.zeros((768, 1366, 3), dtype=np.uint8)
        with channelswitch._lock:
            channelswitch._state["human_mouse"] = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "window_found", True))
            bring_front = stack.enter_context(patch.object(
                channelswitch.window, "bring_to_front", return_value=(True, "ok")))
            stack.enter_context(patch.object(
                channelswitch, "_lie_running", return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_uipi_would_block_click",
                return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_screen_point", return_value=(10, 20)))
            click = stack.enter_context(patch.object(
                channelswitch.partyinvite, "click_point", return_value="hid"))
            park = stack.enter_context(patch.object(
                channelswitch.partyinvite, "park_cursor", return_value="hid"))
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "snapshot",
                side_effect=[frame, blank, blank]))
            stack.enter_context(patch.object(channelswitch.time, "sleep"))
            result = channelswitch.switch_once(3)
        self.assertTrue(result["ok"])
        kinds = [call.args[1] for call in click.call_args_list]
        self.assertEqual(kinds, ["channel-switch-channel", "channel-switch-confirm"])
        self.assertEqual(
            click.call_args_list[0].kwargs["frame_point"], (960.0, 529.0))
        self.assertEqual(
            click.call_args_list[1].kwargs["frame_point"], (1188.0, 707.0))
        bring_front.assert_called_once()
        self.assertFalse(click.call_args_list[0].kwargs["park"])
        self.assertFalse(click.call_args_list[1].kwargs["park"])
        self.assertTrue(click.call_args_list[0].kwargs["snap_first"])
        self.assertTrue(click.call_args_list[1].kwargs["snap_first"])
        park.assert_called_once_with(direct=True)

    def test_full_flow_focuses_game_and_keeps_menu_open_between_clicks(self):
        frames = [
            _image("channel_button_frame.png"),
            _image("channel_menu_frame.png"),
            _image("channel_dialog_frame.png"),
            np.zeros((768, 1366, 3), dtype=np.uint8),
        ]
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "window_found", True))
            bring_front = stack.enter_context(patch.object(
                channelswitch.window, "bring_to_front", return_value=(True, "ok")))
            stack.enter_context(patch.object(
                channelswitch, "_lie_running", return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_uipi_would_block_click",
                return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_screen_point", return_value=(10, 20)))
            click = stack.enter_context(patch.object(
                channelswitch.partyinvite, "click_point", return_value="hid"))
            park = stack.enter_context(patch.object(
                channelswitch.partyinvite, "park_cursor", return_value="hid"))
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "snapshot",
                side_effect=frames))
            stack.enter_context(patch.object(channelswitch.time, "sleep"))
            result = channelswitch.switch_once(6)
        self.assertTrue(result["ok"], result)
        bring_front.assert_called_once()
        self.assertEqual(
            [call.args[1] for call in click.call_args_list],
            ["channel-switch-menu-button", "channel-switch-menu-switch",
             "channel-switch-channel", "channel-switch-confirm"],
        )
        self.assertEqual(
            [call.kwargs["park"] for call in click.call_args_list],
            [False, False, False, False],
        )
        park.assert_called_once_with()

    def test_confirm_button_is_clicked_again_when_dialog_stays_open(self):
        frame = _image("channel_dialog_frame.png")
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "window_found", True))
            stack.enter_context(patch.object(
                channelswitch.window, "bring_to_front", return_value=(True, "ok")))
            stack.enter_context(patch.object(
                channelswitch, "_lie_running", return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_uipi_would_block_click",
                return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_screen_point", return_value=(10, 20)))
            click = stack.enter_context(patch.object(
                channelswitch.partyinvite, "click_point", return_value="hid"))
            park = stack.enter_context(patch.object(
                channelswitch.partyinvite, "park_cursor", return_value="hid"))
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "snapshot", return_value=frame))
            stack.enter_context(patch.object(
                channelswitch, "_dialog_closed", side_effect=[False, True]))
            stack.enter_context(patch.object(channelswitch.time, "sleep"))
            result = channelswitch.switch_once(2)
        self.assertTrue(result["ok"], result)
        self.assertEqual(
            [call.args[1] for call in click.call_args_list],
            ["channel-switch-channel", "channel-switch-confirm",
             "channel-switch-confirm"],
        )
        park.assert_called_once_with()

    def test_switch_requires_game_window(self):
        with patch.object(channelswitch.screen.grabber, "window_found", False):
            result = channelswitch.switch_once(1)
        self.assertFalse(result["ok"])
        self.assertIn("未找到游戏窗口", result["error"])

    def test_failed_flow_parks_cursor_after_the_first_click(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "window_found", True))
            stack.enter_context(patch.object(
                channelswitch.window, "bring_to_front", return_value=(True, "ok")))
            stack.enter_context(patch.object(
                channelswitch, "_lie_running", return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_uipi_would_block_click",
                return_value=False))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "_screen_point", return_value=(10, 20)))
            stack.enter_context(patch.object(
                channelswitch.partyinvite, "click_point", return_value="hid"))
            park = stack.enter_context(patch.object(
                channelswitch.partyinvite, "park_cursor", return_value="hid"))
            stack.enter_context(patch.object(
                channelswitch.screen.grabber, "snapshot",
                return_value=_image("channel_button_frame.png")))
            stack.enter_context(patch.object(
                channelswitch, "_wait_for_match", return_value=(None, None)))
            stack.enter_context(patch.object(channelswitch.time, "sleep"))
            result = channelswitch.switch_once(6)
        self.assertFalse(result["ok"])
        self.assertIn("没有出现游戏菜单", result["msg"])
        park.assert_called_once_with()

    def test_routes(self):
        app = FastAPI()
        app.include_router(route.router)
        client = TestClient(app)
        with patch.object(botconfig, "save_cfg"):
            got = client.get("/api/channel-switch/status")
            saved = client.post("/api/channel-switch/set", json={"channel": 7})
            mode = client.post(
                "/api/channel-switch/set", json={"human_mouse": False})
            bad = client.post("/api/channel-switch/set", json={"channel": 99})
        self.assertEqual(got.status_code, 200)
        self.assertTrue(saved.json()["ok"])
        self.assertEqual(saved.json()["channel"], 7)
        self.assertFalse(mode.json()["human_mouse"])
        self.assertEqual(bad.status_code, 400)
        with patch.object(channelswitch, "switch_once",
                          return_value={"ok": True, "channel": 7}) as switch_once:
            switched = client.post(
                "/api/channel-switch/switch",
                json={"channel": 7, "human_mouse": False})
        self.assertEqual(switched.status_code, 200)
        self.assertTrue(switched.json()["ok"])
        switch_once.assert_called_once_with(7, False)

    def test_frontend_and_server_wire_up(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="channelSwitchRow"', 'id="switchChannel"',
            'id="channelSwitchBtn"', 'id="channelSwitchStat"',
            'id="channelSwitchHumanMouse"', '模拟人鼠标',
            '<option value="30">30</option>',
            "/api/channel-switch/status", "/api/channel-switch/set",
            "/api/channel-switch/switch",
        ):
            self.assertIn(token, html)
        import server
        paths = {route.path for route in server.app.routes}
        self.assertIn("/api/channel-switch/status", paths)
        self.assertIn("/api/channel-switch/set", paths)
        self.assertIn("/api/channel-switch/switch", paths)


if __name__ == "__main__":
    unittest.main()


