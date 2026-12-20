# -*- coding: utf-8 -*-
"""断线弹窗检测与自动点击的独立脚本测试。

能直接运行：python test/unit_test/test_reconnect.py
不触碰真实游戏、HID 或用户配置。
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msfarm-reconnect-")
os.environ.setdefault("MAPLE_DATA_DIR", _TMP_DATA.name)
sys.path.insert(0, str(_ROOT / "webui"))

import cv2  # noqa: E402
from runtime import botrun, partyinvite, reconnect  # noqa: E402


class _FakeStopEvent:
    def __init__(self, values):
        self._values = list(values)

    def is_set(self):
        if not self._values:
            return True
        return self._values.pop(0)


def _fake_worker(*runs):
    return SimpleNamespace(stopping=_FakeStopEvent(runs))


class ReconnectTest(unittest.TestCase):
    def setUp(self):
        self._state = dict(reconnect._state)

    def tearDown(self):
        reconnect._state.clear()
        reconnect._state.update(self._state)

    def test_template_matches_disconnect_dialog(self):
        frame = cv2.imread(str(reconnect.TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(frame)
        match = reconnect.match_disconnect(frame)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.99)
        self.assertLessEqual(abs(x - reconnect.DIALOG_BOX[0]), 2)
        self.assertLessEqual(abs(y - reconnect.DIALOG_BOX[1]), 2)
        self.assertEqual((width, height), (340, 205))
        self.assertEqual(scale, 1.0)

    def test_unrelated_frame_does_not_match(self):
        frame = __import__("numpy").zeros((320, 420, 3), dtype="uint8")
        self.assertIsNone(reconnect.match_disconnect(frame))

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

    def test_loop_stops_bot_before_click(self):
        events = []
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_bot_on", return_value=True),
            patch.object(reconnect.screen.grabber, "window_found", True),
            patch.object(reconnect, "_lie_running", return_value=False),
            patch.object(reconnect.screen.grabber, "snapshot",
                         return_value=object()),
            patch.object(reconnect, "match_disconnect", return_value=match),
            patch.object(reconnect, "_stop_bot",
                         side_effect=lambda: events.append("stop")),
            patch.object(partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(reconnect, "_screen_point",
                         return_value=(300, 400)),
            patch.object(partyinvite, "click_point",
                         side_effect=lambda *a, **k: events.append("click")),
            patch.object(reconnect.time, "sleep"),
        ):
            reconnect._loop()

        self.assertEqual(events, ["stop", "click"])
        self.assertEqual(reconnect._state["clicks"], 1)

    def test_uipi_block_still_stops_bot_without_click(self):
        events = []
        match = (0.99, 10, 20, 340, 205, 1.0)
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_bot_on", return_value=True),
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

    def test_loop_does_not_snapshot_when_bot_off(self):
        worker = _fake_worker(False, True)
        with (
            patch.object(reconnect, "_worker", worker),
            patch.object(reconnect, "_bot_on", return_value=False),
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


if __name__ == "__main__":
    unittest.main()
