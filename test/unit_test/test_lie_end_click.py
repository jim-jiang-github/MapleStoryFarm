# -*- coding: utf-8 -*-
"""Regression tests for clicking the lie success dialog."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


class _RecordingMover:
    def __init__(self, calls):
        self.calls = calls

    def pause(self, actual=None):
        self.calls.append("pause")

    def stop(self):
        self.calls.append("stop")


class _RecordingSender:
    def __init__(self, calls):
        self.calls = calls
        self.mode = "hid"

    def active_route(self):
        return "hid"

    def mouse_move_abs(self, x, y, width, height):
        self.calls.append(("move", x, y, width, height))
        return "hid"

    def mouse_button(self, down):
        self.calls.append(("button", down))
        return "hid"


class LieEndConfirmClickTest(unittest.TestCase):
    def test_end_dialog_points_are_mapped_to_screen_and_frame(self):
        roi = {"left": 418.0, "top": 255.0, "width": 750.0, "height": 500.0}
        frame_roi = (308, 116, 750, 500)

        (ax, ay), (fx, fy) = lie._end_dialog_click_points(
            ((492, 325), 0.99), roi, frame_roi)

        self.assertEqual((round(ax), round(ay)), (910, 580))
        self.assertEqual((round(fx), round(fy)), (800, 441))

    def test_esc_release_cancels_confirm_click(self):
        with (
            patch.object(lie, "_mouse_release_was_requested", return_value=True),
            patch.object(lie, "_log") as log,
        ):
            self.assertTrue(lie._confirm_click_cancelled())
        log.assert_called_once_with("Esc 已释放鼠标，跳过结束对话框自动点击")

    def test_confirm_click_is_allowed_when_mouse_not_released(self):
        with patch.object(lie, "_mouse_release_was_requested", return_value=False):
            self.assertFalse(lie._confirm_click_cancelled())

    def test_mover_is_paused_and_stopped_before_confirm_delay(self):
        calls = []
        mover = _RecordingMover(calls)

        with (
            patch.object(lie, "_stop_all_movers",
                         side_effect=lambda: calls.append("stop_all")),
            patch.object(lie.time, "sleep",
                         side_effect=lambda _: calls.append("sleep")),
        ):
            lie._stop_movers_before_confirm(mover)

        self.assertEqual(calls, ["pause", "stop", "stop_all", "sleep"])

    def test_confirm_click_uses_selected_sender_and_releases_button(self):
        calls = []
        sender = _RecordingSender(calls)

        with (
            patch.object(lie, "_input_sender", return_value=sender),
            patch.object(lie, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(lie, "_mouse_output_log", return_value="route=hid"),
            patch.object(lie, "_log"),
            patch("runtime.partyinvite.park_cursor") as park,
            patch.object(lie.time, "sleep",
                         side_effect=lambda _: calls.append("sleep")),
        ):
            lie._click_confirm(910, 580, (800, 441), (1366, 768))

        self.assertEqual(calls, [
            ("move", 910, 580, 1920, 1080),
            "sleep",
            ("button", True),
            "sleep",
            ("button", False),
        ])
        park.assert_called_once_with((910, 580))


if __name__ == "__main__":
    unittest.main()
