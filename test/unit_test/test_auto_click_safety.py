# -*- coding: utf-8 -*-
"""Regression tests for automatic clicks while the farming bot is off."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msfarm-auto-click-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from inputs import sender as sender_mod  # noqa: E402
from runtime import partyinvite, upgrade  # noqa: E402


class _FakeStopEvent:
    def __init__(self, values):
        self._values = list(values)

    def is_set(self):
        if not self._values:
            return True
        return self._values.pop(0)


def _fake_worker(*runs):
    return SimpleNamespace(stopping=_FakeStopEvent(runs))


class AutoClickSafetyTest(unittest.TestCase):
    def setUp(self):
        self._party_state = dict(partyinvite._state)
        self._upgrade_state = dict(upgrade._state)
        partyinvite._state.update({
            "enabled": True,
            "last_score": 0.0,
            "last_box": None,
            "clicks": 0,
            "last_click": None,
            "error": "",
        })
        upgrade._state.update({
            "last_score": 0.0,
            "last_box": None,
            "clicks": 0,
            "last_click": None,
            "error": "",
        })

    def tearDown(self):
        partyinvite._state.clear()
        partyinvite._state.update(self._party_state)
        upgrade._state.clear()
        upgrade._state.update(self._upgrade_state)

    def test_party_loop_does_not_auto_click_while_bot_is_off(self):
        worker = _fake_worker(False, True)
        with (
            patch.object(partyinvite, "_worker", worker),
            patch.object(partyinvite, "_bot_running", return_value=False),
            patch.object(partyinvite.screen.grabber, "window_found", True),
            patch.object(partyinvite, "_lie_running", return_value=False),
            patch.object(partyinvite.screen.grabber, "snapshot") as snapshot,
            patch.object(partyinvite, "_click_accept") as click,
            patch.object(partyinvite.time, "sleep"),
        ):
            partyinvite._loop()

        # 关挂机时仍会抓一帧刷新队伍人数，但不会识别邀请或自动加入。
        self.assertEqual(snapshot.call_count, 1)
        click.assert_not_called()

    def test_offscreen_click_point_is_rejected_before_moving_mouse(self):
        sender = SimpleNamespace(mouse_move_abs=lambda *args, **kwargs: "hid")
        with (
            patch.object(partyinvite, "_input_sender", return_value=sender),
            patch.object(partyinvite, "virtual_screen", return_value=(0, 0, 1920, 1080)),
            patch.object(partyinvite, "_focus_game") as focus,
            patch.object(partyinvite, "_move_cursor") as move,
            patch.object(partyinvite, "_mouse_button") as button,
        ):
            with self.assertRaises(RuntimeError):
                partyinvite.click_point((3222, 798), "test")

        focus.assert_not_called()
        move.assert_not_called()
        button.assert_not_called()

    def test_second_monitor_click_point_is_allowed(self):
        with (
            patch.object(partyinvite, "virtual_screen", return_value=(0, 0, 3840, 1080)),
            patch.object(partyinvite, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(partyinvite, "monitor_rect_for_point",
                         return_value=(1920, 0, 3840, 1080)),
            patch.object(partyinvite, "_focus_game"),
            patch.object(partyinvite, "_move_cursor") as move,
            patch.object(partyinvite, "_mouse_button"),
            patch.object(partyinvite.time, "sleep"),
        ):
            partyinvite.click_point((3222, 798), "test")

        self.assertEqual(move.call_args_list[0][0], ((3222, 798),))
        self.assertEqual(move.call_args_list[1][0], ((3838, 1),))

    def test_hid_absolute_move_corrects_observed_cursor_offset(self):
        class FakeSender:
            def __init__(self):
                self.calls = []

            def mouse_move_abs(self, x, y, width, height):
                self.calls.append((x, y, width, height))
                return "hid"

        sender = FakeSender()
        with (
            patch.object(partyinvite, "_input_sender", return_value=sender),
            patch.object(
                partyinvite, "_human_move_to",
                side_effect=lambda s, t, w, h: s.mouse_move_abs(
                    t[0], t[1], w, h)),
            patch.object(partyinvite, "_primary_screen_size",
                         return_value=(1920, 1080)),
            patch.object(partyinvite, "virtual_screen",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(partyinvite, "_wait_cursor",
                         side_effect=[(877, 332), (783, 329)]),
        ):
            route = partyinvite._move_cursor((783, 329))

        self.assertEqual(route, "hid")
        self.assertEqual(sender.calls, [
            (783, 329, 1920, 1080),
            (689, 326, 1920, 1080),
        ])

    def test_human_move_sends_every_curve_sample_in_order(self):
        class FakeSender:
            def __init__(self):
                self.calls = []

            def active_route(self):
                return "hid"

            def mouse_move_abs(self, x, y, width, height):
                self.calls.append((x, y))
                return "hid"

        sender = FakeSender()
        planned = [
            SimpleNamespace(x=11.2, y=21.8, delay_s=0.02),
            SimpleNamespace(x=24.7, y=32.1, delay_s=0.03),
            SimpleNamespace(x=60.0, y=80.0, delay_s=0.04),
        ]
        with (
            patch.object(partyinvite, "cursor_pos", return_value=(10, 20)),
            patch.object(partyinvite, "monitor_rect_for_point",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(partyinvite, "plan_human_move",
                         return_value=planned) as plan,
            patch.object(partyinvite.time, "sleep"),
        ):
            route = partyinvite._human_move_to(sender, (60, 80), 1920, 1080)

        self.assertEqual(route, "hid")
        self.assertEqual(plan.call_args.kwargs["bounds"], (0, 0, 1920, 1080))
        self.assertEqual(sender.calls, [(11, 22), (25, 32), (60, 80)])

    def test_first_direct_move_skips_the_human_path(self):
        class FakeSender:
            def __init__(self):
                self.calls = []

            def mouse_move_abs(self, x, y, width, height):
                self.calls.append((x, y, width, height))
                return "hid"

        sender = FakeSender()
        with (
            patch.object(partyinvite, "_input_sender", return_value=sender),
            patch.object(partyinvite, "_primary_screen_size",
                         return_value=(1920, 1080)),
            patch.object(partyinvite, "virtual_screen",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(partyinvite, "_wait_cursor", return_value=(783, 329)),
            patch.object(partyinvite, "_human_move_to") as human,
        ):
            route = partyinvite._move_cursor((783, 329), direct=True)

        self.assertEqual(route, "hid")
        human.assert_not_called()
        self.assertEqual(sender.calls, [(783, 329, 1920, 1080)])

    def test_hid_absolute_move_corrects_observed_scale_error(self):
        class FakeSender:
            def __init__(self):
                self.calls = []

            def mouse_move_abs(self, x, y, width, height):
                self.calls.append((x, y, width, height))
                return "hid"

        sender = FakeSender()
        with (
            patch.object(partyinvite, "_input_sender", return_value=sender),
            patch.object(
                partyinvite, "_human_move_to",
                side_effect=lambda s, t, w, h: s.mouse_move_abs(
                    t[0], t[1], w, h)),
            patch.object(partyinvite, "_primary_screen_size",
                         return_value=(1920, 1080)),
            patch.object(partyinvite, "virtual_screen",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(partyinvite, "_wait_cursor",
                         side_effect=[(877, 368), (772, 325), (783, 329)]),
        ):
            route = partyinvite._move_cursor((783, 329))

        self.assertEqual(route, "hid")
        self.assertEqual(sender.calls[0], (783, 329, 1920, 1080))
        self.assertEqual(sender.calls[1], (689, 290, 1920, 1080))
        self.assertLessEqual(abs(sender.calls[2][0] - 699), 2)
        self.assertLessEqual(abs(sender.calls[2][1] - 294), 2)

    def test_hid_second_monitor_point_uses_relative_frames(self):
        class FakeHid:
            alive = True

            def __init__(self):
                self.absolute = []
                self.relative = []

            def move_mouse_abs(self, x, y, width, height):
                self.absolute.append((x, y, width, height))

            def move_mouse_rel(self, dx, dy):
                self.relative.append((dx, dy))

        fake_hid = FakeHid()
        sender = sender_mod.Sender(mode="hid", defer_start=True)
        sender._started = True
        sender.hid = fake_hid
        with (
            patch.object(sender_mod, "primary_monitor_rect",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(sender_mod, "hid_mouse_delta", return_value=(1302, 798)),
            patch.object(sender_mod, "hid_mouse_coords") as coords,
        ):
            route = sender.mouse_move_abs(3222, 798, 1920, 1080)

        self.assertEqual(route, "hid")
        self.assertEqual(fake_hid.absolute, [])
        self.assertEqual(fake_hid.relative, [(1302, 798)])
        coords.assert_not_called()

    def test_failed_party_click_is_not_retried_until_dialog_disappears(self):
        worker = _fake_worker(False, False, True)
        match = (0.996, 10, 20, 100, 40, 1.0)
        with (
            patch.object(partyinvite, "_worker", worker),
            patch.object(partyinvite, "_bot_running", return_value=True),
            patch.object(partyinvite.screen.grabber, "window_found", True),
            patch.object(partyinvite, "_lie_running", return_value=False),
            patch.object(partyinvite.screen.grabber, "snapshot", return_value=object()),
            patch.object(partyinvite, "match_party_invite", return_value=match),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=False),
            patch.object(partyinvite, "_click_accept",
                         side_effect=RuntimeError("move failed")) as click,
            patch.object(partyinvite.time, "sleep"),
        ):
            partyinvite._loop()

        click.assert_called_once()
        self.assertIn("move failed", partyinvite._state["error"])

    def test_upgrade_loop_does_not_click_while_bot_is_off(self):
        worker = _fake_worker(False, True)
        with (
            patch.object(upgrade, "_worker", worker),
            patch.object(upgrade, "_bot_on", return_value=False),
            patch.object(upgrade.screen.grabber, "window_found", True),
            patch.object(upgrade, "_lie_running", return_value=False),
            patch.object(upgrade.screen.grabber, "snapshot") as snapshot,
            patch.object(upgrade, "_click_confirm") as click,
            patch.object(upgrade.time, "sleep"),
        ):
            upgrade._loop()

        snapshot.assert_not_called()
        click.assert_not_called()

    def test_failed_upgrade_click_is_not_retried_until_dialog_disappears(self):
        worker = _fake_worker(False, False, True)
        match = (0.996, 10, 20, 100, 40, 1.0)
        with (
            patch.object(upgrade, "_worker", worker),
            patch.object(upgrade, "_bot_on", return_value=True),
            patch.object(upgrade.screen.grabber, "window_found", True),
            patch.object(upgrade, "_lie_running", return_value=False),
            patch.object(upgrade.screen.grabber, "snapshot", return_value=object()),
            patch.object(upgrade, "match_upgrade", return_value=match),
            patch.object(upgrade.partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(upgrade, "_click_confirm",
                         side_effect=RuntimeError("move failed")) as click,
            patch.object(upgrade.time, "sleep"),
        ):
            upgrade._loop()

        click.assert_called_once()
        self.assertIn("move failed", upgrade._state["error"])


if __name__ == "__main__":
    unittest.main()
