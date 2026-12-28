# -*- coding: utf-8 -*-
"""Mouse routing across primary and secondary monitors."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msfarm-input-routing-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from inputs import hid as hid_mod            # noqa: E402
from inputs import sendinput                 # noqa: E402
from inputs import sender as sender_mod      # noqa: E402


class FakeHid:
    alive = True

    def __init__(self):
        self.absolute = []
        self.relative = []
        self.closed = False

    def move_mouse_abs(self, x, y, width, height):
        self.absolute.append((x, y, width, height))

    def move_mouse_rel(self, dx, dy):
        self.relative.append((dx, dy))

    def close(self):
        self.closed = True


class HidMouseRoutingTest(unittest.TestCase):
    def _sender(self, fake_hid):
        sender = sender_mod.Sender(mode="hid", defer_start=True)
        sender._started = True
        sender.hid = fake_hid
        return sender

    def test_primary_monitor_uses_absolute_frame(self):
        fake_hid = FakeHid()
        sender = self._sender(fake_hid)
        coords = (123, 456, 1919, 1079)
        with (
            patch.object(sender_mod, "primary_monitor_rect",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(sender_mod, "hid_mouse_coords", return_value=coords),
            patch.object(sender_mod, "hid_mouse_delta") as delta,
        ):
            route = sender.mouse_move_abs(123, 456, 1920, 1080)

        self.assertEqual(route, "hid")
        self.assertEqual(fake_hid.absolute, [coords])
        self.assertEqual(fake_hid.relative, [])
        delta.assert_not_called()

    def test_secondary_monitor_uses_relative_frame(self):
        fake_hid = FakeHid()
        sender = self._sender(fake_hid)
        with (
            patch.object(sender_mod, "primary_monitor_rect",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(sender_mod, "hid_mouse_delta", return_value=(1302, 577)),
            patch.object(sender_mod, "hid_mouse_coords") as coords,
        ):
            route = sender.mouse_move_abs(3222, 577, 1920, 1080)

        self.assertEqual(route, "hid")
        self.assertEqual(fake_hid.absolute, [])
        self.assertEqual(fake_hid.relative, [(1302, 577)])
        coords.assert_not_called()

    def test_secondary_monitor_without_cursor_position_fails_closed(self):
        fake_hid = FakeHid()
        sender = self._sender(fake_hid)
        with (
            patch.object(sender_mod, "primary_monitor_rect",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(sender_mod, "hid_mouse_delta", return_value=None),
            patch.object(sender_mod, "hid_mouse_coords") as coords,
        ):
            with self.assertRaises(RuntimeError):
                sender.mouse_move_abs(3222, 577, 1920, 1080)

        self.assertEqual(fake_hid.absolute, [])
        self.assertEqual(fake_hid.relative, [])
        coords.assert_not_called()
        self.assertIn("\u5149\u6807", sender.err)

    def test_relative_movement_is_chunked_to_hid_byte_range(self):
        keyboard = hid_mod.HidKeyboard.__new__(hid_mod.HidKeyboard)
        keyboard._lock = threading.Lock()
        frames = []
        keyboard._write = frames.append

        keyboard.move_mouse_rel(300, -200)

        self.assertEqual(frames, [
            hid_mod.relative_mouse_frame(127, -127),
            hid_mod.relative_mouse_frame(127, -73),
            hid_mod.relative_mouse_frame(46, 0),
        ])

    def test_sender_mouse_move_rel_delegates_to_hid(self):
        fake_hid = FakeHid()
        sender = self._sender(fake_hid)

        route = sender.mouse_move_rel(-80, 35)

        self.assertEqual(route, "hid")
        self.assertEqual(fake_hid.relative, [(-80, 35)])


class SoftwareMouseRoutingTest(unittest.TestCase):
    def test_absolute_move_uses_virtual_desktop_coordinates(self):
        metrics = {
            sendinput.SM_XVIRTUALSCREEN: 0,
            sendinput.SM_YVIRTUALSCREEN: 0,
            sendinput.SM_CXVIRTUALSCREEN: 3840,
            sendinput.SM_CYVIRTUALSCREEN: 1080,
        }
        expected_dx = round(2889 * 65535 / 3839)
        expected_dy = round(577 * 65535 / 1079)
        flags = (sendinput.MOUSEEVENTF_MOVE
                 | sendinput.MOUSEEVENTF_ABSOLUTE
                 | sendinput.MOUSEEVENTF_VIRTUALDESK)
        with (
            patch.object(sendinput._u32, "GetSystemMetrics",
                         side_effect=lambda index: metrics[index]),
            patch.object(sendinput, "_send_mouse", return_value=1) as send,
        ):
            result = sendinput.move_mouse_abs(2889, 577)

        self.assertEqual(result, 1)
        send.assert_called_once_with(expected_dx, expected_dy, flags)


if __name__ == "__main__":
    unittest.main()
