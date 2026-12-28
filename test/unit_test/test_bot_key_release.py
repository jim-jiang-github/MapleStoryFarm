# -*- coding: utf-8 -*-
"""方向键抬起路径的回归测试：防止 CH9329 残留按下状态。"""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msfarm-key-release-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)
sys.path.insert(0, str(_ROOT / "webui"))

from bot import Bot  # noqa: E402
from inputs import hid as hidinput  # noqa: E402
from inputs import sender as sendermod  # noqa: E402


class _FakeSender:
    def __init__(self):
        self.calls = []
        self.released = 0
        self.fail_release = False

    def __call__(self, name, down):
        self.calls.append((name, down))
        if self.fail_release and not down:
            return False
        return True

    def set_keys(self, names, down):
        self.calls.append((tuple(names), down))
        if self.fail_release and not down:
            return False, "test"
        return True, "test"

    def release_all(self):
        self.released += 1


def _b(sender):
    return Bot(get_state=lambda: None, sender=sender)


class KeyReleaseTest(unittest.TestCase):
    def test_failed_release_keeps_local_down_for_retry(self):
        sender = _FakeSender()
        b = _b(sender)
        b._down.add("right")
        b._held = 1
        sender.fail_release = True

        self.assertFalse(b._release("right"))
        self.assertIn("right", b._down)

        sender.fail_release = False
        self.assertTrue(b._release("right"))
        self.assertNotIn("right", b._down)

    def test_batch_release_failure_keeps_local_down(self):
        sender = _FakeSender()
        b = _b(sender)
        b._down.update(("attack", "jump"))
        sender.fail_release = True

        self.assertFalse(b._tap_together(("attack", "jump"), ms=1))
        self.assertIn("attack", b._down)
        self.assertIn("jump", b._down)

    def test_release_all_clears_hardware_even_when_local_state_is_empty(self):
        sender = _FakeSender()
        b = _b(sender)
        b._held = 0

        b.release_all()

        self.assertEqual(sender.released, 1)
        self.assertEqual(b._held, 0)

    def test_set_dir_zero_repairs_stale_down(self):
        sender = _FakeSender()
        b = _b(sender)
        b._held = 0
        b._down.add("right")

        b._set_dir(0)

        self.assertIn(("right", False), sender.calls)
        self.assertNotIn("right", b._down)

    def test_tap_dir_releases_held_direction_first(self):
        sender = _FakeSender()
        b = _b(sender)
        b._held = 1
        b._down.add("right")

        b._tap_dir(1, ms=1)

        self.assertEqual(sender.calls[:3],
                         [("right", False), ("right", True), ("right", False)])
        self.assertEqual(b._held, 0)
        self.assertNotIn("right", b._down)

    def test_hid_release_with_empty_state_still_sends_zero_frame(self):
        k = hidinput.HidKeyboard.__new__(hidinput.HidKeyboard)
        k._down = set()
        k._lock = threading.Lock()
        frames = []
        with patch.object(k, "_write", frames.append):
            k.set_keys(("right",), False, force=True)
        self.assertEqual(frames, [hidinput.keyboard_frame(0, ())])

    def test_hid_release_all_force_sends_zero_frame(self):
        k = hidinput.HidKeyboard.__new__(hidinput.HidKeyboard)
        k._down = set()
        k._lock = threading.Lock()
        frames = []
        with patch.object(k, "_write", frames.append):
            k.release_all(force=True)
        self.assertEqual(frames, [hidinput.keyboard_frame(0, ())])

    def test_sender_key_up_forces_hardware_full_state(self):
        class _Hid:
            alive = True

            def __init__(self):
                self.calls = []

            def set_keys(self, names, down, force=False):
                self.calls.append((tuple(names), down, force))

        s = sendermod.Sender("hid", defer_start=True)
        s.hid = _Hid()
        s("right", False)
        self.assertEqual(s.hid.calls, [(("right",), False, True)])

    def test_sender_release_all_asks_hardware_for_full_release(self):
        class _Hid:
            alive = True
            forced = False

            def release_all(self, force=False):
                self.forced = force

        s = sendermod.Sender("soft", defer_start=True)
        s.hid = _Hid()
        s.release_all()
        self.assertTrue(s.hid.forced)


if __name__ == "__main__":
    unittest.main()
