# -*- coding: utf-8 -*-
"""Regression tests for yielding mouse control during lie tracking."""
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


class _FakeMover:
    def __init__(self):
        self.enabled = True
        self.last_set = (10, 20)
        self.pause_calls = 0

    def pause(self, actual=None):
        self.pause_calls += 1
        self.enabled = False


class LieEscapeReleaseTest(unittest.TestCase):
    def setUp(self):
        with lie._movers_lock:
            self._old_movers = set(lie._movers)
            lie._movers.clear()
        with lie._mouse_release_lock:
            self._old_release_requested = lie._mouse_release_requested
            lie._mouse_release_requested = False
        with lie._state_lock:
            self._old_state = dict(lie._state)
            lie._state["running"] = True
            lie._state["mouse_control"] = "controlled"
            lie._state["mouse_enabled"] = True

    def tearDown(self):
        with lie._movers_lock:
            lie._movers.clear()
            lie._movers.update(self._old_movers)
        with lie._mouse_release_lock:
            lie._mouse_release_requested = self._old_release_requested
        with lie._state_lock:
            lie._state.clear()
            lie._state.update(self._old_state)

    def test_release_is_one_way_and_repeated_esc_never_resumes(self):
        mover = _FakeMover()
        with lie._movers_lock:
            lie._movers.add(mover)

        first = lie.release_mouse("Esc")
        second = lie.release_mouse("Esc")

        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        self.assertFalse(mover.enabled)
        self.assertEqual(mover.pause_calls, 2)
        with lie._state_lock:
            self.assertEqual(lie._state["mouse_control"], "paused")
            self.assertFalse(lie._state["mouse_enabled"])

    def test_mouse_pause_marks_status_without_resuming(self):
        mover = lie._SmoothMouse.__new__(lie._SmoothMouse)
        mover.enabled = True
        mover.last_set = (30, 40)
        mover._status_lock = threading.Lock()
        mover._status = {"state": "controlled", "enabled": True}

        mover.pause((80, 90))
        mover.pause((100, 110))

        self.assertFalse(mover.enabled)
        self.assertEqual(mover.control_status()["state"], "paused")
        self.assertFalse(mover.control_status()["enabled"])
        self.assertEqual(mover.control_status()["actual"], (100, 110))

    def test_escape_watcher_calls_release_only_on_press_edge(self):
        with (
            patch.object(lie, "_key_pressed", return_value=True),
            patch.object(lie, "release_mouse") as release,
        ):
            self.assertTrue(lie._escape_watch_step(False))
            self.assertTrue(lie._escape_watch_step(True))

        release.assert_called_once_with("Esc")


class LieUiEscapeHintTest(unittest.TestCase):
    def test_release_button_is_replaced_by_esc_hint(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="lieReleaseMouse"', html)
        self.assertIn("按 ESC 释放鼠标", html)


if __name__ == "__main__":
    unittest.main()
