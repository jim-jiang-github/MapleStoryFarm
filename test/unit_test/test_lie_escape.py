# -*- coding: utf-8 -*-
"""Regression tests for yielding mouse control during lie tracking."""
import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory(prefix="msfarm-lie-escape-test-")
os.environ.setdefault("TIMESAVER_DATA_DIR", DATA_TMP.name)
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
        with lie._state_lock:
            lie._state["release_hotkey"] = lie.DEFAULT_RELEASE_HOTKEY
        with lie._release_hotkey_lock:
            lie._release_modifiers_down.clear()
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
            patch.object(lie, "_configured_release_hotkey",
                         return_value=lie.parse_release_hotkey("Esc")),
            patch.object(lie, "_key_pressed", return_value=True),
            patch.object(lie, "release_mouse") as release,
        ):
            self.assertTrue(lie._escape_watch_step(False))
            self.assertTrue(lie._escape_watch_step(True))

        release.assert_called_once_with("Esc")

    def test_low_level_keyboard_event_releases_mouse_only_for_escape_down(self):
        with (
            patch.object(lie, "_configured_release_hotkey",
                         return_value=lie.parse_release_hotkey("Esc")),
            patch.object(lie, "release_mouse") as release,
        ):
            lie._handle_escape_key_event(lie.WM_KEYDOWN, lie.VK_ESCAPE)
            lie._handle_escape_key_event(lie.WM_KEYDOWN, 0x41)
            lie._handle_escape_key_event(0x0101, lie.VK_ESCAPE)

        release.assert_called_once_with("Esc")

    def test_escape_event_exposes_a_new_sequence_for_webui(self):
        with lie._escape_event_lock:
            previous = dict(lie._escape_event_state)
        try:
            with lie._escape_event_lock:
                lie._escape_event_state.update(seq=0, time=0.0, last_mono=0.0)
            with (
                patch.object(lie, "_configured_release_hotkey",
                             return_value=lie.parse_release_hotkey("Esc")),
                patch.object(lie, "release_mouse"),
                patch.object(lie.time, "monotonic", return_value=1_000_000.0),
            ):
                lie._handle_escape_key_event(lie.WM_KEYDOWN, lie.VK_ESCAPE)
            event = lie.escape_event()
            self.assertEqual(event["seq"], 1)
            self.assertGreater(event["time"], 0)
        finally:
            with lie._escape_event_lock:
                lie._escape_event_state.clear()
                lie._escape_event_state.update(previous)

    def test_configured_key_combination_releases_mouse(self):
        hotkey = lie.parse_release_hotkey("ctrl+alt+f12")
        self.assertEqual(hotkey["label"], "Ctrl+Alt+F12")
        with (
            patch.object(lie, "_configured_release_hotkey", return_value=hotkey),
            patch.object(lie, "_key_pressed", side_effect=lambda vk: vk in (
                lie.VK_CONTROL, lie.VK_MENU, lie.VK_F12 if hasattr(lie, "VK_F12") else 0x7B)),
            patch.object(lie, "release_mouse") as release,
        ):
            lie._handle_escape_key_event(lie.WM_KEYDOWN, 0x7B)
        release.assert_called_once_with("Ctrl+Alt+F12")

    def test_combination_ignores_main_key_without_modifiers(self):
        hotkey = lie.parse_release_hotkey("Ctrl+Alt+F12")
        with (
            patch.object(lie, "_configured_release_hotkey", return_value=hotkey),
            patch.object(lie, "_key_pressed", return_value=False),
            patch.object(lie, "release_mouse") as release,
        ):
            lie._handle_escape_key_event(lie.WM_KEYDOWN, 0x7B)
        release.assert_not_called()

    def test_release_hotkey_parsing_and_normalisation(self):
        self.assertIsNone(lie.parse_release_hotkey("Ctrl+Alt"))
        self.assertIsNone(lie.parse_release_hotkey("Ctrl+Alt+Unknown"))
        self.assertEqual(lie.normalise_release_hotkey("control+alt+f12"), "Ctrl+Alt+F12")
        self.assertEqual(lie.normalise_release_hotkey(""), "Ctrl+Alt+F12")

    def test_set_config_saves_release_hotkey(self):
        with patch.object(lie, "CONF_FILE", Path(DATA_TMP.name) / "lieconf.json"):
            result = lie.set_config({"release_hotkey": "ctrl+alt+f12"})
            self.assertEqual(result["release_hotkey"], "Ctrl+Alt+F12")
            self.assertEqual(lie._load_cfg()["release_hotkey"], "Ctrl+Alt+F12")

    def test_system_hotkey_mod_flags_include_all_modifiers(self):
        hotkey = lie.parse_release_hotkey("ctrl+alt+shift+win+f12")
        expected = (lie.MOD_NOREPEAT | lie.MOD_CONTROL | lie.MOD_ALT
                    | lie.MOD_SHIFT | lie.MOD_WIN)
        self.assertEqual(lie._release_hotkey_mod_flags(hotkey), expected)

    def test_register_release_hotkey_uses_win32_api(self):
        user32 = Mock()
        user32.RegisterHotKey.return_value = 1
        hotkey = lie.parse_release_hotkey("Ctrl+Alt+F12")
        ok, signature, error = lie._register_release_hotkey(user32, hotkey)
        self.assertTrue(ok)
        self.assertEqual(signature, (0x7B, lie._release_hotkey_mod_flags(hotkey)))
        self.assertEqual(error, "")
        user32.RegisterHotKey.assert_called_once_with(
            None, lie.RELEASE_HOTKEY_ID, signature[1], signature[0])

    def test_register_release_hotkey_reports_occupied_combination(self):
        user32 = Mock()
        user32.RegisterHotKey.return_value = 0
        with patch.object(lie.ctypes, "get_last_error", return_value=0):
            ok, _, error = lie._register_release_hotkey(
                user32, lie.parse_release_hotkey("Ctrl+Alt+F12"))
        self.assertFalse(ok)
        self.assertIn("占用", error)

    def test_system_hotkey_message_releases_and_records_event(self):
        hotkey = lie.parse_release_hotkey("Ctrl+Alt+F12")
        with lie._escape_event_lock:
            previous = dict(lie._escape_event_state)
        try:
            with lie._escape_event_lock:
                lie._escape_event_state.update(seq=0, time=0.0, last_mono=0.0)
            with (
                patch.object(lie, "release_mouse") as release,
                patch.object(lie.time, "monotonic", return_value=2_000_000.0),
                patch.object(lie.time, "time", return_value=1000.0),
            ):
                self.assertTrue(lie._handle_system_hotkey_message(
                    lie.RELEASE_HOTKEY_ID, hotkey))
                self.assertFalse(lie._handle_system_hotkey_message(
                    lie.RELEASE_HOTKEY_ID + 1, hotkey))
            release.assert_called_once_with("Ctrl+Alt+F12")
            event = lie.escape_event()
            self.assertEqual(event["seq"], 1)
            self.assertEqual(event["time"], 1000.0)
        finally:
            with lie._escape_event_lock:
                lie._escape_event_state.clear()
                lie._escape_event_state.update(previous)

    def test_escape_event_route_returns_listener_state(self):
        from web.routes import lie as lie_routes

        with patch.object(lie, "escape_event", return_value={"seq": 7, "time": 1.5}):
            response = asyncio.run(lie_routes.lie_escape_event())
        self.assertEqual(json.loads(response.body), {"seq": 7, "time": 1.5})


class LieUiEscapeHintTest(unittest.TestCase):
    def test_release_button_is_replaced_by_esc_hint(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('id="lieReleaseMouse"', html)
        self.assertIn("按 Ctrl+Alt+F12 释放鼠标", html)
        self.assertIn("点击可以重新录制", html)
        self.assertNotIn('id="lieReleaseHotkey"', html)
        self.assertNotIn('id="lieRecordHotkey"', html)
        self.assertIn("release_hotkey", html)
        self.assertIn("#lieDockBtn.esc-highlight", html)
        self.assertIn('"/api/lie/escape-event"', html)
        self.assertIn("flashLieDockForEsc", html)


if __name__ == "__main__":
    unittest.main()
