# -*- coding: utf-8 -*-
"""定时优雅结束游戏的单元测试（全部使用替身，不碰真实窗口）。"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-game-shutdown-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, os.path.join(ROOT, "webui"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from runtime import gameshutdown  # noqa: E402
from web.routes import gameshutdown as route  # noqa: E402


class GameShutdownTest(unittest.TestCase):
    def setUp(self):
        self._state = dict(gameshutdown._state)
        gameshutdown._state.update({
            "enabled": False,
            "minutes": gameshutdown.DEFAULT_MINUTES,
            "end_at": None,
            "remaining_s": 0.0,
            "result": "",
            "error": "",
            "generation": 0,
        })

    def tearDown(self):
        gameshutdown.cancel()
        gameshutdown._state.clear()
        gameshutdown._state.update(self._state)

    def test_configure_validates_minutes(self):
        for value in (0, -1, 721, 1.5, "abc", None, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                gameshutdown.configure(value)
        self.assertFalse(gameshutdown._worker.is_alive())
        self.assertEqual(gameshutdown.configure(3)["minutes"], 3)
        self.assertTrue(gameshutdown.status()["enabled"])
        self.assertGreater(gameshutdown.status()["remaining_s"], 0)
        self.assertLessEqual(gameshutdown.status()["remaining_s"], 180)

    def test_countdown_expiry_shuts_down_in_order(self):
        calls = []
        with patch.object(gameshutdown.time, "time", return_value=1000.0):
            state = gameshutdown.configure(1)
        self.assertEqual(state["remaining_s"], 60.0)
        self.assertEqual(state["remaining_text"], "1分0秒")

        times = iter([1000.0, 1061.0])
        with patch.object(gameshutdown.time, "time", lambda: next(times)), \
             patch.object(gameshutdown.botrun, "stop_for_profile_switch",
                          lambda: calls.append("bot")), \
             patch.object(gameshutdown.reconnect, "set_enabled",
                          lambda enabled: calls.append(("reconnect", enabled))), \
             patch.object(gameshutdown.window, "close_game_window",
                          lambda **_: (calls.append("close") or (True, "游戏窗口已正常关闭"))):
            gameshutdown._loop()

        self.assertEqual(calls, ["bot", ("reconnect", False), "close"])
        status = gameshutdown.status()
        self.assertFalse(status["enabled"])
        self.assertIsNone(status["end_at"])
        self.assertEqual(status["result"], "游戏窗口已正常关闭")
        self.assertEqual(status["error"], "")

    def test_failed_close_keeps_hint(self):
        with patch.object(gameshutdown.time, "time", return_value=1000.0):
            gameshutdown.configure(1)
        times = iter([1000.0, 1061.0])
        with patch.object(gameshutdown.time, "time", lambda: next(times)), \
             patch.object(gameshutdown.botrun, "stop_for_profile_switch"), \
             patch.object(gameshutdown.reconnect, "set_enabled"), \
             patch.object(gameshutdown.window, "close_game_window",
                          return_value=(False, "请手动确认")):
            gameshutdown._loop()
        status = gameshutdown.status()
        self.assertFalse(status["enabled"])
        self.assertEqual(status["error"], "请手动确认")

    def test_cancel_clears_schedule(self):
        gameshutdown.configure(5)
        status = gameshutdown.cancel()
        self.assertFalse(status["enabled"])
        self.assertIsNone(status["end_at"])
        self.assertEqual(status["result"], "已取消定时结束游戏")
        self.assertFalse(gameshutdown._worker.is_alive())

    def test_old_loop_does_not_clear_new_schedule(self):
        with patch.object(gameshutdown.time, "time", return_value=1000.0):
            gameshutdown.configure(1)

        def reconfigure_during_close():
            with patch.object(gameshutdown.time, "time", return_value=2000.0), \
                 patch.object(gameshutdown._worker, "start"):
                gameshutdown.configure(10)
            return True, "游戏窗口已正常关闭"

        times = iter([1000.0, 1061.0])
        with patch.object(gameshutdown.time, "time", lambda: next(times)), \
             patch.object(gameshutdown.botrun, "stop_for_profile_switch"), \
             patch.object(gameshutdown.reconnect, "set_enabled"), \
             patch.object(gameshutdown.window, "close_game_window",
                          side_effect=lambda **_: reconfigure_during_close()):
            gameshutdown._loop()

        status = gameshutdown.status()
        self.assertTrue(status["enabled"])
        self.assertEqual(status["minutes"], 10)
        self.assertEqual(status["result"], "")

    def test_http_routes(self):
        app = FastAPI()
        app.include_router(route.router)
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/game-shutdown/status").status_code, 200)
            bad = client.post("/api/game-shutdown/set", json={"minutes": 999})
            self.assertEqual(bad.status_code, 400)
            ok = client.post("/api/game-shutdown/set", json={"minutes": 2})
            self.assertEqual(ok.status_code, 200)
            self.assertTrue(ok.json()["enabled"])
            cancelled = client.post("/api/game-shutdown/set", json={"enabled": False})
            self.assertEqual(cancelled.status_code, 200)
            self.assertFalse(cancelled.json()["enabled"])

    def test_uipi_denied_invokes_fallback_only_when_permission_blocked(self):
        from capture import window

        calls = []
        fallback = lambda hwnd: (calls.append(hwnd) or (True, "已通过硬件 Alt+F4 请求关闭游戏"))

        class Denied(Exception):
            winerror = 5

        with patch.object(window.win32gui, "PostMessage", side_effect=Denied("Access is denied.")), \
             patch.object(window.win32gui, "IsWindow", return_value=False):
            ok, message = window.close_game_window(hwnd=123, on_uipi_denied=fallback)
        self.assertTrue(ok)
        self.assertEqual(message, "已通过硬件 Alt+F4 请求关闭游戏")
        self.assertEqual(calls, [123])

        calls.clear()
        with patch.object(window.win32gui, "PostMessage", side_effect=RuntimeError("other")), \
             patch.object(window.win32gui, "IsWindow", return_value=False):
            ok, message = window.close_game_window(hwnd=123, on_uipi_denied=fallback)
        self.assertFalse(ok)
        self.assertEqual(calls, [])

    def test_hid_fallback_focuses_then_closes_and_releases_keys(self):
        keys = []
        key_sender = type("KeySender", (), {
            "active_route": lambda self: "hid",
            "err": "",
            "set_keys": lambda self, names, down, force=False: (
                keys.append((names, down, force)) or (True, "hid")),
        })()
        fake_bot = type("Bot", (), {"sender": key_sender})()
        foregrounds = iter([123, 456])
        with patch.object(gameshutdown.win32gui, "GetForegroundWindow",
                          lambda: next(foregrounds, 456)), \
             patch.object(gameshutdown.botrun, "game_bot", fake_bot):
            ok, message = gameshutdown._close_with_hid_alt_f4(456)
        self.assertTrue(ok)
        self.assertIn("Alt+F4", message)
        self.assertEqual(keys, [
            (("AltLeft", "Tab"), True, False),
            (("Tab",), False, False),
            (("AltLeft",), False, False),
            (("AltLeft", "F4"), True, False),
            (("AltLeft", "Tab", "F4"), False, True),
        ])

    def test_hid_fallback_never_sends_alt_f4_to_wrong_window(self):
        keys = []
        key_sender = type("KeySender", (), {
            "active_route": lambda self: "hid",
            "err": "",
            "set_keys": lambda self, names, down, force=False: (
                keys.append((names, down, force)) or (True, "hid")),
        })()
        fake_bot = type("Bot", (), {"sender": key_sender})()
        with patch.object(gameshutdown.win32gui, "GetForegroundWindow", return_value=123), \
             patch.object(gameshutdown.botrun, "game_bot", fake_bot):
            ok, message = gameshutdown._close_with_hid_alt_f4(456)
        self.assertFalse(ok)
        self.assertIn("未能切到游戏窗口", message)
        self.assertFalse(any("F4" in names and down for names, down, _ in keys))


if __name__ == "__main__":
    unittest.main()
