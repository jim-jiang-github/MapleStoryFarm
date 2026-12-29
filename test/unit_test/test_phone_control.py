# -*- coding: utf-8 -*-
"""手机横屏 CH9329F 鼠标控制单元测试（不连接真实硬件）。"""
import asyncio
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_DATA = tempfile.TemporaryDirectory(prefix="timesaver-phone-control-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, os.path.join(ROOT, "webui"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from capture import screen as capture_screen  # noqa: E402
from inputs import hid  # noqa: E402
from runtime import phonecontrol  # noqa: E402
from web.routes import phonecontrol as route  # noqa: E402


class FakeMouse:
    def __init__(self, route="hid", fail_on_click=False):
        self._route = route
        self.fail_on_click = fail_on_click
        self.calls = []
        self.strict_hid_calls = []
        self.closed = False

    def active_route(self):
        return self._route

    def hardware_ready(self):
        return self._route == "hid"

    def mouse_move_abs(self, x, y, width, height, force=False, strict_hid=False):
        self.calls.append(("move", x, y, width, height, force))
        self.strict_hid_calls.append(("move", strict_hid))
        return self._route

    def mouse_move_rel(self, dx, dy, force=False, strict_hid=False):
        self.calls.append(("move_rel", dx, dy, force))
        self.strict_hid_calls.append(("move_rel", strict_hid))
        return self._route

    def mouse_button(self, down, force=False, button="left", strict_hid=False):
        self.calls.append(("button", down, force, button))
        self.strict_hid_calls.append(("button", strict_hid))
        if self.fail_on_click and down:
            raise RuntimeError("CH9329 鼠标按键失败")
        return self._route

    def set_hardware_keys(self, names, down, force=False):
        self.calls.append(("keys", tuple(names), down, force))
        if self._route != "hid":
            self.err = "CH9329 键盘不可用"
            return False, "hid"
        return True, "hid"

    def close(self):
        self.closed = True


class FakePhoneBot:
    def __init__(self, sender, cfg=None):
        self.sender = sender
        self.cfg = {
            "on": False,
            "jump_key": "AltLeft",
            "skills": [{"key": "ControlLeft"}, {"key": "KeyX"}],
        }
        if cfg:
            self.cfg.update(cfg)

    def snapshot(self):
        return dict(self.cfg), {}


class PhoneControlTest(unittest.TestCase):
    def setUp(self):
        phonecontrol.stop()

    def tearDown(self):
        phonecontrol.stop()

    def _tap(self, mouse, x=0.5, y=0.25, button="left", mode="game_shot",
             foreground=True):
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", mode), \
             patch.object(phonecontrol, "_active_target",
                          return_value=123 if foreground else None), \
             patch.object(phonecontrol, "_login_foreground", return_value=False), \
             patch.object(phonecontrol, "_activate_phone_target", return_value=False), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.time, "sleep"):
            return phonecontrol.tap(x, y, button)

    def test_left_click_maps_normalized_coords_to_screen(self):
        mouse = FakeMouse()
        result = self._tap(mouse, 0.5, 0.25, "left")
        self.assertTrue(result["ok"])
        self.assertEqual((result["x"], result["y"]), (600, 200))
        self.assertEqual(mouse.calls, [
            ("move", 600, 200, 1000, 600, False),
            ("button", True, False, "left"),
            ("button", False, True, "left"),
        ])

    def test_right_click_uses_hid_right_button_and_releases_after_failure(self):
        mouse = FakeMouse(fail_on_click=True)
        result = self._tap(mouse, 0.1, 0.9, "right")
        self.assertFalse(result["ok"])
        self.assertIn("CH9329", result["msg"])
        self.assertEqual(mouse.calls[1][3], "right")
        self.assertEqual(mouse.calls[-1], ("button", False, True, "right"))

    def test_click_uses_current_cursor_without_moving(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=123), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.time, "sleep"):
            result = phonecontrol.click("left")
        self.assertTrue(result["ok"])
        self.assertNotIn("x", result)
        self.assertEqual(mouse.calls, [
            ("button", True, False, "left"),
            ("button", False, True, "left"),
        ])

    def test_move_maps_coordinate_without_clicking(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=123), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.move(0.25, 0.75)
        self.assertTrue(result["ok"])
        self.assertEqual((result["x"], result["y"]), (350, 500))
        self.assertEqual(mouse.calls, [
            ("move", 350, 500, 1000, 600, False),
        ])

    def test_cursor_position_maps_to_current_remote_control_region(self):
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol, "cursor_pos", return_value=(960, 270)):
            result = phonecontrol.cursor_position()
        self.assertAlmostEqual(result["x"], 0.5)
        self.assertAlmostEqual(result["y"], 0.25)
        self.assertEqual(result["target"], "desktop")

    def test_cursor_position_keeps_recent_hid_model_to_avoid_rebound(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol, "cursor_pos", return_value=(100, 100)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            moved = phonecontrol.move_relative(0.1, 0)
            # Windows 尚未消费完串口 HID 报告时，GetCursorPos 仍停在旧位置。
            position = phonecontrol.cursor_position()
        self.assertTrue(moved["ok"])
        self.assertEqual(mouse.calls[-1][1:3], (292, 100))
        self.assertAlmostEqual(position["x"], 292 / 1920)
        self.assertAlmostEqual(position["y"], 100 / 1080)

    def test_cursor_position_hides_cursor_outside_capture_region(self):
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol, "cursor_pos", return_value=(2200, 270)):
            self.assertIsNone(phonecontrol.cursor_position())

    def test_cursor_position_is_visible_but_blocked_when_game_window_is_background(self):
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=None), \
             patch.object(phonecontrol, "_login_foreground", return_value=False), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "cursor_pos", return_value=(600, 200)):
            result = phonecontrol.cursor_position()
        self.assertAlmostEqual(result["x"], 0.5)
        self.assertAlmostEqual(result["y"], 0.25)
        self.assertFalse(result["controllable"])

    def test_game_cursor_outside_window_is_clamped_to_visible_edge(self):
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=None), \
             patch.object(phonecontrol, "_login_foreground", return_value=False), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "cursor_pos", return_value=(50, 20)):
            result = phonecontrol.cursor_position()
        self.assertEqual((result["x"], result["y"]), (0.0, 0.0))
        self.assertFalse(result["controllable"])

    def test_first_phone_move_focuses_game_then_uses_ch9329(self):
        mouse = FakeMouse(route="hid")
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target",
                          side_effect=[None, None, 123]), \
             patch.object(phonecontrol, "_login_foreground", return_value=False), \
             patch.object(phonecontrol.login_overlay, "preview_hwnd", return_value=0), \
             patch.object(phonecontrol.window, "find_game_window", return_value=123), \
             patch.object(phonecontrol.window, "bring_to_front",
                          return_value=(True, "已前置")) as focus, \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "cursor_pos", return_value=(600, 200)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.move_relative(0.1, -0.25)
        self.assertTrue(result["ok"])
        self.assertEqual(result["route"], "hid")
        focus.assert_called_once_with()
        self.assertEqual(mouse._route, "hid")
        self.assertEqual(mouse.calls, [("move", 700, 50, 1000, 600, False)])
        self.assertEqual(mouse.strict_hid_calls, [("move", True)])

    def test_strict_hid_mouse_never_falls_back_to_software(self):
        sender = phonecontrol.input_sender.Sender(mode="soft", defer_start=True)
        with patch.object(phonecontrol.input_sender.sendinput,
                          "move_mouse_rel") as soft:
            with self.assertRaisesRegex(RuntimeError, "CH9329"):
                sender.mouse_move_rel(10, 20, strict_hid=True)
        soft.assert_not_called()

    def test_move_relative_scales_delta_to_region(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=123), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "cursor_pos", return_value=(600, 200)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.move_relative(0.1, -0.25)
        self.assertTrue(result["ok"])
        self.assertEqual((result["dx"], result["dy"]), (100, -150))
        self.assertEqual(mouse.calls, [("move", 700, 50, 1000, 600, False)])

    def test_move_relative_tracks_absolute_cursor_without_acceleration_drift(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol, "cursor_pos", return_value=(500, 400)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            first = phonecontrol.move_relative(0.1, 0.05)
            second = phonecontrol.move_relative(0.1, 0.05)
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual(mouse.calls, [
            ("move", 692, 454, 1920, 1080, False),
            ("move", 884, 508, 1920, 1080, False),
        ])

    def test_subpixel_relative_movement_is_carried_to_later_updates(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=123), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol, "cursor_pos", return_value=(600, 200)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            sent = [phonecontrol.move_relative(0.0004, 0) for _ in range(5)]
        self.assertEqual(sum(item["dx"] for item in sent), 2)
        self.assertEqual(mouse.calls[-1][1] - 600, 2)

    def test_move_relative_ignores_locked_desktop(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "locked"), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.move_relative(0.1, 0.2)
        self.assertTrue(result["ok"])
        self.assertTrue(result["ignored"])
        self.assertEqual(mouse.calls, [])

    def test_invalid_relative_delta_rejected(self):
        with self.assertRaises(ValueError):
            phonecontrol.move_relative(None, 0.1)
        with self.assertRaises(ValueError):
            phonecontrol.move_relative(0.1, float("nan"))

    def test_desktop_mode_controls_primary_monitor_when_game_closed(self):
        mouse = FakeMouse()
        result = self._tap(mouse, 0.5, 0.25, mode="desktop", foreground=False)
        self.assertTrue(result["ok"])
        self.assertEqual(result["target"], "desktop")
        self.assertEqual((result["x"], result["y"]), (960, 270))
        self.assertEqual(mouse.calls[0], ("move", 960, 270, 1920, 1080, False))

    def test_desktop_mode_uses_primary_monitor_rect_with_two_monitors(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 2560, 1440)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.time, "sleep"):
            result = phonecontrol.tap(0.25, 0.75, "left")
        self.assertTrue(result["ok"])
        self.assertEqual((result["x"], result["y"]), (640, 1080))
        self.assertEqual(result["target"], "desktop")

    def test_game_frame_behind_other_window_is_silently_ignored(self):
        mouse = FakeMouse()
        result = self._tap(mouse, 0.5, 0.5, mode="game_shot", foreground=False)
        self.assertTrue(result["ok"])
        self.assertTrue(result["ignored"])
        self.assertEqual(mouse.calls, [])

    def test_login_window_in_foreground_controls_game_client_region(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=None), \
             patch.object(phonecontrol, "_login_foreground", return_value=True), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 100, "top": 50, "width": 1000, "height": 600}), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.time, "sleep"):
            result = phonecontrol.tap(0.5, 0.25, "left")
        self.assertTrue(result["ok"])
        self.assertEqual(result["target"], "game")
        self.assertEqual((result["x"], result["y"]), (600, 200))
        self.assertEqual(mouse.calls, [
            ("move", 600, 200, 1000, 600, False),
            ("button", True, False, "left"),
            ("button", False, True, "left"),
        ])

    def test_locked_desktop_is_silently_ignored(self):
        mouse = FakeMouse()
        result = self._tap(mouse, 0.5, 0.5, mode="locked", foreground=False)
        self.assertTrue(result["ok"])
        self.assertTrue(result["ignored"])
        self.assertEqual(mouse.calls, [])

    def test_screen_region_mode_maps_to_configured_region(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with patch.object(phonecontrol.screen.grabber, "mode", "screen"), \
             patch.object(phonecontrol.window, "screen_region",
                          return_value={"left": 200, "top": 100, "width": 1366, "height": 768}), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.time, "sleep"):
            result = phonecontrol.tap(0.5, 0.5, "left")
        self.assertEqual(result["target"], "screen")
        self.assertEqual((result["x"], result["y"]), (883, 484))

    def test_invalid_coordinates_and_button_rejected(self):
        with self.assertRaises(ValueError):
            phonecontrol.tap(1.2, 0.5)
        with self.assertRaises(ValueError):
            phonecontrol.tap(0.5, -0.1)
        with self.assertRaises(ValueError):
            phonecontrol.tap(0.5, 0.5, "middle")

    def test_soft_sender_does_not_fallback_for_phone_control(self):
        soft = FakeMouse(route="soft")
        created = FakeMouse(route="soft")
        fake_bot = type("Bot", (), {"sender": soft})()
        with patch.object(phonecontrol.screen.grabber, "mode", "game_shot"), \
             patch.object(phonecontrol, "_active_target", return_value=123), \
             patch.object(phonecontrol.window, "game_client_region",
                          return_value={"left": 0, "top": 0, "width": 100, "height": 100}), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.input_sender, "Sender", return_value=created) as ctor:
            result = phonecontrol.tap(0.5, 0.5, "left")
        ctor.assert_called_once_with(mode="hid")
        self.assertFalse(result["ok"])
        self.assertEqual(soft.calls, [])
        self.assertTrue(created.closed)

    def test_owned_hid_sender_is_reused_between_moves(self):
        created = FakeMouse()
        fake_bot = type("Bot", (), {"sender": FakeMouse(route="soft")})()
        with patch.object(phonecontrol.screen.grabber, "mode", "desktop"), \
             patch.object(phonecontrol, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)), \
             patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.input_sender, "Sender", return_value=created) as ctor:
            first = phonecontrol.move(0.25, 0.5)
            second = phonecontrol.move(0.75, 0.5)
        self.assertTrue(first["ok"])
        self.assertTrue(second["ok"])
        ctor.assert_called_once_with(mode="hid")
        self.assertEqual(len(created.calls), 2)

    def test_route_returns_400_for_bad_payload(self):
        app = FastAPI()
        app.include_router(route.router)
        with TestClient(app) as client:
            bad = client.post("/api/phone-control/tap", json={"x": 2, "y": 0.5})
            self.assertEqual(bad.status_code, 400)
            bad_rel = client.post("/api/phone-control/move-rel", json={"dx": "bad", "dy": 0.1})
            self.assertEqual(bad_rel.status_code, 400)
            with patch.object(route.phonecontrol, "tap",
                              return_value={"ok": True, "button": "right"}) as tap:
                good = client.post("/api/phone-control/tap",
                                   json={"x": 0.25, "y": 0.75, "button": "right"})
            self.assertEqual(good.status_code, 200)
            tap.assert_called_once_with(0.25, 0.75, "right")
            with patch.object(route.phonecontrol, "click",
                              return_value={"ok": True, "button": "left"}) as click:
                current = client.post("/api/phone-control/tap", json={"button": "left"})
            self.assertEqual(current.status_code, 200)
            click.assert_called_once_with("left")
            with patch.object(route.phonecontrol, "move_relative",
                              return_value={"ok": True, "dx": 100, "dy": -50}) as move_rel:
                good_rel = client.post("/api/phone-control/move-rel",
                                       json={"dx": 0.1, "dy": -0.05})
            self.assertEqual(good_rel.status_code, 200)
            move_rel.assert_called_once_with(0.1, -0.05)

    def test_websocket_moves_then_clicks_on_the_same_connection(self):
        app = FastAPI()
        app.include_router(route.router)
        with TestClient(app) as client, \
             patch.object(route.phonecontrol, "move",
                          return_value={"ok": False, "msg": "离线"}) as move, \
             patch.object(route.phonecontrol, "move_relative",
                          return_value={"ok": False, "msg": "相对移动离线"}) as move_rel, \
             patch.object(route.phonecontrol, "tap",
                          return_value={"ok": True, "button": "right"}) as tap, \
             patch.object(route.phonecontrol, "click",
                          return_value={"ok": True, "button": "left"}) as click:
            with client.websocket_connect("/ws/phone-control") as websocket:
                websocket.send_json({"type": "move", "x": 0.2, "y": 0.3})
                move_response = websocket.receive_json()
                websocket.send_json({"type": "move_rel", "dx": 0.05, "dy": -0.1})
                move_rel_response = websocket.receive_json()
                websocket.send_json({
                    "type": "tap", "x": 0.4, "y": 0.5, "button": "right",
                })
                response = websocket.receive_json()
                websocket.send_json({"type": "tap", "button": "left"})
                click_response = websocket.receive_json()
        self.assertEqual(move_response, {"ok": False, "msg": "离线"})
        self.assertEqual(move_rel_response, {"ok": False, "msg": "相对移动离线"})
        self.assertEqual(response, {"ok": True, "button": "right"})
        self.assertEqual(click_response, {"ok": True, "button": "left"})
        move.assert_called_once_with(0.2, 0.3)
        move_rel.assert_called_once_with(0.05, -0.1)
        tap.assert_called_once_with(0.4, 0.5, "right")
        click.assert_called_once_with("left")

    def test_websocket_sends_authoritative_cursor_for_phone_prediction(self):
        app = FastAPI()
        app.include_router(route.router)
        with TestClient(app) as client, \
             patch.object(route.phonecontrol, "move_relative",
                          return_value={"ok": True, "dx": 10, "dy": 5}) as move_rel, \
             patch.object(route.phonecontrol, "cursor_position",
                          return_value={"x": 0.4, "y": 0.6, "target": "game"}) as cursor:
            with client.websocket_connect("/ws/phone-control") as websocket:
                websocket.send_json({"type": "cursor_sync", "id": 7, "delay_ms": 0})
                initial = websocket.receive_json()
                websocket.send_json({"type": "move_rel", "dx": 0.05, "dy": 0.1})
                websocket.send_json({"type": "cursor_sync", "id": 8, "delay_ms": 20})
                corrected = websocket.receive_json()
        self.assertEqual(initial, {
            "type": "cursor", "x": 0.4, "y": 0.6,
            "target": "game", "controllable": True, "id": 7,
        })
        self.assertEqual(corrected, {
            "type": "cursor", "x": 0.4, "y": 0.6,
            "target": "game", "controllable": True, "id": 8,
        })
        move_rel.assert_called_once_with(0.05, 0.1)
        self.assertGreaterEqual(cursor.call_count, 2)

    def test_relative_moves_accumulate_while_hid_sender_is_busy(self):
        pending = route._merge_relative_move(None, 0.1, -0.2)
        pending = route._merge_relative_move(pending, 0.25, 0.05)
        pending = route._merge_relative_move(pending, -0.05, 0.3)
        self.assertAlmostEqual(pending[0], 0.3)
        self.assertAlmostEqual(pending[1], 0.15)

    def test_worker_drops_stale_webrtc_move_sequences(self):
        async def run():
            calls = []

            async def send_json(_payload):
                return None

            with patch.object(
                    phonecontrol, "move",
                    side_effect=lambda x, y: calls.append((x, y)) or {"ok": True}):
                worker = route.PhoneControlWorker(send_json)
                worker.submit({"type": "move", "x": 0.1, "y": 0.2, "seq": 2})
                worker.submit({"type": "move", "x": 0.9, "y": 0.9, "seq": 1})
                await asyncio.sleep(0.05)
                await worker.close()
            self.assertEqual(calls, [(0.1, 0.2)])

        asyncio.run(run())

    def test_webrtc_config_and_datachannel_round_trip(self):
        try:
            from aiortc import RTCPeerConnection, RTCSessionDescription
        except ImportError:
            self.skipTest("aiortc 未安装")

        app = FastAPI()
        app.include_router(route.router)
        with TestClient(app) as client:
            cfg = client.get("/api/phone-control/webrtc/config")
            self.assertEqual(cfg.status_code, 200)
            self.assertTrue(cfg.json()["available"])
            self.assertIn("iceServers", cfg.json())

        moves, taps, keys = [], [], []
        with patch.dict(os.environ, {"TIMESAVER_WEBRTC_ICE_SERVERS": "[]"}), \
             patch.object(
                 phonecontrol, "move",
                 side_effect=lambda x, y: moves.append((x, y)) or {"ok": True}), \
             patch.object(
                 phonecontrol, "tap",
                 side_effect=lambda x, y, button="left":
                 taps.append((x, y, button)) or {"ok": True, "button": button}), \
             patch.object(
                 phonecontrol, "set_keys",
                 side_effect=lambda names:
                 keys.append(tuple(names)) or {"ok": True, "pressed": sorted(names)}):
            async def run():
                pc = RTCPeerConnection()
                move_channel = pc.createDataChannel(
                    "phone-move", ordered=False, maxRetransmits=0)
                control_channel = pc.createDataChannel(
                    "phone-control", ordered=True)
                opened = asyncio.Event()
                opened_count = {"n": 0}

                for channel in (move_channel, control_channel):
                    @channel.on("open")
                    def on_open():
                        opened_count["n"] += 1
                        if opened_count["n"] >= 2:
                            opened.set()

                gathered = asyncio.Event()

                @pc.on("icegatheringstatechange")
                def on_gather():
                    if pc.iceGatheringState == "complete":
                        gathered.set()

                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                if pc.iceGatheringState != "complete":
                    await asyncio.wait_for(gathered.wait(), 3.0)
                response = await route.r_webrtc.phone_control_webrtc_offer({
                    "sdp": pc.localDescription.sdp,
                    "type": pc.localDescription.type,
                })
                answer = json.loads(response.body)
                self.assertTrue(answer["ok"], answer)
                await pc.setRemoteDescription(RTCSessionDescription(
                    sdp=answer["sdp"], type=answer["type"]))
                await asyncio.wait_for(opened.wait(), 5.0)

                move_channel.send(struct.pack("<Iff", 1, 0.25, 0.5))
                for _ in range(30):
                    if moves:
                        break
                    await asyncio.sleep(0.02)
                self.assertEqual(moves[-1], (0.25, 0.5))

                control_channel.send(json.dumps({
                    "type": "tap", "x": 0.3, "y": 0.4,
                    "button": "left", "seq": 2,
                }))
                for _ in range(30):
                    if taps:
                        break
                    await asyncio.sleep(0.02)
                self.assertEqual(taps[-1], (0.3, 0.4, "left"))
                control_channel.send(json.dumps({
                    "type": "keyboard", "keys": ["right", "jump", "skill"],
                }))
                for _ in range(30):
                    if keys:
                        break
                    await asyncio.sleep(0.02)
                self.assertIn(("right", "jump", "skill"), keys)
                await route.r_webrtc._close_peer(answer["session_id"])
                await pc.close()

            asyncio.run(run())

    def test_hid_frame_sets_right_button_bit(self):
        frame = hid.relative_mouse_frame(buttons=hid.MOUSE_BTN_RIGHT)
        self.assertEqual(frame[4], hid.CMD_MOUSE_REL)
        self.assertEqual(frame[5], 0x01)       # relative mouse report id
        self.assertEqual(frame[6], 0x02)       # right button bit

    def test_desktop_capture_picks_windows_primary_monitor_with_two_displays(self):
        sct = type("FakeSct", (), {"monitors": [
            {"left": 0, "top": 0, "width": 3840, "height": 1080},      # virtual
            {"left": 1920, "top": 0, "width": 1920, "height": 1080},   # secondary
            {"left": 0, "top": 0, "width": 1920, "height": 1080},      # primary
        ]})()
        with patch.object(capture_screen, "primary_monitor_rect",
                          return_value=(0, 0, 1920, 1080)):
            chosen = capture_screen._primary_monitor(sct)
        self.assertEqual((chosen["left"], chosen["top"],
                          chosen["width"], chosen["height"]),
                         (0, 0, 1920, 1080))

    def test_desktop_capture_uses_primary_rect_when_mss_sizes_differ(self):
        sct = type("FakeSct", (), {"monitors": [
            {"left": 0, "top": 0, "width": 3840, "height": 1080},
            {"left": 1920, "top": 0, "width": 1920, "height": 1080},
        ]})()
        with patch.object(capture_screen, "primary_monitor_rect",
                          return_value=(0, 0, 2560, 1600)):
            chosen = capture_screen._primary_monitor(sct)
        self.assertEqual(chosen, {"left": 0, "top": 0,
                                  "width": 2560, "height": 1600})

    def test_phone_keyboard_maps_directions_and_configured_keys(self):
        sender = FakeMouse()
        fake_bot = FakePhoneBot(sender, {
            "jump_key": "AltRight",
            "skills": [{"key": "KeyQ"}, {"key": "KeyW"}],
        })
        with patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            first = phonecontrol.set_keys(["up", "left", "jump", "skill"])
            second = phonecontrol.set_keys(["right", "skill"])
            third = phonecontrol.set_keys([])
        self.assertEqual(first, {
            "ok": True, "pressed": ["AltRight", "KeyQ", "left", "up"],
        })
        self.assertEqual(second, {"ok": True, "pressed": ["KeyQ", "right"]})
        self.assertEqual(third, {"ok": True, "pressed": []})
        self.assertEqual(sender.calls, [
            ("keys", ("AltRight", "KeyQ", "left", "up"), True, False),
            ("keys", ("KeyQ", "right"), True, False),
            ("keys", ("AltRight", "left", "up"), False, True),
            ("keys", ("KeyQ", "right"), False, True),
        ])

    def test_phone_keyboard_missing_first_skill_still_moves(self):
        sender = FakeMouse()
        fake_bot = FakePhoneBot(sender, {
            "jump_key": "AltLeft",
            "skills": [{"key": ""}],
        })
        with patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.set_keys(["left", "skill"])
        self.assertEqual(result, {
            "ok": True, "pressed": ["left"], "missing": ["skill"],
        })
        self.assertEqual(sender.calls, [("keys", ("left",), True, False)])

    def test_phone_keyboard_rejects_movement_while_bot_runs(self):
        sender = FakeMouse()
        fake_bot = FakePhoneBot(sender, {"on": True})
        with patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            result = phonecontrol.set_keys(["left"])
        self.assertFalse(result["ok"])
        self.assertIn("挂机运行中", result["msg"])
        self.assertEqual(sender.calls, [])

    def test_phone_keyboard_never_falls_back_to_software(self):
        shared = FakeMouse(route="soft")
        created = FakeMouse(route="soft")
        fake_bot = FakePhoneBot(shared)
        with patch.object(phonecontrol.botrun, "game_bot", fake_bot), \
             patch.object(phonecontrol.input_sender, "Sender",
                          return_value=created) as ctor:
            result = phonecontrol.set_keys(["left"])
        self.assertFalse(result["ok"])
        self.assertIn("CH9329", result["msg"])
        ctor.assert_called_once_with(mode="hid")
        self.assertTrue(created.closed)
        self.assertEqual(shared.calls, [])
        self.assertEqual(created.calls, [])

    def test_stop_releases_phone_keys(self):
        sender = FakeMouse()
        fake_bot = FakePhoneBot(sender, {"jump_key": "KeyJ"})
        with patch.object(phonecontrol.botrun, "game_bot", fake_bot):
            phonecontrol.set_keys(["jump"])
            sender.calls.clear()
            phonecontrol.stop()
        self.assertIn(("keys", ("KeyJ",), False, True), sender.calls)
        self.assertEqual(phonecontrol.diagnostics()["keys_down"], [])

    def test_worker_queues_keyboard_states_and_releases_on_close(self):
        async def run():
            calls = []

            async def send_json(_payload):
                return None

            def fake_set_keys(keys):
                calls.append(tuple(keys))
                return {"ok": True, "pressed": sorted(keys)}

            with patch.object(phonecontrol, "set_keys", side_effect=fake_set_keys):
                worker = route.PhoneControlWorker(send_json)
                worker.submit({"type": "keyboard", "keys": ["left"]})
                worker.submit({"type": "keyboard", "keys": []})
                for _ in range(30):
                    if len(calls) >= 2:
                        break
                    await asyncio.sleep(0.01)
                await worker.close()
            return calls

        calls = asyncio.run(run())
        self.assertEqual(calls[:2], [("left",), ()])
        self.assertEqual(calls[-1], ())

    def test_worker_emits_keyboard_error_scope(self):
        async def run():
            sent = []

            async def send_json(payload):
                sent.append(payload)

            with patch.object(phonecontrol, "set_keys", return_value={
                    "ok": False, "msg": "挂机运行中"}):
                worker = route.PhoneControlWorker(send_json)
                worker.submit({"type": "keyboard", "keys": ["left"]})
                for _ in range(30):
                    if sent:
                        break
                    await asyncio.sleep(0.01)
                await worker.close()
            return sent

        sent = asyncio.run(run())
        self.assertEqual(sent[0], {
            "scope": "keyboard", "ok": False, "msg": "挂机运行中",
        })

    def test_websocket_routes_keyboard_state_before_tap(self):
        app = FastAPI()
        app.include_router(route.router)
        with patch.object(route.phonecontrol, "set_keys",
                          return_value={"ok": True, "pressed": []}) as set_keys, \
             patch.object(route.phonecontrol, "click",
                          return_value={"ok": True, "button": "left"}):
            with TestClient(app) as client, \
                 client.websocket_connect("/ws/phone-control") as websocket:
                websocket.send_json({
                    "type": "keyboard", "keys": ["up", "jump"],
                })
                websocket.send_json({"type": "tap", "button": "left"})
                response = websocket.receive_json()
        self.assertEqual(response, {"ok": True, "button": "left"})
        self.assertTrue(any(
            call.args == (("up", "jump"),) for call in set_keys.call_args_list
        ))

    def test_phone_mouse_button_holds_across_moves_and_releases(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with (
            patch.object(phonecontrol.screen.grabber, "mode", "game_shot"),
            patch.object(phonecontrol, "_active_target", return_value=123),
            patch.object(phonecontrol.window, "game_client_region",
                         return_value={"left": 100, "top": 50, "width": 1000, "height": 600}),
            patch.object(phonecontrol.botrun, "game_bot", fake_bot),
        ):
            down = phonecontrol.set_mouse_button(True, "left", 0.5, 0.25)
            moved = phonecontrol.move(0.75, 0.25)
            up = phonecontrol.set_mouse_button(False, "left")
        self.assertTrue(down["ok"])
        self.assertTrue(moved["ok"])
        self.assertTrue(up["ok"])
        self.assertEqual(phonecontrol.diagnostics()["mouse_button_down"], "")
        self.assertEqual(mouse.calls, [
            ("move", 600, 200, 1000, 600, False),
            ("button", True, False, "left"),
            ("move", 850, 200, 1000, 600, False),
            ("button", False, True, "left"),
        ])

    def test_stop_releases_phone_mouse_button(self):
        mouse = FakeMouse()
        fake_bot = type("Bot", (), {"sender": mouse})()
        with (
            patch.object(phonecontrol.screen.grabber, "mode", "desktop"),
            patch.object(phonecontrol, "primary_monitor_rect",
                         return_value=(0, 0, 1920, 1080)),
            patch.object(phonecontrol.botrun, "game_bot", fake_bot),
        ):
            self.assertTrue(phonecontrol.set_mouse_button(True, "left")["ok"])
            mouse.calls.clear()
            phonecontrol.stop()
        self.assertIn(("button", False, True, "left"), mouse.calls)
        self.assertEqual(phonecontrol.diagnostics()["mouse_button_down"], "")

    def test_worker_drains_move_before_release_and_releases_on_close(self):
        async def run():
            calls = []

            async def send_json(_payload):
                return None

            def fake_button(down, button="left", nx=None, ny=None):
                calls.append(("button", down, button, nx, ny))
                return {"ok": True}

            def fake_move(nx, ny):
                calls.append(("move", nx, ny))
                return {"ok": True}

            with (
                patch.object(phonecontrol, "set_mouse_button",
                             side_effect=fake_button),
                patch.object(phonecontrol, "move", side_effect=fake_move),
            ):
                worker = route.PhoneControlWorker(send_json)
                worker.submit({"type": "button", "down": True, "button": "left",
                               "x": 0.4, "y": 0.5})
                worker.submit({"type": "move", "x": 0.6, "y": 0.5})
                worker.submit({"type": "button", "down": False, "button": "left"})
                for _ in range(40):
                    if len(calls) >= 3:
                        break
                    await asyncio.sleep(0.01)
                await worker.close()
            return calls

        calls = asyncio.run(run())
        self.assertEqual(calls[:3], [
            ("button", True, "left", 0.4, 0.5),
            ("move", 0.6, 0.5),
            ("button", False, "left", None, None),
        ])
        self.assertEqual(calls[-1], ("button", False, "left", None, None))

    def test_http_and_websocket_route_mouse_button_state(self):
        app = FastAPI()
        app.include_router(route.router)
        with (
            patch.object(route.phonecontrol, "set_mouse_button",
                         return_value={"ok": True}) as set_button,
            patch.object(route.phonecontrol, "click",
                         return_value={"ok": True, "button": "left"}),
        ):
            with TestClient(app) as client:
                self.assertEqual(client.post("/api/phone-control/button", json={
                    "down": True, "button": "left", "x": 0.5, "y": 0.5,
                }).json(), {"ok": True})
                with client.websocket_connect("/ws/phone-control") as websocket:
                    websocket.send_json({
                        "type": "button", "down": False, "button": "left",
                    })
                    websocket.send_json({"type": "tap", "button": "left"})
                    response = websocket.receive_json()
        self.assertEqual(response, {"ok": True, "button": "left"})
        self.assertEqual(set_button.call_args_list[0].args,
                         (True, "left", 0.5, 0.5))
        self.assertEqual(set_button.call_args_list[-1].args,
                         (False, "left", None, None))

    def test_phone_type_text_sends_shifted_and_special_hid_keys(self):
        mouse = FakeMouse()
        fake_bot = FakePhoneBot(mouse)
        with (
            patch.object(phonecontrol.botrun, "game_bot", fake_bot),
            patch.object(phonecontrol.time, "sleep"),
        ):
            result = phonecontrol.type_text("Ab1@ \n\t\b")
        self.assertEqual(result, {"ok": True, "chars": 8})
        self.assertEqual(mouse.calls, [
            ("keys", ("ShiftLeft", "KeyA"), True, False),
            ("keys", ("ShiftLeft", "KeyA"), False, True),
            ("keys", ("KeyB",), True, False),
            ("keys", ("KeyB",), False, True),
            ("keys", ("Digit1",), True, False),
            ("keys", ("Digit1",), False, True),
            ("keys", ("ShiftLeft", "Digit2"), True, False),
            ("keys", ("ShiftLeft", "Digit2"), False, True),
            ("keys", ("Space",), True, False),
            ("keys", ("Space",), False, True),
            ("keys", ("Enter",), True, False),
            ("keys", ("Enter",), False, True),
            ("keys", ("Tab",), True, False),
            ("keys", ("Tab",), False, True),
            ("keys", ("Backspace",), True, False),
            ("keys", ("Backspace",), False, True),
        ])

    def test_phone_type_text_rejects_unsupported_unicode_and_holds(self):
        mouse = FakeMouse()
        fake_bot = FakePhoneBot(mouse)
        with (
            patch.object(phonecontrol.botrun, "game_bot", fake_bot),
            patch.object(phonecontrol.time, "sleep"),
        ):
            with self.assertRaisesRegex(ValueError, "不支持字符"):
                phonecontrol.type_text("密码")
            with self.assertRaisesRegex(ValueError, "最多输入"):
                phonecontrol.type_text("a" * 129)
            with patch.object(phonecontrol, "_phone_keys_down", {"left"}):
                held = phonecontrol.type_text("a")
            self.assertFalse(held["ok"])
            self.assertIn("松开", held["msg"])
            fake_bot.cfg["on"] = True
            running = phonecontrol.type_text("a")
            self.assertFalse(running["ok"])
            self.assertIn("挂机运行中", running["msg"])
        self.assertEqual(mouse.calls, [])

    def test_worker_and_http_route_queue_typed_text(self):
        async def run():
            calls = []

            async def send_json(_payload):
                return None

            def fake_type(text):
                calls.append(text)
                return {"ok": True, "chars": len(text)}

            with patch.object(phonecontrol, "type_text",
                              side_effect=fake_type):
                worker = route.PhoneControlWorker(send_json)
                worker.submit({"type": "type", "text": "Ab1"})
                for _ in range(30):
                    if calls:
                        break
                    await asyncio.sleep(0.01)
                await worker.close()
            return calls

        self.assertEqual(asyncio.run(run()), ["Ab1"])
        app = FastAPI()
        app.include_router(route.router)
        with patch.object(route.phonecontrol, "type_text",
                          return_value={"ok": True, "chars": 3}) as typed:
            with TestClient(app) as client:
                self.assertEqual(client.post(
                    "/api/phone-control/type", json={"text": "Ab1"}
                ).json(), {"ok": True, "chars": 3})
                with client.websocket_connect("/ws/phone-control") as websocket:
                    websocket.send_json({"type": "type", "text": "Xy2"})
        self.assertEqual(typed.call_args_list[0].args, ("Ab1",))
        self.assertIn(("Xy2",), [call.args for call in typed.call_args_list])


if __name__ == "__main__":
    unittest.main()
