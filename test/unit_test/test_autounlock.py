# -*- coding: utf-8 -*-
"""锁屏手动解锁：字符映射、锁屏检测、配置、过程记录、输入和接口测试。

测试不触碰真实串口、当前桌面或用户配置。
"""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-autounlock-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from runtime import autounlock  # noqa: E402
from web.routes import autounlock as route  # noqa: E402


class FakeSender:
    def __init__(self):
        self.calls = []
        self.mouse_calls = []
        self.exclusive_owner = ""
        self.owner_at_send = []

    def begin_exclusive(self, owner):
        if self.exclusive_owner and self.exclusive_owner != owner:
            return False
        self.exclusive_owner = owner
        return True

    def end_exclusive(self, owner):
        if self.exclusive_owner != owner:
            return False
        self.exclusive_owner = ""
        return True

    def set_keys(self, names, down, force=False):
        if self.exclusive_owner and not force:
            return False, self.active_route()
        self.owner_at_send.append(self.exclusive_owner)
        self.calls.append((tuple(names), bool(down), bool(force)))
        return True, self.active_route()

    def active_route(self):
        return "hid"

    def mouse_move_abs(self, x, y, width, height, force=False):
        self.mouse_calls.append(("move", x, y, width, height, force))
        return self.active_route()

    def mouse_button(self, down, force=False):
        self.mouse_calls.append(("button", bool(down), force))
        return self.active_route()


def _fake_get_user_object(name):
    def fake(_desk, _info, buf, _size, length):
        buf.value = name
        return 1
    return fake


class AutoUnlockTest(unittest.TestCase):
    def setUp(self):
        with autounlock._lock:
            self._state = copy.deepcopy(autounlock._state)
        with autounlock._lock:
            autounlock._state.clear()
            autounlock._state.update({
                "configured": False,
                "click_x": 0.5,
                "click_y": 0.56,
                "busy": False,
                "stage": "idle",
                "step": "",
                "trace": [],
                "last_result": "",
                "last_attempt": None,
                "error": "",
            })

    def tearDown(self):
        with autounlock._lock:
            autounlock._state.clear()
            autounlock._state.update(self._state)

    def test_char_keys_covers_ascii_password(self):
        cases = {
            "a": ((), "KeyA"), "Z": (("ShiftLeft",), "KeyZ"),
            "7": ((), "Digit7"), " ": ((), "Space"),
            "!": (("ShiftLeft",), "Digit1"),
            "?": (("ShiftLeft",), "Slash"),
            "-": ((), "Minus"), "_": (("ShiftLeft",), "Minus"),
        }
        for char, expected in cases.items():
            with self.subTest(char=char):
                self.assertEqual(autounlock.char_keys(char), expected)
        self.assertIsNone(autounlock.char_keys("中"))

    def test_locked_detection_uses_input_desktop_name(self):
        u32 = autounlock.ctypes.windll.user32
        with (
            patch.object(u32, "OpenInputDesktop", return_value=123),
            patch.object(u32, "GetUserObjectInformationW",
                         side_effect=_fake_get_user_object("Default")),
            patch.object(u32, "CloseDesktop"),
        ):
            self.assertFalse(autounlock.is_locked())
        with (
            patch.object(u32, "OpenInputDesktop", return_value=123),
            patch.object(u32, "GetUserObjectInformationW",
                         side_effect=_fake_get_user_object("Winlogon")),
            patch.object(u32, "CloseDesktop"),
        ):
            self.assertTrue(autounlock.is_locked())
        with patch.object(u32, "OpenInputDesktop", return_value=0):
            self.assertTrue(autounlock.is_locked())

    def test_configure_saves_password_and_status_hides_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / "autounlock.json"
            with (
                patch.object(autounlock, "CONFIG_FILE", config_file),
                patch.object(autounlock, "_sender", return_value=None),
                patch.object(autounlock, "is_locked", return_value=False),
            ):
                data = autounlock.configure(enabled=True, password="Ab1!")
                saved = json.loads(config_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["password"], "Ab1!")
                self.assertNotIn("enabled", saved)
                self.assertEqual(saved["click_x"], 0.5)
                self.assertEqual(saved["click_y"], 0.56)
                self.assertTrue(data["configured"])
                self.assertNotIn("enabled", data)
                self.assertNotIn("password", data)
                self.assertNotIn("Ab1!", json.dumps(data))
                with self.assertRaises(ValueError):
                    autounlock.configure(password="密码")

    def test_unlock_once_sends_password_through_current_input_route(self):
        sender = FakeSender()
        with (
            patch.object(autounlock, "_sender", return_value=sender),
            patch.object(autounlock, "is_locked", return_value=False),
            patch.object(autounlock.time, "sleep"),
        ):
            ok, detail = autounlock.unlock_once("Ab1!")
        self.assertTrue(ok)
        self.assertEqual(detail, "已解锁")
        down = [names for names, pressed, _force in sender.calls if pressed]
        self.assertEqual(down, [
            ("ShiftLeft", "KeyA"),
            ("KeyB",),
            ("Digit1",),
            ("ShiftLeft", "Digit1"),
            ("Enter",),
        ])
        self.assertEqual(
            [item[0] for item in sender.mouse_calls],
            ["move", "button", "button"])
        self.assertEqual(sender.mouse_calls[1:], [
            ("button", True, True), ("button", False, True)])
        self.assertEqual(sender.owner_at_send,
                         ["autounlock"] * len(sender.calls))
        self.assertEqual(sender.exclusive_owner, "")
        messages = [item["message"] for item in autounlock._state["trace"]]
        self.assertEqual(messages[0], "开始手动解锁")
        self.assertTrue(any("正在点击登录输入框" in msg for msg in messages))
        self.assertTrue(any("正在输入第 4/4 个字符" in msg for msg in messages))
        self.assertEqual(messages[-1], "解锁成功")
        self.assertNotIn("Ab1!", json.dumps(autounlock._state))

    def test_unlock_refuses_when_other_automation_owns_input(self):
        sender = FakeSender()
        sender.exclusive_owner = "other"
        with (
            patch.object(autounlock, "_sender", return_value=sender),
            patch.object(autounlock.time, "sleep"),
        ):
            ok, detail = autounlock.unlock_once("abc")
        self.assertFalse(ok)
        self.assertIn("其他自动输入", detail)
        self.assertEqual(sender.calls, [])
        self.assertEqual(sender.exclusive_owner, "other")

    def test_unlock_once_reports_missing_input_route(self):
        with (
            patch.object(autounlock, "_sender", return_value=None),
            patch.object(autounlock.time, "sleep"),
        ):
            ok, detail = autounlock.unlock_once("abc")
        self.assertFalse(ok)
        self.assertIn("输入出口", detail)

    def test_unlock_now_succeeds_without_retry(self):
        cfg = {"password": "abc"}
        with (
            patch.object(autounlock, "_load_config", return_value=cfg),
            patch.object(autounlock, "is_locked", return_value=True),
            patch.object(autounlock, "unlock_once",
                         return_value=(True, "已解锁")),
            patch.object(autounlock.time, "sleep"),
        ):
            result = autounlock.unlock_now()
        self.assertTrue(result["ok"])
        self.assertEqual(autounlock._state["last_result"], "success")

        with (
            patch.object(autounlock, "_load_config", return_value=cfg),
            patch.object(autounlock, "is_locked", return_value=False),
            patch.object(autounlock, "unlock_once") as unlock,
        ):
            blocked = autounlock.unlock_now()
        self.assertFalse(blocked["ok"])
        unlock.assert_not_called()

    def test_start_loads_password_without_auto_unlock_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / "autounlock.json"
            config_file.write_text(
                json.dumps({"enabled": True, "password": "abc"}),
                encoding="utf-8")
            with patch.object(autounlock, "CONFIG_FILE", config_file):
                autounlock.start()
                data = autounlock.status()
        self.assertTrue(data["configured"])
        self.assertNotIn("enabled", data)
        self.assertFalse(hasattr(autounlock, "_worker"))
        self.assertFalse(hasattr(autounlock, "_loop"))

    def test_unlock_failure_records_failed_stage_and_reason(self):
        sender = FakeSender()
        with (
            patch.object(autounlock, "_sender", return_value=sender),
            patch.object(autounlock, "_send_keys",
                         side_effect=RuntimeError("HID 设备断开")),
            patch.object(autounlock.time, "sleep"),
        ):
            ok, detail = autounlock.unlock_once("abc")
        self.assertFalse(ok)
        self.assertIn("HID 设备断开", detail)
        last = autounlock._state["trace"][-1]
        self.assertEqual(last["stage"], "failed")
        self.assertEqual(last["level"], "error")
        self.assertIn("HID 设备断开", last["message"])
        self.assertEqual(autounlock._state["last_result"], "failed")

    def test_manual_precheck_failure_is_visible_in_trace(self):
        with (
            patch.object(autounlock, "_load_config",
                         return_value={"password": "abc"}),
            patch.object(autounlock, "is_locked", return_value=False),
        ):
            result = autounlock.unlock_now()
        self.assertFalse(result["ok"])
        self.assertIn("当前没有锁屏", result["msg"])
        self.assertIn("当前没有锁屏", autounlock._state["trace"][-1]["message"])

    def test_concurrent_unlock_is_rejected(self):
        sender = FakeSender()
        self.assertTrue(autounlock._unlock_gate.acquire(blocking=False))
        try:
            with (
                patch.object(autounlock, "_sender", return_value=sender),
                patch.object(autounlock.time, "sleep"),
            ):
                ok, detail = autounlock.unlock_once("abc")
        finally:
            autounlock._unlock_gate.release()
        self.assertFalse(ok)
        self.assertIn("正在进行", detail)
        self.assertEqual(sender.calls, [])

    def test_routes_save_without_echoing_password(self):
        app = FastAPI()
        app.include_router(route.router)
        client = TestClient(app)
        status = {"enabled": False, "configured": False}
        with (
            patch.object(route.autounlock, "status", return_value=status),
            patch.object(route.autounlock, "configure",
                         return_value=status) as configure,
            patch.object(route.autounlock, "unlock_now",
                         return_value={"ok": True}),
        ):
            self.assertEqual(client.get("/api/autounlock/status").json(), status)
            saved = client.post("/api/autounlock/set",
                                json={"enabled": True, "password": "abc"})
            self.assertEqual(saved.status_code, 200)
            configure.assert_called_once_with(
                enabled=True, password="abc")
            self.assertNotIn("abc", json.dumps(saved.json()))
            self.assertEqual(
                client.post("/api/autounlock/unlock", json={}).json(),
                {"ok": True},
            )
        bad = client.post("/api/autounlock/set", json={})
        self.assertEqual(bad.status_code, 400)

    def test_frontend_and_server_wire_up_autounlock(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="autoUnlockPassword"', 'type="password"',
            'id="autoUnlockTrace"', 'id="autoUnlockNow"',
            'id="lockUnlockLayer" hidden',
            "/api/autounlock/status",
            "/api/autounlock/set", "/api/autounlock/unlock",
        ):
            self.assertIn(token, html)
        self.assertNotIn('id="autoUnlockRow"', html)
        self.assertNotIn('id="autoUnlockStat"', html)
        overlay_start = html.index('<div id="lockUnlockLayer"')
        overlay_end = html.index('<div id="profileDock"', overlay_start)
        overlay = html[overlay_start:overlay_end]
        self.assertIn('id="autoUnlockPassword"', overlay)
        self.assertIn('id="autoUnlockPasswordRow"', overlay)
        self.assertIn('id="lockUnlockState"', overlay)
        self.assertRegex(overlay, r'id="lockUnlockState"[^>]*\shidden')
        self.assertNotIn("点击按钮解锁；留空则使用已保存密码", html)
        self.assertIn("lockUnlockState.hidden = !showState", html)
        self.assertIn("autoUnlockPasswordRow.hidden = !!s.busy", html)
        self.assertIn("autoUnlockNow.hidden = !!s.busy || !s.locked", html)
        self.assertIn('id="autoUnlockNow"', overlay)
        self.assertIn('id="autoUnlockTrace"', overlay)
        self.assertNotIn('id="autoUnlockPassword"', html[overlay_end:])
        self.assertIn('lockUnlockLayer.hidden = !wantUnlockPreview', html)
        self.assertNotIn('id="autoUnlockEnabled"', html)
        self.assertNotIn("锁屏自动解锁", html)
        import server
        paths = {r.path for r in server.app.routes}
        self.assertIn("/api/autounlock/status", paths)
        self.assertIn("/api/autounlock/set", paths)
        self.assertIn("/api/autounlock/unlock", paths)
        names = {name for name, _start, _stop in server.services.resources}
        self.assertIn("autounlock", names)

    def test_stats_exposes_locked_state(self):
        source = (ROOT / "webui" / "web" / "routes" / "status.py").read_text(
            encoding="utf-8")
        self.assertIn("desktop_locked", source)
        self.assertIn("locked_capture_error", source)
        self.assertIn("autounlock.is_locked()", source)


if __name__ == "__main__":
    unittest.main()
