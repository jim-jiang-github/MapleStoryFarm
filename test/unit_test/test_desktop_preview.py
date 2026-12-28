# -*- coding: utf-8 -*-
"""游戏窗口丢失时回退预览桌面画面的测试。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-desktop-preview-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from capture import screen  # noqa: E402


class DesktopPreviewTest(unittest.TestCase):
    def test_game_shot_is_the_default_capture_source(self):
        grabber = screen.Grabber()
        self.assertEqual(grabber.prefer, "game_shot")
        self.assertEqual(grabber.mode, "game_shot")
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertRegex(
            html, r'<option value="game_shot" selected>游戏截图</option>')
        self.assertIn('s.capture_prefer : "game_shot"', html)

    def test_game_shot_falls_back_to_primary_monitor(self):
        grabber = screen.Grabber()
        grabber.prefer = "game_shot"
        sct = SimpleNamespace(
            monitors=[{"left": 0, "top": 0, "width": 1920, "height": 1080},
                      {"left": 0, "top": 0, "width": 1366, "height": 768}],
            grab=lambda monitor: np.zeros((1080, 1920, 4), np.uint8),
        )
        with patch.object(screen.window, "find_game_window", return_value=None):
            frame, mode = grabber._grab(sct, None, None)
        self.assertEqual(mode, "desktop")
        self.assertEqual(frame.shape, (1080, 1920, 3))

    def test_window_mode_falls_back_when_window_missing(self):
        grabber = screen.Grabber()
        grabber.prefer = "window"
        sct = SimpleNamespace(
            monitors=[{"left": 0, "top": 0, "width": 1920, "height": 1080}],
            grab=lambda monitor: np.zeros((1080, 1920, 4), np.uint8),
        )
        with patch.object(screen.window, "find_game_window", return_value=None):
            frame, mode = grabber._grab(sct, None, None)
        self.assertEqual(mode, "desktop")
        self.assertEqual(frame.shape, (1080, 1920, 3))

    def test_stream_hides_annotations_on_desktop_frame(self):
        source = (ROOT / "webui" / "web" / "routes" / "stream.py").read_text(
            encoding="utf-8")
        self.assertIn(
            "statusbars.hp_active() and not screen.grabber.desktop_mode", source)

    def test_frontend_labels_desktop_preview(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('s.capture_mode === "desktop"', html)
        self.assertIn("桌面画面", html)

    def test_locked_desktop_has_dedicated_capture(self):
        source = (ROOT / "webui" / "capture" / "screen.py").read_text(
            encoding="utf-8")
        self.assertIn("def grab_locked_screen", source)
        self.assertIn('return frame, "locked"', source)
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("锁屏画面", html)

    def test_locked_state_takes_priority_over_game_window(self):
        grabber = screen.Grabber()
        grabber.prefer = "game_shot"
        sct = SimpleNamespace(
            monitors=[{"left": 0, "top": 0, "width": 1366, "height": 768}],
            grab=lambda monitor: np.full((768, 1366, 4), 30, np.uint8),
        )
        frame = np.full((768, 1366, 3), 200, np.uint8)
        with (
            patch.object(screen, "_input_desktop_locked", return_value=True),
            patch.object(screen.window, "find_game_window", return_value=None),
            patch.object(screen, "grab_window", return_value=frame) as grab_game,
            patch.object(screen, "grab_locked_screen", return_value=frame) as grab_locked,
        ):
            got, mode = grabber._grab(sct, None, None)
        grab_game.assert_not_called()
        grab_locked.assert_called_once()
        self.assertEqual(mode, "locked")
        self.assertEqual(got.shape, (768, 1366, 3))

    def test_locked_capture_falls_back_when_secure_desktop_unavailable(self):
        grabber = screen.Grabber()
        fallback = np.full((768, 1366, 4), 30, np.uint8)
        sct = SimpleNamespace(
            monitors=[{"left": 0, "top": 0, "width": 1366, "height": 768}],
            grab=lambda monitor: fallback,
        )
        with (
            patch.object(screen, "_input_desktop_locked", return_value=True),
            patch.object(screen, "grab_locked_screen", return_value=None),
            patch.object(screen, "lock_capture_error", return_value=""),
        ):
            got, mode = grabber._grab(sct, None, None)
        self.assertEqual(mode, "locked")
        self.assertEqual(got.shape, (768, 1366, 3))
        self.assertIn("无法抓取锁屏", grabber.locked_capture_error)
        self.assertIn("锁屏画面抓取失败", grabber.error)

    def test_locked_capture_uses_input_desktop_access_and_restores_desktop(self):
        calls = []
        width, height = 4, 3

        class FakeUser32:
            def OpenInputDesktop(self, _flags, _inherit, access):
                calls.append(("open", access))
                return 500

            def GetCurrentThreadId(self):
                return 1

            def GetThreadDesktop(self, thread_id):
                calls.append(("thread", thread_id))
                return 600

            def SetThreadDesktop(self, desk):
                calls.append(("desktop", desk))
                return 1

            def GetSystemMetrics(self, index):
                return width if index == 0 else height

            def GetDC(self, index):
                calls.append(("dc", index))
                return 400

            def ReleaseDC(self, _index, hdc):
                calls.append(("release", hdc))

            def CloseDesktop(self, desk):
                calls.append(("close", desk))

        class FakeGdi32:
            def CreateCompatibleDC(self, hdc):
                calls.append(("mdc", hdc))
                return 200

            def CreateCompatibleBitmap(self, hdc, w, h):
                calls.append(("bmp", hdc, w, h))
                return 300

            def SelectObject(self, mdc, bmp):
                calls.append(("select", mdc, bmp))
                return 700

            def BitBlt(self, *_args):
                calls.append(("blt",))
                return 1

            def GetDIBits(self, _mdc, _bmp, _start, _height, buf, _bi, _usage):
                import ctypes
                ctypes.memset(ctypes.addressof(buf), 77, width * height * 4)
                return height

            def DeleteObject(self, handle):
                calls.append(("delete-object", handle))

            def DeleteDC(self, hdc):
                calls.append(("delete-dc", hdc))

        class FakeKernel32:
            def GetCurrentThreadId(self):
                return 1

        fake_windll = SimpleNamespace(
            user32=FakeUser32(), gdi32=FakeGdi32(), kernel32=FakeKernel32())
        with patch.object(screen.ctypes, "windll", fake_windll):
            frame = screen.grab_locked_screen()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (height, width, 3))
        self.assertTrue(np.all(frame == 77))
        self.assertIn(("open", 0x10000000), calls)
        self.assertIn(("desktop", 500), calls)
        self.assertIn(("desktop", 600), calls)
        self.assertIn(("close", 500), calls)

    def test_locked_frame_clears_window_found_flag(self):
        # 直接验证帧标记逻辑所在代码，不启动真实抓屏线程。
        source = (ROOT / "webui" / "capture" / "screen.py").read_text(
            encoding="utf-8")
        self.assertIn('mode not in ("desktop", "locked")', source)
        self.assertIn('mode in ("desktop", "locked")', source)
        reconnect_source = (ROOT / "webui" / "runtime" / "reconnect.py").read_text(
            encoding="utf-8")
        self.assertIn("_desktop_busy()", reconnect_source)


if __name__ == "__main__":
    unittest.main()
