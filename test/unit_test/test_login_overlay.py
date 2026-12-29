"""登录窗口叠加层：位置、透明度和窗口发现缓存。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from capture import login_overlay


CLIENT = {"left": 100, "top": 50, "width": 200, "height": 100}


class LoginOverlayTest(unittest.TestCase):
    def setUp(self):
        login_overlay.reset_state()

    def tearDown(self):
        login_overlay.reset_state()

    def test_composite_blends_alpha_at_screen_position(self):
        frame = np.full((100, 200, 3), (100, 100, 100), np.uint8)
        patch_img = np.zeros((20, 40, 4), np.uint8)
        patch_img[:, :, :3] = (0, 0, 200)
        patch_img[:, :, 3] = 128
        patch_img[0, 0, 3] = 0

        out = login_overlay.composite(
            frame, patch_img,
            {"left": 120, "top": 60, "width": 40, "height": 20}, CLIENT)

        self.assertEqual(tuple(out[0, 0]), (100, 100, 100))
        blended = tuple(int(v) for v in out[10, 30])
        self.assertGreaterEqual(blended[0], 40)
        self.assertLessEqual(blended[0], 60)
        self.assertGreaterEqual(blended[1], 40)
        self.assertLessEqual(blended[1], 60)
        self.assertGreaterEqual(blended[2], 140)
        self.assertLessEqual(blended[2], 160)
        self.assertEqual(tuple(out[40, 30]), (100, 100, 100))

    def test_composite_scales_window_to_native_game_resolution(self):
        frame = np.full((100, 200, 3), (10, 20, 30), np.uint8)
        patch_img = np.full((20, 40, 4), (40, 50, 60, 255), np.uint8)
        client = {"left": 0, "top": 0, "width": 400, "height": 200}
        rect = {"left": 100, "top": 50, "width": 100, "height": 50}

        out = login_overlay.composite(frame, patch_img, rect, client)

        # 屏幕坐标按一半缩放：窗口落在 x=50..100、y=25..50。
        self.assertEqual(tuple(out[10, 10]), (10, 20, 30))
        self.assertEqual(tuple(out[30, 60]), (40, 50, 60))
        self.assertEqual(tuple(out[60, 60]), (10, 20, 30))

    def test_overlay_skips_when_login_window_is_absent(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        with (
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=0),
        ):
            self.assertIs(login_overlay.overlay_frame(frame), frame)

    def test_overlay_skips_login_scan_outside_login_background(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        with (
            patch.object(login_overlay, "is_login_background", return_value=False),
            patch.object(login_overlay, "login_hwnd") as scan,
            patch.object(login_overlay, "_stop_window_capture") as stop,
        ):
            self.assertIs(login_overlay.overlay_frame(frame), frame)
        scan.assert_not_called()
        stop.assert_called_once_with()
        self.assertEqual(login_overlay.status()["hwnd"], 0)

    def test_background_asset_matches_login_screen_only(self):
        background = cv2.imread(str(login_overlay.BACKGROUND_FILE))
        self.assertIsNotNone(background)
        self.assertLess(login_overlay.background_diff(background), 1.0)
        self.assertTrue(login_overlay.is_login_background(background))
        self.assertTrue(login_overlay.status()["background"])

        # 实际游戏客户端经过渲染/JPEG 后会有轻微亮度差；纯背景仍应识别。
        brighter = np.clip(background.astype(np.int16) + 15, 0, 255).astype(np.uint8)
        self.assertLess(login_overlay.background_diff(brighter), 15.0)
        self.assertTrue(login_overlay.is_login_background(brighter))

        for name in ("error.png", "server.png"):
            other = cv2.imread(str(login_overlay.BACKGROUND_FILE.parent / name))
            self.assertIsNotNone(other)
            self.assertFalse(login_overlay.is_login_background(other), name)
        self.assertFalse(login_overlay.status()["background"])

    def test_background_and_panel_assets_composite_to_login_screen(self):
        background = cv2.imread(str(login_overlay.BACKGROUND_FILE))
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(background)
        self.assertIsNotNone(panel)
        self.assertEqual(panel.shape[2], 4)

        client = {"left": 123, "top": 192, "width": 1366, "height": 768}
        rect = {"left": 766, "top": 376, "width": 442, "height": 404}
        out = login_overlay.composite(background, panel, rect, client)

        self.assertTrue(np.array_equal(out[0, 0], background[0, 0]))
        self.assertGreater(int(np.abs(
            out[220, 800].astype(np.int16) - background[220, 800].astype(np.int16)
        ).max()), 20)
        # 已经叠过登录框的帧仍然算登录背景，避免连续调用时误关掉检测。
        self.assertTrue(login_overlay.is_login_background(out))

    def test_panel_asset_hides_account_area_without_keeping_phone_pixels(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(panel)
        cutout = panel[55:181, 41:391]
        self.assertEqual(int(cutout[:, :, 3].max()), 0)
        self.assertEqual(int(cutout[:, :, :3].max()), 0)
        self.assertGreater(int(panel[:, :, 3].max()), 0)

    def test_connect_button_matches_panel_but_not_plain_background(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        match = login_overlay.match_connect_button(panel)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.99)
        self.assertLessEqual(abs(x - 170), 2)
        self.assertLessEqual(abs(y - 190), 2)
        self.assertEqual((width, height), (105, 55))
        self.assertEqual(scale, 1.0)

        background = cv2.imread(str(login_overlay.BACKGROUND_FILE))
        self.assertIsNone(login_overlay.match_connect_button(background))

    def test_login_panel_template_ignores_changed_account_area(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        changed = panel.copy()
        changed[55:181, 41:391] = (7, 8, 9, 255)  # 换个账号/手机号
        match = login_overlay.match_login_panel(changed)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.99)
        self.assertEqual((x, y), (0, 0))
        self.assertEqual(scale, 1.0)
        self.assertLessEqual(width, panel.shape[1])
        self.assertLessEqual(height, panel.shape[0])

    def test_login_panel_matches_at_150_percent_windows_scaling(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        scaled = cv2.resize(panel, (663, 606), interpolation=cv2.INTER_LINEAR)
        match = login_overlay.match_login_panel(scaled)
        self.assertIsNotNone(match)
        self.assertGreater(match[0], 0.90)
        self.assertEqual(match[5], 1.5)

    def test_panel_match_is_cached_per_window(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        match = (1.0, 0, 0, panel.shape[1], panel.shape[0], 1.0)
        with patch.object(login_overlay, "match_login_panel",
                          return_value=match) as matcher:
            self.assertTrue(login_overlay.login_panel_matched(7, panel, now=10.0))
            self.assertTrue(login_overlay.login_panel_matched(7, panel, now=10.5))
            matcher.assert_called_once_with(panel)
            self.assertTrue(login_overlay.login_panel_matched(8, panel, now=10.6))
            self.assertEqual(matcher.call_count, 2)

    def test_hide_account_area_clears_only_cutout_pixels(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        filled = panel.copy()
        filled[55:181, 41:391] = (10, 20, 30, 255)
        hidden = login_overlay.hide_account_area(filled)
        self.assertEqual(int(hidden[55:181, 41:391].max()), 0)
        self.assertTrue(np.array_equal(hidden[0, 0], filled[0, 0]))
        self.assertTrue(np.array_equal(hidden[220, 220], filled[220, 220]))

    def test_cached_preview_overlays_without_scanning_login_window(self):
        frame = cv2.imread(str(login_overlay.BACKGROUND_FILE), cv2.IMREAD_COLOR)
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        rect = {"left": 766, "top": 376, "width": 442, "height": 404}
        login_overlay.remember_preview_frame(77, panel, rect)
        with (
            patch.object(login_overlay, "login_hwnd",
                         side_effect=AssertionError("preview must not scan windows")),
            patch.object(login_overlay, "capture_login",
                         side_effect=AssertionError("preview must not capture windows")),
            patch.object(login_overlay.window, "game_client_region",
                         return_value={"left": 123, "top": 192,
                                       "width": 1366, "height": 768}),
        ):
            out = login_overlay.overlay_cached_frame(frame)
        self.assertIsNot(out, frame)
        self.assertFalse(np.array_equal(out, frame))
        self.assertEqual(login_overlay.preview_hwnd(), 77)
        self.assertTrue(login_overlay.clear_preview_frame())
        self.assertEqual(login_overlay.preview_hwnd(), 0)

    def test_live_preview_scans_once_then_reuses_sanitized_cache(self):
        frame = cv2.imread(str(login_overlay.BACKGROUND_FILE), cv2.IMREAD_COLOR)
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        rect = {"left": 766, "top": 376, "width": 442, "height": 404}
        client = {"left": 123, "top": 192, "width": 1366, "height": 768}
        with (
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=77) as scan,
            patch.object(login_overlay, "capture_login", return_value=(panel, rect)) as capture,
            patch.object(login_overlay, "login_panel_matched", return_value=True),
            patch.object(login_overlay.window, "game_client_region", return_value=client),
        ):
            first = login_overlay.overlay_live_frame(frame, now=10.0)
        self.assertIsNot(first, frame)
        self.assertFalse(np.array_equal(first, frame))
        scan.assert_called_once_with(10.0)
        capture.assert_called_once_with(77)
        self.assertEqual(login_overlay.preview_hwnd(), 77)

        with (
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd",
                         side_effect=AssertionError("cached preview rescanned")),
            patch.object(login_overlay.window, "game_client_region", return_value=client),
        ):
            second = login_overlay.overlay_live_frame(frame, now=10.2)
        self.assertFalse(np.array_equal(second, frame))

    def test_live_preview_clears_cache_after_leaving_login_background(self):
        frame = cv2.imread(str(login_overlay.BACKGROUND_FILE), cv2.IMREAD_COLOR)
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        login_overlay.remember_preview_frame(
            77, panel, {"left": 766, "top": 376, "width": 442, "height": 404},
            source="live")
        with (
            patch.object(login_overlay, "is_login_background", return_value=False),
            patch.object(login_overlay, "_stop_window_capture") as stop,
        ):
            out = login_overlay.overlay_live_frame(frame, now=20.0)
        self.assertIs(out, frame)
        self.assertEqual(login_overlay.preview_hwnd(), 0)
        stop.assert_called_once_with()

    def test_live_preview_clears_stale_panel_when_login_window_disappears(self):
        frame = cv2.imread(str(login_overlay.BACKGROUND_FILE), cv2.IMREAD_COLOR)
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        login_overlay.remember_preview_frame(
            77, panel, {"left": 766, "top": 376, "width": 442, "height": 404},
            source="live")
        login_overlay._LIVE_PREVIEW["checked"] = 10.0
        with (
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=0),
            patch.object(login_overlay, "_stop_window_capture") as stop,
        ):
            out = login_overlay.overlay_live_frame(frame, now=10.6)
        self.assertIs(out, frame)
        self.assertEqual(login_overlay.preview_hwnd(), 0)
        stop.assert_called_once_with()

    def test_auto_login_cleanup_does_not_clear_mobile_preview_cache(self):
        panel = cv2.imread(str(login_overlay.PANEL_FILE), cv2.IMREAD_UNCHANGED)
        rect = {"left": 766, "top": 376, "width": 442, "height": 404}
        login_overlay.remember_preview_frame(77, panel, rect, source="live")
        self.assertFalse(login_overlay.clear_preview_frame("auto"))
        self.assertEqual(login_overlay.preview_hwnd(), 77)
        self.assertTrue(login_overlay.clear_preview_frame("live"))
        self.assertEqual(login_overlay.preview_hwnd(), 0)

    def test_capture_login_prefers_wgc_frame(self):
        frame = np.full((20, 40, 4), (30, 40, 50, 255), np.uint8)
        with (
            patch.object(login_overlay, "_capture_wgc_bgra", return_value=frame) as wgc,
            patch.object(login_overlay, "grab_window_bgra") as fallback,
            patch.object(login_overlay, "visible_rect", return_value={
                "left": 120, "top": 60, "width": 40, "height": 20}),
            patch.object(login_overlay.win32gui, "GetWindowRect",
                         return_value=(120, 60, 160, 80)),
        ):
            image, rect = login_overlay.capture_login(7)

        wgc.assert_called_once_with(7)
        fallback.assert_not_called()
        self.assertEqual(image.shape, (20, 40, 4))
        self.assertEqual(rect["left"], 120)

    def test_capture_login_falls_back_when_wgc_fails(self):
        frame = np.full((20, 40, 4), (30, 40, 50, 255), np.uint8)
        with (
            patch.object(login_overlay, "_capture_wgc_bgra",
                         side_effect=RuntimeError("WGC unavailable")),
            patch.object(login_overlay, "grab_window_bgra", return_value=frame) as fallback,
            patch.object(login_overlay, "visible_rect", return_value={
                "left": 120, "top": 60, "width": 40, "height": 20}),
            patch.object(login_overlay.win32gui, "GetWindowRect",
                         return_value=(120, 60, 160, 80)),
        ):
            image, _ = login_overlay.capture_login(7)

        fallback.assert_called_once_with(7)
        self.assertEqual(tuple(image[0, 0]), (30, 40, 50, 255))

    def test_window_capture_session_receives_frame_and_reuses_hwnd(self):
        source = np.full((8, 12, 4), (1, 2, 3, 255), np.uint8)
        instances = []

        class FakeCapture:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.handlers = {}
                self.stops = 0
                instances.append(self)

            def event(self, handler):
                self.handlers[handler.__name__] = handler
                return handler

            def start_free_threaded(self):
                control = type("Control", (), {"stop": self.stop})()
                self.handlers["on_frame_arrived"](
                    type("Frame", (), {"frame_buffer": source})(), control)
                return control

            def stop(self):
                self.stops += 1

        module = type("FakeModule", (), {"WindowsCapture": FakeCapture})()
        with patch.dict(sys.modules, {"windows_capture": module}):
            first = login_overlay._window_capture(77)
            second = login_overlay._window_capture(77)
            image, error, closed = first.latest(0.0)

        self.assertIs(first, second)
        self.assertEqual(len(instances), 1)
        self.assertEqual(instances[0].kwargs["window_hwnd"], 77)
        self.assertFalse(closed)
        self.assertEqual(error, "")
        self.assertTrue(np.array_equal(image, source))

        login_overlay.reset_state()
        self.assertEqual(instances[0].stops, 1)

    def test_overlay_captures_login_window_when_present(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        patch_img = np.full((20, 40, 4), (30, 40, 50, 255), np.uint8)
        with (
            patch.object(login_overlay, "is_login_background", return_value=True),
            patch.object(login_overlay, "login_hwnd", return_value=42),
            patch.object(login_overlay.window, "game_client_region", return_value=CLIENT),
            patch.object(login_overlay, "capture_login", return_value=(
                patch_img, {"left": 120, "top": 60, "width": 40, "height": 20})),
            patch.object(login_overlay, "login_panel_matched", return_value=True),
            patch.object(login_overlay, "hide_account_area", side_effect=lambda p: p),
        ):
            out = login_overlay.overlay_frame(frame)

        self.assertEqual(tuple(out[10, 30]), (30, 40, 50))
        self.assertEqual(tuple(out[0, 0]), (0, 0, 0))

    def test_login_window_filter_requires_visible_sized_process_window(self):
        with (
            patch.object(login_overlay.win32gui, "IsWindowVisible", return_value=True),
            patch.object(login_overlay.win32gui, "IsIconic", return_value=False),
            patch.object(login_overlay, "_cloaked", return_value=False),
            patch.object(login_overlay, "_is_login_process", return_value=True),
            patch.object(login_overlay, "visible_rect", return_value={
                "left": 0, "top": 0, "width": 320, "height": 240}),
        ):
            self.assertTrue(login_overlay._is_login_window(7))

            with patch.object(login_overlay, "visible_rect", return_value={
                    "left": 0, "top": 0, "width": 16, "height": 16}):
                self.assertFalse(login_overlay._is_login_window(7))

            with patch.object(login_overlay, "_is_login_process", return_value=False):
                self.assertFalse(login_overlay._is_login_window(7))

    def test_login_process_name_matches_sdologin_only(self):
        with (
            patch.object(login_overlay.window, "_window_pid", return_value=123),
            patch.object(login_overlay, "_process_path", return_value=r"C:\Games\sdologin.exe"),
        ):
            self.assertTrue(login_overlay._is_login_process(7))
        with (
            patch.object(login_overlay.window, "_window_pid", return_value=124),
            patch.object(login_overlay, "_process_path", return_value=r"C:\Games\TimeSaver_Classic.exe"),
        ):
            self.assertFalse(login_overlay._is_login_process(7))

    def test_window_scan_also_checks_child_windows(self):
        def enum_windows(cb, _):
            cb(10, None)

        def enum_children(hwnd, cb, _):
            self.assertEqual(hwnd, 10)
            cb(11, None)

        with (
            patch.object(login_overlay.win32gui, "EnumWindows", side_effect=enum_windows),
            patch.object(login_overlay.win32gui, "EnumChildWindows", side_effect=enum_children),
            patch.object(login_overlay, "_is_login_window", side_effect=lambda h: h == 11),
            patch.object(login_overlay, "visible_rect", return_value={"width": 200, "height": 100}),
        ):
            self.assertEqual(login_overlay._scan_login_window(), 11)

    def test_window_scan_is_cached_briefly(self):
        with patch.object(login_overlay, "_scan_login_window", return_value=42) as scan:
            self.assertEqual(login_overlay.login_hwnd(now=10.0), 42)
            self.assertEqual(login_overlay.login_hwnd(now=10.1), 42)
            scan.assert_called_once_with()

        with patch.object(login_overlay, "_scan_login_window", return_value=0) as scan:
            self.assertEqual(login_overlay.login_hwnd(now=10.3), 0)
            scan.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
