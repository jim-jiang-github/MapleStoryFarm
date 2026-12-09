"""Standalone debug-frame image loading and cycling tests."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from capture import screen
from capture.debugframes import DebugFrameSequence


class DebugFrameSequenceTest(unittest.TestCase):
    def test_loads_images_in_name_order_and_cycles(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cv2.imwrite(str(folder / "02.png"), np.full((8, 10, 3), 80, np.uint8))
            cv2.imwrite(str(folder / "01.png"), np.full((6, 12, 3), 20, np.uint8))
            (folder / "ignored.txt").write_text("not an image", encoding="utf-8")

            frames = DebugFrameSequence(folder)
            first, name, index, count = frames.next_frame()
            self.assertEqual((name, index, count), ("01.png", 1, 2))
            self.assertEqual(first.shape, (6, 12, 3))
            second, name, index, count = frames.next_frame()
            self.assertEqual((name, index, count), ("02.png", 2, 2))
            self.assertEqual(second.shape, (8, 10, 3))
            _, name, index, _ = frames.next_frame()
            self.assertEqual((name, index), ("01.png", 1))

    def test_empty_directory_uses_black_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = DebugFrameSequence(tmp)
            frame, name, index, count = frames.next_frame()
            self.assertEqual((name, index, count), ("空白画面", 1, 1))
            self.assertEqual(frame.shape, (768, 1366, 3))
            self.assertEqual(int(frame.sum()), 0)

    def test_missing_directory_is_created_and_uses_black_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "debug_frames"
            frames = DebugFrameSequence(folder)
            self.assertTrue(folder.is_dir())
            frame, name, index, count = frames.next_frame()
            self.assertEqual((name, index, count), ("空白画面", 1, 1))
            self.assertEqual(frame.shape, (768, 1366, 3))
            self.assertEqual(int(frame.sum()), 0)

    def test_unreadable_image_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.png"
            path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "broken.png"):
                DebugFrameSequence(tmp)


class DebugWindowCaptureTest(unittest.TestCase):
    class EmptyFrames:
        def next_frame(self):
            return np.zeros((80, 120, 3), np.uint8), "空白画面", 1, 1

    def test_debug_mode_captures_simulator_window_when_available(self):
        grabber = screen.Grabber()
        grabber.debug_frames = self.EmptyFrames()
        frame = np.full((90, 130, 3), 255, np.uint8)
        with (
            patch.object(screen.window, "find_debug_window", return_value=123),
            patch.object(screen, "grab_window", return_value=frame),
        ):
            result = grabber._next_debug_frame()

        self.assertEqual(result[1:], ("debug_simulator", "输入模拟器", 1, 1))
        self.assertEqual(result[0].shape, (90, 130, 3))

    def test_debug_mode_falls_back_to_saved_frames_without_simulator(self):
        grabber = screen.Grabber()
        grabber.debug_frames = self.EmptyFrames()
        with patch.object(screen.window, "find_debug_window", return_value=None):
            result = grabber._next_debug_frame()

        self.assertEqual(result[1:], ("debug_frames", "空白画面", 1, 1))

    def test_debug_client_is_not_mistaken_for_real_game_window(self):
        def enum_windows(callback, extra):
            callback(123, extra)

        with (
            patch.object(screen.window.win32gui, "FindWindow", return_value=None),
            patch.object(screen.window.win32gui, "IsWindowVisible",
                         return_value=True),
            patch.object(screen.window.win32gui, "GetWindowText",
                         return_value=screen.window.DEBUG_WINDOW_TITLE),
            patch.object(screen.window.win32gui, "EnumWindows",
                         side_effect=enum_windows),
        ):
            result = screen.window.find_game_window()

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
