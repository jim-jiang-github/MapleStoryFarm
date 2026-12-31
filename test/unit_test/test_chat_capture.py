"""聊天栏裁剪接口的离线回归测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TIMESAVER_DATA_DIR",
    tempfile.mkdtemp(prefix="timesaver-chat-capture-"),
)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from vision import chat  # noqa: E402


class ChatCaptureTest(unittest.TestCase):
    def test_default_crop_contains_only_the_chat_line(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[704:714, 8:680] = 200
        frame[714:716, 8:680] = 50

        crop = chat.crop_chat_text(frame, scale=1.0)

        self.assertEqual(crop.shape, (10, 672, 3))
        self.assertTrue(np.all(crop == 200))

    def test_crop_scales_for_ocr_without_changing_the_source(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        original = frame.copy()

        crop = chat.crop_chat_text(frame, scale=2.0)

        self.assertEqual(crop.shape, (20, 1344, 3))
        np.testing.assert_array_equal(frame, original)

    def test_invalid_crop_settings_are_rejected(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            chat.crop_chat_text(frame, box=(0.2, 0.5, 0.1, 0.6))
        with self.assertRaises(ValueError):
            chat.crop_chat_text(frame, scale=0)


if __name__ == "__main__":
    unittest.main()
