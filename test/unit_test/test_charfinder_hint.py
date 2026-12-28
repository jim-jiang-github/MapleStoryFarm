# -*- coding: utf-8 -*-
"""人物名字牌识别：左下角真实名牌与错误相似白字的回归。"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msf-char-hint-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision import charfinder  # noqa: E402


def _glyph_template():
    tpl = np.zeros((18, 55), np.uint8)
    cv2.putText(tpl, "AB7", (1, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, 255, 2, cv2.LINE_AA)
    return tpl


class CharacterFinderHintTests(unittest.TestCase):
    def setUp(self):
        self.tpl = _glyph_template()
        self.mask = charfinder._tpl_mask_at(self.tpl, 1.0)
        self.th, self.tw = self.mask.shape[:2]
        self.crop = self.tpl[:self.th, :self.tw]
        with charfinder.char_lock:
            keys = ("tpl", "tpl_w", "box", "last_box", "misses",
                    "thresh", "nav_hint", "score")
            self.saved = {key: charfinder.char_state.get(key) for key in keys}

    def tearDown(self):
        with charfinder.char_lock:
            charfinder.char_state.update(self.saved)

    def _put_glyph(self, frame, x, y):
        frame[y:y + self.th, x:x + self.tw] = cv2.cvtColor(
            self.crop, cv2.COLOR_GRAY2BGR)

    def test_left_bottom_nameplate_is_not_treated_as_hud(self):
        self.assertEqual(
            charfinder._hud_penalty(
                [4, 679, 4 + self.tw, 679 + self.th], 1366, 768),
            0.0,
            "左侧 9% 只在左上角小地图区算 HUD，底部平台可以站人",
        )
        self.assertGreater(
            charfinder._hud_penalty([61, 44, 113, 58], 1366, 768), 0.0)
        self.assertGreater(
            charfinder._hud_penalty([110, 748, 162, 762], 1366, 768), 0.0)

    def test_nav_hint_breaks_stale_wrong_box_lock(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        true_x, true_y = 4, 679
        wrong_x, wrong_y = 436, 506
        self._put_glyph(frame, true_x, true_y)
        self._put_glyph(frame, wrong_x, wrong_y)
        true_box = [true_x, true_y, true_x + self.tw, true_y + self.th]
        wrong_box = [wrong_x, wrong_y, wrong_x + self.tw, wrong_y + self.th]
        hint = ((true_box[0] + true_box[2]) / 2.0,
                (true_box[1] + true_box[3]) / 2.0)

        with charfinder.char_lock:
            charfinder.char_state.update({
                "tpl": self.tpl,
                "tpl_w": self.mask,
                "box": wrong_box,
                "last_box": wrong_box,
                "misses": 0,
                "thresh": 0.8,
                "nav_hint": (hint[0], hint[1], time.time() + 5.0),
            })
        box, score = charfinder.find_char(frame)

        self.assertIsNotNone(box)
        self.assertLessEqual(abs(box[0] - true_x), 2)
        self.assertLessEqual(abs(box[1] - true_y), 2)
        self.assertNotEqual(box[0], wrong_x)
        self.assertGreaterEqual(score, 0.8)


if __name__ == "__main__":
    unittest.main()
