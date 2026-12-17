"""HUD box refinement: radial white-line scan and texture-border fallback."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-hud-box-test-"))
sys.path.insert(0, str(ROOT))

from nav.minilocator import HUD_REF_SIZE, hud_seed_box_from_point, refine_hud_box  # noqa: E402


class HudBoxRefineTest(unittest.TestCase):
    def test_point_expands_to_outer_white_border_not_internal_line(self):
        frame = np.full((300, 360, 3), 40, np.uint8)
        x0, y0, x1, y1 = 50, 70, 238, 206
        frame[y0:y1, x0:x1] = np.random.default_rng(7).integers(
            30, 160, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
        white = (255, 255, 255)
        frame[y0 - 2:y0 + 2, x0 - 2:x1 + 2] = white
        frame[y1:y1 + 2, x0 - 2:x1 + 2] = white
        frame[y0 - 2:y1 + 2, x0 - 2:x0 + 2] = white
        frame[y0 - 2:y1 + 2, x1:x1 + 2] = white
        frame[160:162, x0:x1] = white
        box = refine_hud_box(frame, hud_seed_box_from_point((154, 145), frame))
        self.assertIsNotNone(box)
        self.assertLessEqual(box[0], 52)
        self.assertGreaterEqual(box[2], 238)
        self.assertLessEqual(box[1], 72)
        self.assertGreater(box[3], 162)

    def test_skips_white_header_and_finds_texture_content_edges(self):
        frame = np.full((300, 400, 3), 40, np.uint8)
        frame[51:56, 50:309] = 255
        frame[66:134, 53:307] = np.random.default_rng(9).integers(
            20, 180, (68, 254, 3), dtype=np.uint8)
        box = refine_hud_box(
            frame, [50, 50, 309, 135], (254, 69),
            scan_x=HUD_REF_SIZE[0] + 32,
            scan_y=HUD_REF_SIZE[1] + 32)
        self.assertIsNotNone(box)
        self.assertLessEqual(abs(box[0] - 53), 1, box)
        self.assertLessEqual(abs(box[1] - 65), 1, box)
        self.assertLessEqual(abs(box[2] - 307), 1, box)
        self.assertLessEqual(abs(box[3] - 134), 1, box)


if __name__ == "__main__":
    unittest.main()
