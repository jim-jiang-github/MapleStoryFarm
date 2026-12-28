"""HUD box refinement: radial white-line scan and texture-border fallback."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets" / "hud_box"
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-hud-box-test-"))
sys.path.insert(0, str(ROOT))

from nav.minilocator import (  # noqa: E402
    HUD_REF_SIZE, MinimapLocator, hud_automatic_seed_box,
    hud_seed_box_from_point, refine_hud_box,
    refine_hud_content_box, trim_hud_padding,
)
from nav.minidata import _bbox_from_coord  # noqa: E402


HUD_BOX_CASES = json.loads(
    (ASSETS / "cases.json").read_text(encoding="utf-8"))
REPORT_DATA = ASSETS / "report-data.js"


def _write_box_report(rows):
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total": len(rows),
        "passed": sum(1 for row in rows if row["passed"]),
        "cases": rows,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    REPORT_DATA.write_text(
        f"window.HUD_BOX_REPORT = {payload};\n", encoding="utf-8")


class HudBoxRefineTest(unittest.TestCase):
    def test_minimap_canvas_bbox_is_included_in_world_mapping(self):
        coord = {
            "world_to_minimap":
                "minimap_px = ((world + (1414.0, -949.0)) / 16.0)"
                " * (1.0, 1.0) - (3.0, 10.0)",
        }
        self.assertEqual(_bbox_from_coord(coord), (3.0, 10.0))

        locator = MinimapLocator.__new__(MinimapLocator)
        locator.scale = 16.0
        locator.cx, locator.cy = 1414.0, -949.0
        locator.bbox_x, locator.bbox_y = 3.0, 10.0
        locator.meta_sx = locator.meta_sy = 1.0
        locator._bias = (0.0, 0.0)
        wx, wy = locator.canvas_to_world(219.5, 37.4)
        self.assertAlmostEqual(wx, 2146.0, places=1)
        self.assertAlmostEqual(wy, 1707.4, places=1)
        px, py = locator.world_to_canvas(wx, wy)
        self.assertAlmostEqual(px, 219.5, places=1)
        self.assertAlmostEqual(py, 37.4, places=1)

    def test_reserved_images_match_expected_boxes(self):
        results = []
        failures = []
        for case in HUD_BOX_CASES:
            filename = case["image"]
            frame = cv2.imread(str(ASSETS / filename))
            if frame is None:
                failures.append(f"{filename}: 图片不存在")
                results.append({
                    "image": filename,
                    "seed": case["seed"],
                    "expected_box": case["expected_box"],
                    "actual_box": None,
                    "stable": False,
                    "passed": False,
                })
                continue
            if case["seed"] == "auto":
                seed = hud_automatic_seed_box(frame)
            else:
                seed = hud_seed_box_from_point(case["seed"], frame)
            expected = case["expected_box"]
            actual = refine_hud_content_box(frame, seed)
            stable = refine_hud_content_box(frame, expected) == expected
            passed = actual == expected and stable
            results.append({
                "image": filename,
                "seed": case["seed"],
                "expected_box": expected,
                "actual_box": actual,
                "stable": stable,
                "passed": passed,
                "frame_size": [frame.shape[1], frame.shape[0]],
            })
            if not passed:
                failures.append(
                    f"{filename}: expected={expected}, actual={actual}, "
                    f"stable={stable}")
        _write_box_report(results)
        self.assertFalse(failures, "\n".join(failures))

    def test_every_reserved_image_has_an_expected_box(self):
        images = {
            path.name for path in ASSETS.iterdir()
            if path.suffix.lower() in (".png", ".jpg", ".jpeg")
        }
        expected = [case["image"] for case in HUD_BOX_CASES]
        self.assertEqual(len(expected), len(set(expected)))
        self.assertEqual(set(expected), images)

    def test_transparent_small_map_trims_hud_padding_not_white_frame(self):
        # 完整合成帧：HUD 白框内保留横向透明底色，实际地图视口位于内部。
        frame = np.full((768, 1366, 3), 40, np.uint8)
        frame[64:138, 2:135] = (235, 242, 242)
        white = (245, 245, 245)
        frame[68:70, 4:133] = white
        frame[132:134, 4:133] = white
        frame[68:134, 4:6] = white
        frame[68:134, 131:133] = white
        frame[72:129, 16:117] = np.random.default_rng(5).integers(
            30, 150, (57, 101, 3), dtype=np.uint8)

        box = refine_hud_content_box(frame, hud_automatic_seed_box(frame))
        self.assertEqual(box, [16, 72, 117, 129])
        self.assertEqual(refine_hud_content_box(frame, box), box)

        locator = MinimapLocator.__new__(MinimapLocator)
        locator._manual_box = box
        locator.ref_cw, locator.ref_ch = HUD_REF_SIZE
        self.assertEqual(locator._refine_hud_box(frame), box)

    def test_padding_trim_does_not_assume_dark_map_content(self):
        hud_bg = (235, 242, 242)
        frame = np.full((120, 220, 3), hud_bg, np.uint8)
        rng = np.random.default_rng(17)
        content = np.empty((82, 170, 3), np.uint8)
        content[:, :, 0] = rng.integers(70, 130, (82, 170), dtype=np.uint8)
        content[:, :, 1] = rng.integers(150, 230, (82, 170), dtype=np.uint8)
        content[:, :, 2] = rng.integers(220, 256, (82, 170), dtype=np.uint8)
        frame[18:100, 24:194] = content

        self.assertEqual(
            trim_hud_padding(frame, [0, 0, 220, 120]),
            [24, 18, 194, 100],
        )
        self.assertEqual(
            trim_hud_padding(frame, [24, 18, 194, 100]),
            [24, 18, 194, 100],
        )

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

    def test_locate_keeps_full_hud_when_match_canvas_is_inset(self):
        frame = np.full((300, 320, 3), 35, np.uint8)
        full_box = [6, 72, 246, 151]
        match_box = [9, 81, 244, 149]
        frame[72:151, 6:246] = np.random.default_rng(11).integers(
            20, 180, (79, 240, 3), dtype=np.uint8)
        frame[93:99, 18:24] = (60, 230, 255)

        locator = MinimapLocator.__new__(MinimapLocator)
        locator.canvas = cv2.cvtColor(
            frame[81:149, 9:244].copy(), cv2.COLOR_BGR2GRAY)
        locator.ch, locator.cw = locator.canvas.shape[:2]
        locator.ref_cw, locator.ref_ch = HUD_REF_SIZE
        locator._manual_box = list(full_box)
        locator._refined_box = list(full_box)
        locator._hud_patch_offset = None
        locator._canvas_b = None
        locator._last_win = None
        locator._prev_dot = None
        locator._last_dot_seen = 0.0
        locator.dot_thr = (230, 200, 110, 6)
        locator.scale = 1.0
        locator.cx = locator.cy = 0.0
        locator._bias = (0.0, 0.0)
        locator.player_frac = (0.5, 0.5)
        locator.last = {}

        out = locator.locate(frame)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["hud"], full_box)
        self.assertEqual(out["match_hud"], match_box)

    def test_river_frame_recovers_from_wrong_title_bar_box(self):
        frame = cv2.imread(str(ASSETS / "hud_box_river_frame.png"))
        self.assertIsNotNone(frame, "hud_box_river_frame.png")
        self.assertEqual(
            refine_hud_box(frame, [2, 19, 229, 143]),
            [6, 72, 225, 143])

if __name__ == "__main__":
    unittest.main()
