# -*- coding: utf-8 -*-
"""Tests for the fast headless manual-validation runner."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import lie_headless_validation as headless


class LieHeadlessValidationTest(unittest.TestCase):
    def test_discovers_only_annotated_root_and_pass_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "debug"
            pass_root = root / "pass"
            for folder, annotated in (
                (root / "20261220-root-ok", True),
                (root / "20261220-root-unmarked", False),
                (pass_root / "20261220-pass-ok", True),
                (pass_root / "20261220-pass-unmarked", False),
            ):
                folder.mkdir(parents=True)
                (folder / "frame.jpg").write_bytes(b"x")
                if annotated:
                    (folder / "manual_annotations.json").write_text(
                        json.dumps({"frame.jpg": {"x": 1, "y": 2}}),
                        encoding="utf-8")
            rows = headless._discover_sessions(root, "all")
            self.assertEqual(
                [(scope, folder.name) for scope, folder in rows],
                [("root", "20261220-root-ok"),
                 ("pass", "20261220-pass-ok")])

    def test_manual_point_is_converted_to_track_roi_coordinates(self):
        record = {
            "meta": {
                "manual_gt_client": [683.0, 363.1],
                "source_roi": [308, 116, 750, 500],
            },
        }
        point = headless._gt_for_frame(
            record, {"x": 683.0, "y": 363.1})
        self.assertAlmostEqual(point[0], 375.0)
        self.assertAlmostEqual(point[1], 247.1)

    def test_cached_detections_replay_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "20261220-cached"
            folder.mkdir()
            paths = [folder / "frame-000.jpg", folder / "frame-001.jpg"]
            image = np.full((500, 750, 3), 96, dtype=np.uint8)
            for path in paths:
                cv2.imwrite(str(path), image)
            records = [
                {"path": paths[0], "name": paths[0].name,
                 "meta": {"source_roi": [308, 116, 750, 500]},
                 "annotated": True},
                {"path": paths[1], "name": paths[1].name,
                 "meta": {"source_roi": [308, 116, 750, 500]},
                 "annotated": True},
            ]
            manual = {
                paths[0].name: {"x": 683.0, "y": 346.0},
                paths[1].name: {"x": 693.0, "y": 346.0},
            }
            cache = {"__first__": list(headless._frame_stamp(paths[0]))}
            for path, x in zip(paths, (375.0, 385.0)):
                stamp = headless._frame_stamp(path)
                cache[path.name] = {
                    "mtime_ns": stamp[0], "size": stamp[1],
                    "dets": [[x, 230.0, 8.0, 8.0, 0.9, 0, 0.0, 0.0, 0]],
                    "v2style": [],
                }
            original = headless._session_frames
            headless._session_frames = lambda _folder: (records, manual)
            try:
                row = headless.evaluate_session(
                    "pass", folder, cache,
                    lambda: self.fail("cache hit must not construct a detector"),
                    False, 40.0, 0.95)
            finally:
                headless._session_frames = original
            self.assertEqual(row["frames"], 2)
            self.assertEqual(row["hits"], 2)
            self.assertEqual(row["inferred_frames"], 0)
            self.assertTrue(row["passed"])


if __name__ == "__main__":
    unittest.main()
