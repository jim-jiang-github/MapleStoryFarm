# -*- coding: utf-8 -*-
"""Unit tests for the timeline-paced real-hardware lie validation helpers."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.mkdtemp(prefix="lie-real-validation-test-")
os.environ["MAPLE_DATA_DIR"] = TEST_DATA
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "webui"))

import cv2
import numpy as np


class LieRealValidationTest(unittest.TestCase):
    def _write_session(self, folder):
        folder.mkdir(parents=True)
        image = np.full((768, 1366, 3), 96, dtype=np.uint8)
        for index in range(1, 4):
            cv2.imwrite(str(folder / f"frame-{index:06d}.jpg"), image)
        lines = [
            json.dumps({
                "file": f"frame-{index:06d}.jpg",
                "idx": index,
                "t": 2.0 + index * 0.067,
                "source_size": [1366, 768],
                "source_roi": [308, 138, 750, 500],
            })
            for index in range(1, 4)
        ]
        (folder / "frames.jsonl").write_text("\n".join(lines), encoding="utf-8")
        (folder / "session.json").write_text(json.dumps({
            "record_fps": 29.0,
            "source_size": [1366, 768],
            "source_roi": [308, 138, 750, 500],
        }), encoding="utf-8")
        (folder / "manual_annotations.json").write_text(json.dumps({
            "frame-000001.jpg": {"x": 680.0, "y": 370.0},
            "frame-000003.jpg": {"x": 690.0, "y": 374.0},
        }), encoding="utf-8")

    def test_session_data_uses_frames_jsonl_schedule_not_record_fps(self):
        from lie_real_validation import _session_data

        with tempfile.TemporaryDirectory(prefix="lie-real-session-") as tmp:
            folder = Path(tmp) / "session"
            self._write_session(folder)
            data = _session_data(folder)

        self.assertEqual([path.name for path, _ in data["metas"]],
                         ["frame-000001.jpg", "frame-000003.jpg"])
        self.assertEqual(data["times"][0], 0.0)
        self.assertAlmostEqual(data["times"][1], 0.134, places=6)
        self.assertAlmostEqual(data["fps"], 1.0 / 0.134, places=6)
        self.assertAlmostEqual(data["record_fps"], 29.0, places=6)
        self.assertEqual(data["metas"][0][1]["source_roi"], [308, 138, 750, 500])

if __name__ == "__main__":
    unittest.main()
