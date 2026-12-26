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

    def test_attached_sessions_only_reads_direct_debug_annotations(self):
        from lie_real_validation import _attached_sessions, _resolve_session

        with tempfile.TemporaryDirectory(prefix="lie-real-root-") as tmp:
            root = Path(tmp) / "debug"
            eligible = root / "eligible"
            passed = root / "pass" / "already-passed"
            unannotated = root / "unannotated"
            self._write_session(eligible)
            self._write_session(passed)
            unannotated.mkdir(parents=True)

            self.assertEqual(_attached_sessions(root), [eligible.resolve()])
            self.assertEqual(
                _attached_sessions(root, include_pass=True),
                [eligible.resolve(), passed.resolve()])
            self.assertEqual(
                _resolve_session("pass/already-passed", root,
                                 include_pass=True),
                passed.resolve())
            with self.assertRaises(FileNotFoundError):
                _resolve_session("pass/already-passed", root)
            with self.assertRaises(FileNotFoundError):
                _resolve_session(str(passed), root)

    def test_hit_rate_must_strictly_exceed_threshold_and_capture_all_frames(self):
        from lie_real_validation import _result_qualifies

        row = {
            "frames_expected": 100,
            "frames_sampled": 100,
            "frames_missed": 0,
            "missed_frame_indexes": [],
            "capture_verified": 100,
            "hits": 96,
        }
        self.assertTrue(_result_qualifies(row, 0.95))
        self.assertFalse(_result_qualifies({**row, "hits": 95}, 0.95))
        self.assertFalse(_result_qualifies({**row, "frames_missed": 1}, 0.95))
        self.assertFalse(_result_qualifies({**row, "frames_sampled": 99}, 0.95))
        self.assertFalse(_result_qualifies({**row, "capture_verified": 99}, 0.95))

    def test_move_passing_session_into_debug_pass_without_overwrite(self):
        from lie_real_validation import _move_session_to_pass

        with tempfile.TemporaryDirectory(prefix="lie-real-move-") as tmp:
            root = Path(tmp) / "debug"
            source = root / "session"
            self._write_session(source)

            destination = _move_session_to_pass(source, root)

            self.assertEqual(destination, (root / "pass" / "session").resolve())
            self.assertFalse(source.exists())
            self.assertTrue((destination / "manual_annotations.json").is_file())

            duplicate = root / "session"
            self._write_session(duplicate)
            with self.assertRaises(FileExistsError):
                _move_session_to_pass(duplicate, root)
            self.assertTrue((duplicate / "manual_annotations.json").is_file())


if __name__ == "__main__":
    unittest.main()
