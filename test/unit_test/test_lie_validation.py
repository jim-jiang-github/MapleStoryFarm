# -*- coding: utf-8 -*-
"""测谎验证回放的离线回归测试。"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

TEST_DATA = tempfile.mkdtemp(prefix="lie-validation-test-")
os.environ["MAPLE_DATA_DIR"] = TEST_DATA
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from PIL import Image

from runtime import lie_validation
from runtime.lie_viterbi import (
    StreamViterbiSelector, boxes_to_dets, solve_session, track_session,
)


class LieValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="lie-validation-case-")
        cls.root = Path(cls._tmp.name)
        cls.old_data_root = lie_validation.apppaths.DATA_ROOT
        lie_validation.apppaths.DATA_ROOT = cls.root
        cls.session = cls.root / "frames" / "20261215-000000-000"
        cls.session.mkdir(parents=True)
        cls.weights = cls.root / "test.pt"
        cls.weights.write_bytes(b"fake weights")
        for i in range(3):
            Image.new("RGB", (750, 500), (30 + i, 40, 50)).save(
                cls.session / f"frame-{i:03d}.jpg"
            )
        manual = {f"frame-{i:03d}.jpg": {"x": 100 + i * 10, "y": 200} for i in range(3)}
        (cls.session / "manual_annotations.json").write_text(
            json.dumps(manual), encoding="utf-8"
        )

    @classmethod
    def tearDownClass(cls):
        lie_validation.apppaths.DATA_ROOT = cls.old_data_root
        cls._tmp.cleanup()

    def test_lists_sessions_with_manual_frames(self):
        rows = lie_validation.list_sessions(self.root / "frames", str(self.weights))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["folder"], self.session.name)
        self.assertEqual(rows[0]["frames"], 3)
        self.assertFalse(rows[0]["cropped"])

    def test_cached_detections_replay_without_yolo(self):
        payload = {
            "sessions": [{
                "folder": self.session.name,
                "cropped_from_fullscreen": False,
                "frames": [{
                    "name": f"frame-{i:03d}.jpg",
                    "gt": [100 + i * 10, 200],
                    "boxes": [[0, 0.9, 95 + i * 10, 195, 105 + i * 10, 205]],
                } for i in range(3)],
            }],
        }
        cache = lie_validation._cache_path(self.root / "frames", self.weights)
        cache.write_text(json.dumps(payload), encoding="utf-8")
        progress = []
        result = lie_validation.build_detections(
            self.root / "frames", [self.session.name], self.weights,
            lambda *args: progress.append(args),
        )
        self.assertEqual(len(result["sessions"][0]["frames"]), 3)
        self.assertTrue(progress)

    def test_viterbi_keeps_a_continuous_path(self):
        session = {"frames": [
            {"boxes": [[0, 0.9, 95, 195, 105, 205], [0, 0.8, 295, 195, 305, 205]]},
            {"boxes": [[0, 0.7, 105, 195, 115, 205], [0, 0.95, 305, 195, 315, 205]]},
            {"boxes": [[0, 0.9, 115, 195, 125, 205], [0, 0.8, 315, 195, 325, 205]]},
        ]}
        path = solve_session(session)
        self.assertEqual(len(path), 3)
        self.assertTrue(all(math.dist(path[i], path[i - 1]) < 35 for i in range(1, 3)))

    def test_track_session_replays_the_live_selector(self):
        session = {"frames": [
            {"boxes": [[0, 0.9, 95, 195, 105, 205], [0, 0.8, 295, 195, 305, 205]]},
            {"boxes": [[0, 0.7, 105, 195, 115, 205]]},
        ]}
        selector = StreamViterbiSelector()
        expected = []
        for frame in session["frames"]:
            selected = selector.update(boxes_to_dets(frame["boxes"]))
            expected.append((float(selected[0]), float(selected[1]))
                            if selected is not None else selector.target)
        self.assertEqual(track_session(session), expected)

    def test_stream_selector_keeps_continuous_target(self):
        selector = StreamViterbiSelector(start=(100, 200))

        def det(x, conf=0.9):
            return (x, 200, 10, 10, conf, 0, 0.0, 0.0, 0)

        first = selector.update([det(100), det(300)])
        second = selector.update([det(105), det(305)])
        third = selector.update([det(115), det(315)])
        self.assertAlmostEqual(first[0], 100)
        self.assertAlmostEqual(second[0], 105)
        self.assertAlmostEqual(third[0], 115)

    def test_stream_selector_coasts_without_detections(self):
        selector = StreamViterbiSelector(start=(100, 200))
        det = (100, 200, 10, 10, 0.9, 0, 0.0, 0.0, 0)
        selector.update([det])
        self.assertIsNone(selector.update([]))
        self.assertAlmostEqual(selector.target[0], 100)
        selected = selector.update([(110, 200, 10, 10, 0.9, 0, 0, 0, 0),
                                     (300, 200, 10, 10, 0.99, 0, 0, 0, 0)])
        self.assertAlmostEqual(selected[0], 110)

    def test_stream_selector_uses_detection_confidence(self):
        selector = StreamViterbiSelector(start=(100, 200))
        low = (100, 200, 10, 10, 0.2, 0, 0.0, 0.0, 0)
        high = (100, 200, 10, 10, 0.95, 0, 0.0, 0.0, 0)
        selected = selector.update([low, high])
        self.assertAlmostEqual(float(selected[4]), 0.95)

    def test_stream_selector_keeps_full_history(self):
        selector = StreamViterbiSelector(start=(100, 200))
        for x in range(100, 130, 5):
            selector.update([(x, 200, 10, 10, 0.9, 0, 0.0, 0.0, 0)])
        self.assertEqual(len(selector.frames), 6)

    def test_render_and_video_name_validation(self):
        image = Image.new("RGB", lie_validation.TARGET, (20, 30, 40))
        frame = {"boxes": [[2, 0.9, 10, 10, 50, 50]]}
        path = [(100, 100), (110, 105), (120, 110)]
        canvas = lie_validation.render_validation_frame(
            image, frame, path, path, path, 0, 3, "test", 15.0, 1.0, 2.0, 120.0
        )
        self.assertEqual(canvas.size, (lie_validation.FRAME_W, lie_validation.FRAME_H))
        self.assertIsNone(lie_validation.video_path("../outside.mp4"))


if __name__ == "__main__":
    unittest.main()
