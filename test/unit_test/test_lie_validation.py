# -*- coding: utf-8 -*-
"""测谎验证回放的离线回归测试。"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TEST_DATA = tempfile.mkdtemp(prefix="lie-validation-test-")
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

import numpy as np
from PIL import Image

from runtime import lie_track_core, lie_validation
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
        from runtime.lie import LIVE_STREAM_PARAMS
        selector = StreamViterbiSelector(params=LIVE_STREAM_PARAMS)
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

    def test_background_grid_initializes_after_first_frame_without_background(self):
        selector = StreamViterbiSelector(start=(375, 230))
        selector.update([(375, 230, 10, 10, 0.8, 0)])
        selector.update([(385, 230, 10, 10, 0.5, 0),
                         (430, 230, 10, 10, 1.0, 0),
                         (430, 230, 10, 10, 1.0, 2)])
        self.assertLess(selector.target[0], 380.0)

    def test_stream_selector_ignores_far_detections_outside_selection_gate(self):
        selector = StreamViterbiSelector(start=(100, 200))
        near = (105, 200, 10, 10, 0.7, 0, 0.0, 0.0, 0)
        first = selector.update([near])
        self.assertAlmostEqual(float(first[0]), 105)
        far = (260, 200, 10, 10, 0.99, 0, 0.0, 0.0, 0)
        self.assertIsNone(selector.update([far]))
        self.assertAlmostEqual(selector.target[0], 105)

    def test_track_session_custom_persistence_penalizes_static_candidate(self):
        params = {
            "w_conf": 1.0,
            "w_dist": 0.0,
            "max_jump": 1000.0,
            "start_w": 0.0,
            "w_persist": 100.0,
            "persist_radius": 5.0,
            "persist_window": 2,
        }
        session = {"frames": [
            {"boxes": [[0, 0.99, 295, 195, 305, 205]]},
            {"boxes": [[0, 0.99, 295, 195, 305, 205],
                       [0, 0.9, 95, 195, 105, 205]]},
            {"boxes": [[0, 0.99, 295, 195, 305, 205],
                       [0, 0.9, 95, 195, 105, 205]]},
        ]}
        path = track_session(session, start=(100, 200), params=params)
        self.assertAlmostEqual(path[-1][0], 100)
        self.assertAlmostEqual(path[-1][1], 200)

    def test_background_grid_penalizes_fixed_false_target(self):
        session = {"frames": [
            {"boxes": [
                [0, 0.8, 370, 225, 380, 235],
                [2, 0.99, 425, 225, 435, 235],
            ]},
            {"boxes": [
                [0, 0.5, 380, 225, 390, 235],
                [0, 1.0, 425, 225, 435, 235],
                [2, 1.0, 425, 225, 435, 235],
            ]},
        ]}
        base = {"w_jump": 0.0, "wv": 0.0, "ws": 0.0, "wp": 0.0}
        with_grid = track_session(
            session, start=(375, 230), params=base)
        without_grid = track_session(
            session, start=(375, 230), params={**base, "wbg": 0.0})
        self.assertGreater(with_grid[-1][0], 375.0)
        self.assertLess(with_grid[-1][0], 380.0)
        self.assertGreater(without_grid[-1][0], with_grid[-1][0] + 3.0)

    def test_runtime_detection_extraction_preserves_background_class(self):
        class _Box:
            def __init__(self, cls, conf, xyxy):
                self.cls = [cls]
                self.conf = [conf]
                self.xyxy = np.asarray([xyxy], dtype=np.float32)

        class _Result:
            masks = None
            boxes = [
                _Box(0, 0.8, (10, 20, 30, 40)),
                _Box(1, 0.7, (40, 50, 60, 70)),
                _Box(2, 0.9, (70, 80, 90, 100)),
            ]

        dets = lie_track_core.detections_from_result(_Result())
        self.assertEqual([int(det[5]) for det in dets], [0, 1, 2])

    def test_validation_runner_passes_full_session_to_tracker(self):
        session = {
            "folder": self.session.name,
            "frames": [{
                "name": f"frame-{i:03d}.jpg",
                "gt": [100 + i, 200],
                "boxes": [[0, 0.9, 95 + i, 195, 105 + i, 205]],
            } for i in range(3)],
        }
        payload = {"sessions": [session]}
        calls = []

        def fake_track(argument):
            calls.append(argument)
            return [(100 + i, 200) for i in range(3)]

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, frame):
                pass

            def release(self):
                pass

        class FakeCapture:
            def get(self, prop):
                return 3

            def release(self):
                pass

        with mock.patch.object(lie_validation, "build_detections", return_value=payload), \
             mock.patch.object(lie_validation, "track_session", side_effect=fake_track), \
             mock.patch.object(lie_validation, "videos_root", return_value=self.root / "videos"), \
             mock.patch.object(lie_validation.cv2, "VideoWriter", return_value=FakeWriter()), \
             mock.patch.object(lie_validation.cv2, "VideoCapture", return_value=FakeCapture()):
            lie_validation._run_validation(
                str(self.root / "frames"), str(self.weights), [self.session.name]
            )

        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0], dict)
        self.assertIs(calls[0], session)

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
