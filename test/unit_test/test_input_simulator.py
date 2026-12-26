"""Mouse-script event capture for the local input simulator."""
import asyncio
import json
import sys
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "tools"))

import input_simulator

from web.routes import input_test


class InputSimulatorEventsTest(unittest.TestCase):
    def test_normal_mode_does_not_enable_simulator(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        with patch.object(input_test, "_debug_mode_enabled", return_value=False):
            response = asyncio.run(input_test.register(request, {}))

        self.assertEqual(response.status_code, 409)
        self.assertIn("调试模式", response.body.decode("utf-8"))

    def test_event_feed_returns_only_events_after_cursor(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        with (
            patch.object(input_test, "_debug_mode_enabled", return_value=True),
            patch.object(input_test, "_get_session", return_value={
                "hwnd": 1, "pid": 2, "expires": time.monotonic() + 10,
            }),
            patch.object(input_test, "_valid_target", return_value=True),
            patch.object(input_test, "_mouse_events", deque([
                {"id": 1, "x": 1}, {"id": 2, "x": 2},
            ])),
            patch.object(input_test, "_mouse_event_id", 2),
        ):
            response = asyncio.run(input_test.mouse_events(request, after=1))

        result = json.loads(response.body.decode("utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["events"], [{"id": 2, "x": 2}])
        self.assertEqual(result["cursor"], 2)


class InputSimulatorFrameRenderTest(unittest.TestCase):
    def test_full_game_frame_is_rendered_without_tracking_crop(self):
        image = np.zeros((768, 1366, 3), dtype=np.uint8)
        image[:, :] = (12, 34, 56)
        image[10:20, 20:30] = (200, 100, 50)
        meta = {
            "source_size": [1366, 768],
            "source_roi": [308, 138, 750, 500],
        }

        result = input_simulator._compose_frame_canvas(
            image, meta, input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertEqual(result.shape, (768, 1366, 3))
        np.testing.assert_array_equal(result, image)

    def test_legacy_tracking_frame_uses_recorded_position(self):
        image = np.full((500, 750, 3), 77, dtype=np.uint8)
        meta = {
            "source_size": [1366, 768],
            "source_roi": [308, 138, 750, 500],
        }

        result = input_simulator._compose_frame_canvas(
            image, meta, input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertEqual(result.shape, (768, 1366, 3))
        self.assertTrue(np.all(result[:138] == 0))
        self.assertTrue(np.all(result[638:] == 0))
        self.assertTrue(np.all(result[138:638, :308] == 0))
        self.assertTrue(np.all(result[138:638, 1058:] == 0))
        np.testing.assert_array_equal(result[138:638, 308:1058], image)

    def test_legacy_tracking_frame_falls_back_to_offset_position(self):
        image = np.full((500, 750, 3), 91, dtype=np.uint8)

        result = input_simulator._compose_frame_canvas(
            image, {"source_size": [1366, 768]},
            input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertTrue(np.all(result[116:138] == 0))
        np.testing.assert_array_equal(result[138:638, 308:1058], image)


class InputSimulatorFrameTimelineTest(unittest.TestCase):
    def _write_session(self, folder, shape, source_roi, times, annotated):
        folder.mkdir(parents=True)
        image = np.full((shape[0], shape[1], 3), 80, dtype=np.uint8)
        lines = []
        for index, (name, stamp) in enumerate(times, 1):
            cv2.imwrite(str(folder / name), image)
            lines.append(json.dumps({
                "file": name,
                "idx": index,
                "t": stamp,
                "source_size": [1366, 768],
                "source_roi": list(source_roi),
            }))
        (folder / "frames.jsonl").write_text("\n".join(lines), encoding="utf-8")
        (folder / "session.json").write_text(json.dumps({
            "record_fps": 29.0,
            "source_size": [1366, 768],
            "source_roi": list(source_roi),
        }), encoding="utf-8")
        (folder / "manual_annotations.json").write_text(json.dumps({
            name: {"x": 10.0 + index * 5.0, "y": 20.0}
            for index, name in enumerate(annotated)
        }), encoding="utf-8")

    def test_manual_subset_keeps_frames_jsonl_timestamps_and_fps(self):
        with tempfile.TemporaryDirectory(prefix="sim-timeline-") as tmp:
            folder = Path(tmp) / "session"
            self._write_session(
                folder,
                shape=(500, 750),
                source_roi=(308, 138, 750, 500),
                times=(
                    ("frame-000001.jpg", 100.0),
                    ("frame-000002.jpg", 100.067),
                    ("frame-000003.jpg", 100.2),
                ),
                annotated=("frame-000001.jpg", "frame-000003.jpg"),
            )

            metas, session = input_simulator.load_frame_folder_entries(folder)
            self.assertEqual([path.name for path, _ in metas],
                             ["frame-000001.jpg", "frame-000003.jpg"])
            times, duration, fps, skipped = input_simulator.build_frame_timeline(
                metas, session["record_fps"])

            self.assertEqual(len(times), 2)
            self.assertEqual(times[0], 0.0)
            self.assertAlmostEqual(times[1], 0.2, places=6)
            self.assertEqual(skipped, 0)
            self.assertAlmostEqual(duration, 0.4, places=6)
            self.assertAlmostEqual(fps, 5.0, places=6)
            self.assertEqual(metas[0][1]["source_roi"], [308, 138, 750, 500])
            self.assertEqual(metas[0][1]["manual_gt_client"], [318.0, 158.0])

    def test_full_frame_manual_coordinates_stay_in_client_space(self):
        with tempfile.TemporaryDirectory(prefix="sim-full-") as tmp:
            folder = Path(tmp) / "session"
            self._write_session(
                folder,
                shape=(768, 1366),
                source_roi=(308, 116, 750, 500),
                times=(("frame-000001.jpg", 50.0),),
                annotated=("frame-000001.jpg",),
            )

            metas, _session = input_simulator.load_frame_folder_entries(folder)
            self.assertEqual(metas[0][1]["frame_kind"], "manual_full")
            self.assertEqual(metas[0][1]["manual_gt_client"], [10.0, 20.0])

    def test_acknowledgement_requires_current_cycle_and_frame(self):
        with tempfile.TemporaryDirectory(prefix="sim-ack-") as tmp:
            ack = Path(tmp) / "ack.txt"
            sim = input_simulator.VideoSimulator.__new__(
                input_simulator.VideoSimulator)
            sim.ack_file = ack
            self.assertFalse(sim._frame_acknowledged(4, 2))
            ack.write_text("2,4", encoding="ascii")
            self.assertTrue(sim._frame_acknowledged(4, 2))
            self.assertFalse(sim._frame_acknowledged(5, 2))
            self.assertFalse(sim._frame_acknowledged(4, 1))

    def test_preload_composes_every_frame_in_memory(self):
        with tempfile.TemporaryDirectory(prefix="sim-preload-") as tmp:
            folder = Path(tmp) / "session"
            self._write_session(
                folder,
                shape=(768, 1366),
                source_roi=(308, 116, 750, 500),
                times=(
                    ("frame-000001.jpg", 1.0),
                    ("frame-000002.jpg", 1.067),
                    ("frame-000003.jpg", 1.134),
                ),
                annotated=("frame-000001.jpg", "frame-000002.jpg",
                           "frame-000003.jpg"),
            )
            metas, _session = input_simulator.load_frame_folder_entries(folder)
            frames = input_simulator.preload_frame_canvases(
                metas, input_simulator.DEFAULT_CLIENT_SIZE)

        self.assertEqual(len(frames), 3)
        self.assertTrue(all(frame is not None for frame in frames))
        self.assertTrue(all(frame.shape == (768, 1366, 3) for frame in frames))


if __name__ == "__main__":
    unittest.main()
