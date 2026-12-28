# -*- coding: utf-8 -*-
"""测谎取证回放：按时间戳定时与整序列内存预载回归测试。"""
import io
import json
import queue
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import lie_frame_reviewer as reviewer  # noqa: E402


class FrameTimelineTest(unittest.TestCase):
    def test_reviewer_and_simulator_share_one_timeline(self):
        import input_simulator
        self.assertIs(
            reviewer._build_metas_timeline,
            input_simulator.build_frame_timeline,
        )

    def test_uses_saved_t_timestamps(self):
        files = [Path(f"frame-{i:06d}.jpg") for i in range(1, 5)]
        logs = {
            path.name: {"t": value}
            for path, value in zip(files, (10.0, 10.05, 10.12, 10.24))
        }
        times, duration, fps, skipped = reviewer.build_frame_timeline(files, logs)
        self.assertEqual(len(times), 4)
        for actual, expected in zip(times, (0.0, 0.05, 0.12, 0.24)):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(duration, 0.36)
        self.assertAlmostEqual(fps, 3 / 0.24)
        self.assertEqual(skipped, 0)

    def test_wall_ts_and_missing_records_fall_back_to_fps(self):
        files = [Path(f"frame-{i:06d}.jpg") for i in range(1, 5)]
        logs = {
            files[0].name: {"wall_ts": 1000.0},
            files[2].name: {"wall_ts": 1000.2},
        }
        times, duration, _, skipped = reviewer.build_frame_timeline(
            files, logs, fallback_fps=10.0)
        self.assertEqual([round(t, 6) for t in times], [0.0, 0.1, 0.2, 0.3])
        self.assertAlmostEqual(duration, 0.4)
        self.assertEqual(skipped, 0)

    def test_compresses_large_recording_gap(self):
        files = [Path(f"frame-{i:06d}.jpg") for i in range(1, 5)]
        logs = {
            path.name: {"t": value}
            for path, value in zip(files, (0.0, 0.067, 5.067, 5.134))
        }
        times, _, _, skipped = reviewer.build_frame_timeline(files, logs)
        self.assertEqual(skipped, 1)
        self.assertAlmostEqual(times[2] - times[1], 0.067, delta=0.01)
        self.assertAlmostEqual(times[3] - times[2], 0.067, delta=0.01)


class PlaybackTest(unittest.TestCase):
    def _reviewer(self, times):
        delays = []
        obj = reviewer.Reviewer.__new__(reviewer.Reviewer)
        obj.window = SimpleNamespace(after=lambda ms, fn: delays.append(ms))
        obj.play_button = Mock()
        obj.files = [Path(f"frame-{i}.jpg") for i in range(len(times))]
        obj.frame_times = list(times)
        obj.frame_data = [b"stub"] * len(times)
        obj.duration = times[-1] + (times[-1] - times[-2])
        obj.timeline_mode = True
        obj.playing = True
        obj.index = 0
        obj.timer = None
        obj.dragging = False
        obj.play_start = 100.0
        obj.render = Mock()
        return obj, delays

    def test_tick_schedules_next_frame_from_saved_timestamps(self):
        obj, delays = self._reviewer([0.0, 0.067, 0.134, 0.201])
        with patch.object(reviewer.time, "perf_counter", return_value=100.0):
            obj.tick()
        self.assertEqual(obj.index, 0)
        self.assertEqual(delays, [67])

        obj.timer = None
        with patch.object(reviewer.time, "perf_counter", return_value=100.15):
            obj.tick()
        self.assertEqual(obj.index, 2)
        self.assertAlmostEqual(delays[-1], 50, delta=1)

        obj.timer = None
        with patch.object(reviewer.time, "perf_counter", return_value=100.4):
            obj.tick()
        self.assertEqual(obj.index, 3)
        self.assertFalse(obj.playing)
        self.assertEqual(obj.play_button.config.call_args.kwargs, {"text": "播放"})

    def test_step_rebases_play_start(self):
        obj, _ = self._reviewer([0.0, 0.067, 0.134, 0.201])
        obj.index = 2
        with patch.object(reviewer.time, "perf_counter", return_value=500.0):
            obj._sync_play_start()
        self.assertAlmostEqual(obj.play_start, 499.866)


class PreloadTest(unittest.TestCase):
    def test_preload_reads_all_frames_and_render_decodes_from_memory(self):
        with tempfile.TemporaryDirectory(prefix="lie-review-preload-") as tmp:
            folder = Path(tmp)
            files = []
            for index in range(3):
                path = folder / f"frame-{index + 1:06d}.jpg"
                Image.new("RGB", (20, 10), (index * 60, 0, 0)).save(path)
                files.append(path)

            obj = reviewer.Reviewer.__new__(reviewer.Reviewer)
            obj.info = Mock()
            obj.window = SimpleNamespace(update_idletasks=lambda: None)
            data = obj._preload_frames(files)
            self.assertEqual(len(data), 3)
            self.assertTrue(all(isinstance(item, bytes) and item for item in data))

            obj.files = files
            obj.frame_data = data
            obj.folder = folder
            obj.index = 1
            obj.logs = {}
            obj.progress = {}
            obj.predictions = {}
            obj.temporal_predictions = {}
            obj.current_manual = lambda: {}
            obj.prediction_source = SimpleNamespace(get=lambda: "YOLO")
            obj.log_enabled = SimpleNamespace(get=lambda: False)
            obj.status = Mock()
            obj.review_status = Mock()
            obj.frame_label = Mock()
            obj.canvas = Mock()
            obj.canvas.winfo_width.return_value = 80
            obj.canvas.winfo_height.return_value = 40
            obj.render_timeline = Mock()
            obj.photo = None
            obj.render_bounds = None
            obj._overlay_after = None

            opened = []
            real_open = reviewer.Image.open

            def spy_open(fp, *args, **kwargs):
                opened.append(fp)
                self.assertIsInstance(fp, io.BytesIO)
                return real_open(fp, *args, **kwargs)

            with (
                patch.object(reviewer.Image, "open", side_effect=spy_open),
                patch.object(reviewer.ImageTk, "PhotoImage", return_value=object()),
            ):
                obj.render()
            self.assertEqual(len(opened), 1)
            self.assertEqual(obj.render_bounds[4:], (20, 10))


class ManualAnnotationTest(unittest.TestCase):
    def _reviewer(self, folder, count=2):
        obj = reviewer.Reviewer.__new__(reviewer.Reviewer)
        obj.folder = folder
        obj.files = [folder / f"frame-{i:06d}.jpg" for i in range(1, count + 1)]
        obj.frame_data = [b""] * count
        obj.frame_times = []
        obj.duration = 0.0
        obj.timeline_mode = False
        obj.playing = False
        obj.index = 0
        obj.timer = None
        obj.dragging = False
        obj._drag_xy = None
        obj._overlay_after = None
        obj.manual_dirty = False
        obj.folder_labels = {}
        obj.render_bounds = (0, 0, 100, 100, 200, 200)
        obj.manual_cache = {str(folder.resolve()): {}}
        obj.annotation_queue = queue.Queue()
        obj.messages = queue.Queue()
        obj.window = Mock()
        obj.window.after.return_value = 1
        obj.canvas = Mock()
        obj.canvas.winfo_pointerxy.return_value = (20, 20)
        obj.canvas.winfo_rootx.return_value = 0
        obj.canvas.winfo_rooty.return_value = 0
        obj.slider = Mock()
        obj.info = Mock()
        obj.status = Mock()
        obj.review_status = Mock()
        obj.frame_label = Mock()
        obj.progress = {}
        obj.predictions = {}
        obj.temporal_predictions = {}
        obj.logs = {}
        obj.prediction_source = SimpleNamespace(get=lambda: "YOLO")
        obj.log_enabled = SimpleNamespace(get=lambda: False)
        obj.refresh_selector = Mock()
        obj.selected = Mock()
        obj.render_timeline = Mock()
        obj._draw_overlays = Mock()
        obj.render = Mock()
        obj._sync_play_start = Mock()
        return obj

    def test_drag_buffers_all_frames_until_release(self):
        with tempfile.TemporaryDirectory(prefix="lie-review-annot-") as tmp:
            folder = Path(tmp)
            obj = self._reviewer(folder)
            obj.start_mark(SimpleNamespace(x=10, y=10))
            self.assertTrue(obj.dragging)
            self.assertTrue(obj.manual_dirty)
            self.assertTrue(obj.annotation_queue.empty())

            obj.step(1)
            manual = obj.current_manual()
            self.assertEqual(manual[obj.files[0].name], {"x": 20.0, "y": 20.0})
            self.assertEqual(manual[obj.files[1].name], {"x": 40.0, "y": 40.0})
            self.assertTrue(obj.annotation_queue.empty())

            obj.finish_drag()
            self.assertFalse(obj.dragging)
            self.assertFalse(obj.manual_dirty)
            self.assertEqual(obj.annotation_queue.qsize(), 1)
            saved_folder, snapshot = obj.annotation_queue.get_nowait()
            self.assertEqual(saved_folder, str(folder.resolve()))
            self.assertEqual(snapshot, manual)

    def test_close_flushes_buffered_annotations_synchronously(self):
        with tempfile.TemporaryDirectory(prefix="lie-review-close-") as tmp:
            folder = Path(tmp)
            obj = self._reviewer(folder)
            obj.canvas.winfo_pointerxy.return_value = (10, 10)
            obj.start_mark(SimpleNamespace(x=10, y=10))
            obj.close()
            saved = json.loads(
                reviewer.manual_annotation_path(folder).read_text(encoding="utf-8")
            )
            self.assertEqual(saved[obj.files[0].name], {"x": 20.0, "y": 20.0})


if __name__ == "__main__":
    unittest.main()
