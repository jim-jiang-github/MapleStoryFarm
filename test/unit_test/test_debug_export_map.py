import importlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT))

debug = importlib.import_module("web.routes.debug")


class MapExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "config"
        self.config.mkdir()
        self.maproot = self.root / "mapdata"
        self.maproot.mkdir()
        self.navroot = self.root / "navdata"
        self.navroot.mkdir()
        self.patches = [
            patch.object(debug, "ROOT", self.root),
            patch.object(debug.apppaths, "DATA_DIR", self.config),
            patch.object(debug.apppaths, "mapdata_dir", return_value=self.maproot),
            patch.object(debug.apppaths, "navdata_dir", return_value=self.navroot),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def export(self, dbg):
        buf = io.BytesIO()
        with (
            patch.object(debug, "_nav_dbg", return_value=dbg),
            zipfile.ZipFile(buf, "w") as archive,
        ):
            debug._export_map(archive)
        with zipfile.ZipFile(buf) as archive:
            return json.loads(archive.read("mapdata.json")), {
                name: archive.read(name) for name in archive.namelist()
            }

    def make_map(self, name, files):
        directory = self.maproot / name
        directory.mkdir()
        for filename, contents in files.items():
            (directory / filename).write_bytes(contents)
        return directory

    def test_active_map_is_exported_instead_of_selected_map(self):
        directory = self.make_map(
            "000020001",
            {
                "annotations.json": b"{}",
                "fullmap.png": b"full",
                "minimap.png": b"mini",
                "minimap_mask.png": b"mask",
                "unrelated.txt": b"private",
            },
        )
        dbg = SimpleNamespace(
            lock=threading.Lock(),
            map_id=20001,
            cfg={"map_id": "102000000"},
            nav=SimpleNamespace(md=SimpleNamespace(dir=directory)),
        )
        result, files = self.export(dbg)
        self.assertEqual(result["source"], "active")
        self.assertEqual(result["map_id"], "20001")
        self.assertEqual(files["mapdata/000020001/minimap.png"], b"mini")
        self.assertIn("minimap_mask.png", result["included"])
        self.assertIn("valid_mask.png", result["missing"])
        self.assertNotIn("mapdata/000020001/unrelated.txt", files)

    def test_saved_numeric_id_resolves_padded_old_layout(self):
        self.make_map(
            "000020001",
            {
                "annotations.json": b"{}",
                "fullmap_nobg.png": b"old",
                "minimap.png": b"mini",
            },
        )
        (self.config / "navdbg.json").write_text('{"map_id":"20001"}', encoding="utf-8")
        result, files = self.export(None)
        self.assertEqual(result["source"], "saved")
        self.assertEqual(files["mapdata/000020001/fullmap_nobg.png"], b"old")
        self.assertIn("fullmap.png", result["missing"])

    def test_no_map_and_invalid_id_are_reported(self):
        result, files = self.export(None)
        self.assertIn("map", result["errors"])
        self.assertEqual(set(files), {"mapdata.json"})
        (self.config / "navdbg.json").write_text(
            '{"map_id":"../config"}', encoding="utf-8"
        )
        result, files = self.export(None)
        self.assertIn("map", result["errors"])
        self.assertEqual(set(files), {"mapdata.json"})

    def test_partial_map_is_exported_and_missing_annotations_reported(self):
        self.make_map("000020001", {"minimap.png": b"mini"})
        dbg = SimpleNamespace(lock=threading.Lock(), cfg={"map_id": "20001"}, nav=None)
        result, files = self.export(dbg)
        self.assertIn("annotations.json", result["missing"])
        self.assertEqual(files["mapdata/000020001/minimap.png"], b"mini")

    def test_active_directory_outside_mapdata_is_rejected(self):
        dbg = SimpleNamespace(
            lock=threading.Lock(),
            map_id="1",
            cfg={},
            nav=SimpleNamespace(md=SimpleNamespace(dir=self.config)),
        )
        result, files = self.export(dbg)
        self.assertIn("map", result["errors"])
        self.assertEqual(set(files), {"mapdata.json"})

    def test_size_limit_reports_skipped_file(self):
        self.make_map("1", {"annotations.json": b"{}", "minimap.png": b"12345"})
        dbg = SimpleNamespace(lock=threading.Lock(), cfg={"map_id": "1"}, nav=None)
        with patch.object(debug, "MAP_LIMIT", 4):
            result, files = self.export(dbg)
        self.assertIn("minimap.png", result["errors"])
        self.assertNotIn("mapdata/1/minimap.png", files)
        self.assertEqual(files["mapdata/1/annotations.json"], b"{}")

    def test_split_navigation_and_minimap_files_are_exported_together(self):
        (self.maproot / "1").mkdir()
        (self.maproot / "1" / "minimap.png").write_bytes(b"mini")
        (self.navroot / "1").mkdir()
        (self.navroot / "1" / "annotations.json").write_bytes(b"{}")
        (self.navroot / "1" / "fullmap.png").write_bytes(b"full")
        (self.config / "navdbg.json").write_text('{"map_id":"1"}', encoding="utf-8")
        result, files = self.export(None)
        self.assertEqual(result["source"], "saved")
        self.assertEqual(files["mapdata/1/minimap.png"], b"mini")
        self.assertEqual(files["mapdata/1/annotations.json"], b"{}")
        self.assertEqual(files["mapdata/1/fullmap.png"], b"full")

    def test_build_contains_live_timeline_and_map(self):
        self.make_map("1", {"annotations.json": b"{}", "minimap.png": b"mini"})
        dbg = SimpleNamespace(
            lock=threading.Lock(), cfg={"map_id": "1"}, nav=None, log=[]
        )
        grabber = SimpleNamespace(snapshot=lambda: np.zeros((8, 8, 3), dtype=np.uint8))
        with (
            patch.object(debug, "_nav_dbg", return_value=dbg),
            patch.object(debug.screen, "grabber", grabber),
            patch.object(
                debug, "_sample", side_effect=lambda: {"nav": {"t": time.time()}}
            ),
            patch.object(debug, "_env", return_value={}),
            patch.object(debug, "_log_tail", return_value=""),
            patch.object(debug, "_annotated", side_effect=lambda frame: frame),
        ):
            start = time.monotonic()
            frames, timeline = debug._capture()
            elapsed = time.monotonic() - start
            data = debug._build(frames, timeline, {})
        self.assertGreaterEqual(elapsed, 10)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            samples = json.loads(archive.read("timeline.json"))
            self.assertEqual(len(samples), 101)
            self.assertGreaterEqual(
                samples[-1]["nav"]["t"] - samples[0]["nav"]["t"], 9.9
            )
            self.assertEqual(archive.read("mapdata/1/minimap.png"), b"mini")
            for sample in samples:
                if sample["frame"]:
                    self.assertIn(sample["frame"], archive.namelist())


class CaptureTests(unittest.TestCase):
    def test_records_ten_seconds_with_sparse_linked_frames(self):
        clock = [0.0]
        grabber = SimpleNamespace(snapshot=lambda: object())

        def sleep(seconds):
            clock[0] += seconds

        with (
            patch.object(debug.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(debug.time, "sleep", side_effect=sleep),
            patch.object(debug.screen, "grabber", grabber),
            patch.object(
                debug, "_sample", side_effect=lambda: {"nav": {"x": clock[0]}}
            ),
        ):
            frames, timeline = debug._capture()
        self.assertEqual(len(frames), 12)
        self.assertEqual(len(timeline), 101)
        self.assertAlmostEqual(clock[0], 10.0)
        self.assertEqual(timeline[-1]["elapsed"], 10.0)
        self.assertEqual(timeline[-1]["nav"]["x"], 10.0)
        self.assertEqual(
            [row["frame"] for row in timeline if row["frame"]],
            [f"frames/{i:02d}.jpg" for i in range(12)],
        )


if __name__ == "__main__":
    unittest.main()
