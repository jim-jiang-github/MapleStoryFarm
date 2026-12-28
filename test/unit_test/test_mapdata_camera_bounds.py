"""Camera bounds must use the client's VR range when fullmap has spare edges."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(tempfile.mkdtemp(prefix="msfarm-mapdata-camera-"))
os.environ["TIMESAVER_MAPDATA_DIR"] = str(DATA_DIR)
sys.path.insert(0, str(ROOT))

from nav.mapdata import MapData  # noqa: E402


class CameraBoundsTest(unittest.TestCase):
    def test_vr_wins_over_fullmap_size(self):
        directory = DATA_DIR / "1"
        directory.mkdir(parents=True, exist_ok=True)
        ann = {
            "name": "test",
            "fullmap": {"minx": -100.0, "miny": 0.0,
                        "w": 4000.0, "h": 2000.0, "s": 1.0},
            "vr": {"left": 0.0, "top": 50.0,
                   "right": 3500.0, "bottom": 1900.0},
            "footholds": [],
            "ladders_ropes": [],
        }
        (directory / "annotations.json").write_text(
            json.dumps(ann), encoding="utf-8")
        md = MapData("1")
        self.assertEqual(md.camera_bounds(), (0.0, 50.0, 3500.0, 1900.0))

    def test_legacy_resources_use_foothold_based_vr_fallback(self):
        directory = DATA_DIR / "2"
        directory.mkdir(parents=True, exist_ok=True)
        ann = {
            "name": "legacy",
            "fullmap": {"minx": -100.0, "miny": 0.0,
                        "w": 4000.0, "h": 2000.0, "s": 1.0},
            "footholds": [
                {"id": 1, "world": [100.0, 300.0, 900.0, 310.0],
                 "prev": 0, "next": 0, "layer": 0},
            ],
            "ladders_ropes": [],
        }
        (directory / "annotations.json").write_text(
            json.dumps(ann), encoding="utf-8")
        md = MapData("2")
        self.assertEqual(md.camera_bounds(), (125.0, 0.0, 875.0, 410.0))


if __name__ == "__main__":
    unittest.main()
