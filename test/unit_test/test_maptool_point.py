# -*- coding: utf-8 -*-
"""小地图点选定位接口测试：只用合成帧，不抓屏、不访问 AppData。"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _Request:
    def __init__(self, data):
        self.data = data

    async def json(self):
        return self.data


class _Response:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _border_frame():
    frame = np.full((300, 360, 3), 40, np.uint8)
    x0, y0, x1, y1 = 50, 70, 258, 180
    frame[y0:y1, x0:x1] = np.random.default_rng(3).integers(
        30, 160, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
    white = (255, 255, 255)
    frame[y0 - 2:y0 + 2, x0 - 2:x1 + 2] = white
    frame[y1:y1 + 2, x0 - 2:x1 + 2] = white
    frame[y0 - 2:y1 + 2, x0 - 2:x0 + 2] = white
    frame[y0 - 2:y1 + 2, x1:x1 + 2] = white
    frame[y1 + 5:y1 + 7, x0 - 2:x1 + 2] = white
    return frame


class DetectHudBoxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.old_maple_data_dir = os.environ.get("MAPLE_DATA_DIR")
        cls.old_mapdata_dir = os.environ.get("MAPLE_MAPDATA_DIR")
        mapdata_dir = Path(cls.tmp.name) / "mapdata"
        mapdata_dir.mkdir()
        os.environ["MAPLE_DATA_DIR"] = cls.tmp.name
        os.environ["MAPLE_MAPDATA_DIR"] = str(mapdata_dir)
        from webui.navui import maptool
        cls.maptool = maptool

    @classmethod
    def tearDownClass(cls):
        if cls.old_maple_data_dir is None:
            os.environ.pop("MAPLE_DATA_DIR", None)
        else:
            os.environ["MAPLE_DATA_DIR"] = cls.old_maple_data_dir
        if cls.old_mapdata_dir is None:
            os.environ.pop("MAPLE_MAPDATA_DIR", None)
        else:
            os.environ["MAPLE_MAPDATA_DIR"] = cls.old_mapdata_dir
        cls.tmp.cleanup()

    def setUp(self):
        self.cfg_file = Path(self.tmp.name) / "navdbg.json"
        if self.cfg_file.exists():
            self.cfg_file.unlink()
        self.maptool.CFG_FILE = self.cfg_file
        self.old_frame = self.maptool._current_frame
        self.old_urlopen = self.maptool.urllib.request.urlopen
        self.maptool._current_frame = lambda: (_border_frame(), None)
        self.maptool.urllib.request.urlopen = lambda *a, **k: _Response()

    def tearDown(self):
        self.maptool._current_frame = self.old_frame
        self.maptool.urllib.request.urlopen = self.old_urlopen

    def _call(self, body):
        response = asyncio.run(self.maptool.detect_hud_box(_Request(body)))
        self.assertEqual(response.status_code, 200, response.body)
        return json.loads(response.body)

    def test_point_expands_to_content_box_and_saves_seed(self):
        data = self._call({"point": [170, 125], "frame": [360, 300]})
        self.assertTrue(data["ok"])
        self.assertLessEqual(data["box"][0], 52)
        self.assertGreaterEqual(data["box"][2], 256)
        self.assertLessEqual(data["box"][1], 72)
        self.assertGreaterEqual(data["box"][3], 178)
        cfg = self.maptool._load_cfg()
        self.assertEqual(cfg["hud_seed_point"], [170, 125])
        self.assertEqual(cfg["hud_seed_frame"], [360, 300])

    def test_refresh_without_point_reuses_saved_seed(self):
        first = self._call({"point": [170, 125], "frame": [360, 300]})
        second = self._call({})
        self.assertEqual(first["box"], second["box"])
        self.assertEqual(second["point"], [170, 125])


    def test_detect_uses_content_box_refiner(self):
        calls = []
        expected = [8, 74, 250, 176]

        def fake_refine(frame, box, **kwargs):
            calls.append(tuple(int(v) for v in box))
            return expected

        old_refine = self.maptool.refine_hud_content_box
        self.maptool.refine_hud_content_box = fake_refine
        try:
            data = self._call({"point": [170, 125], "frame": [360, 300]})
        finally:
            self.maptool.refine_hud_content_box = old_refine
        self.assertTrue(data["ok"])
        self.assertEqual(data["box"], expected)
        self.assertEqual(len(calls), 1)

    def test_match_identifies_content_crop_not_white_border(self):
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        calls = []

        class FakeMapId:
            def hud_crop(self, frame, box=None, normalize=True):
                calls.append(tuple(int(v) for v in box))
                x0, y0, x1, y1 = [int(v) for v in box]
                return frame[y0:y1, x0:x1], list(box)

            def identify(self, hud=None, top_k=5):
                conf = 0.91 if calls[-1] == (13, 82, 129, 184) else 0.42
                return {"ok": True, "candidates": [
                    {"map_id": "105040200", "conf": conf}]}

        score, box, result = self.maptool._identify_best_crop(
            frame, [6, 72, 136, 186], mapid=FakeMapId())
        self.assertIn((13, 82, 129, 184), calls)
        self.assertEqual(box, [13, 82, 129, 184])
        self.assertAlmostEqual(score, 0.91)
        self.assertEqual(result["candidates"][0]["map_id"], "105040200")



if __name__ == "__main__":
    unittest.main()
