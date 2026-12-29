# -*- coding: utf-8 -*-
"""Wide minimap regressions: HUD shows a scrolled window, not the full canvas."""
from __future__ import annotations

import os
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets" / "mapid"
CASES = json.loads((ASSETS / "cases.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT))

from nav import mapid  # noqa: E402
from nav.minimatch import identify_map, identify_map_fingerprint  # noqa: E402


class WideMinimapIdentificationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.maproot = base / "mapdata"
        self.profile = base / "profile"
        self.profile.mkdir()
        source = ASSETS / "minimaps"
        required = set()
        for case in CASES:
            required.add(str(case["map_id"]))
            required.update(str(mid) for mid in case.get("forbidden") or ())
        for mid in sorted(required):
            target = self.maproot / mid
            target.mkdir(parents=True, exist_ok=True)
            for name in ("minimap.png", "minimap.json", "minimap_mask.png"):
                shutil.copy2(source / mid / name, target / name)
        self.patches = [
            patch.dict(os.environ, {
                "TIMESAVER_MAPDATA_DIR": str(self.maproot),
                "TIMESAVER_DATA_DIR": str(self.profile),
            }, clear=False),
            patch.dict(mapid._INDEX_CACHE, clear=True),
            patch.dict(mapid._FINGERPRINT_CACHE, clear=True),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self._clear_caches)

    @staticmethod
    def _clear_caches():
        mapid._INDEX_CACHE.clear()
        mapid._FINGERPRINT_CACHE.clear()

    def _identify(self, hud_name, box):
        frame = cv2.imread(str(ASSETS / hud_name))
        self.assertIsNotNone(frame)
        identifier = mapid.MapIdentifier(quiet=True, fingerprint_only=True)
        return identify_map_fingerprint(frame, box, identifier, top_k=3)

    def test_wide_canvas_uses_horizontal_window_fingerprints(self):
        canvas = np.zeros((123, 340), dtype=np.uint8)
        view_w = mapid.HUD_VIEW_WIDTH
        views = mapid.MapIdentifier._views(canvas)
        self.assertEqual(len(views), mapid.VIEWPORTS)
        self.assertEqual([view.shape for view in views],
                         [(123, view_w)] * mapid.VIEWPORTS)
        self.assertEqual([int(view[0, 0]) for view in views], [0, 0, 0])

        canvas[:, 0:view_w] = 10
        canvas[:, 65:65 + view_w] = 20
        canvas[:, 130:130 + view_w] = 30
        views = mapid.MapIdentifier._views(canvas)
        self.assertEqual([int(view[0, 0]) for view in views], [10, 20, 30])

    def test_fingerprint_identification_matches_registered_cases(self):
        for case in CASES:
            with self.subTest(hud=case["hud"]):
                best = self._identify(case["hud"], case["box"])
                self.assertIsNotNone(best)
                score, _box, result = best
                top = result["candidates"][0]
                self.assertEqual(top["map_id"], str(case["map_id"]))
                self.assertEqual(top["name"], case["name"])
                self.assertGreaterEqual(score, float(case["min_score"]))
                for mid in case.get("forbidden") or ():
                    self.assertNotEqual(top["map_id"], str(mid))

    def test_maptool_template_path_matches_minimap_canvas(self):
        # maptool 的手动匹配路径也直接读 minimap.png，不碰 fullmap.png
        identifier = mapid.MapIdentifier(quiet=True)
        for case in CASES:
            with self.subTest(hud=case["hud"]):
                frame = cv2.imread(str(ASSETS / case["hud"]))
                self.assertIsNotNone(frame)
                best = identify_map(frame, case["box"], identifier)
                self.assertIsNotNone(best)
                score, _crop_box, result = best
                self.assertEqual(result["candidates"][0]["map_id"],
                                 str(case["map_id"]))
                self.assertGreaterEqual(score, float(case["min_score"]))


if __name__ == "__main__":
    unittest.main()
