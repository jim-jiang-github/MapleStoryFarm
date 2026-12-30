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
        # 宽地图回归夹具：真实天空之城截图与其同区段候选。
        required = {"200000000", "200000200"}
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

    def test_fingerprint_shortlist_expands_verified_map_group(self):
        class FakeIdentifier:
            mids = ["900000000", "900000001", "800000001"]
            names = ["天空之城", "同区候选", "错误区域"]

            def _ensure_entries(self):
                return None

            def hud_crop(self, frame, box=None, normalize=False):
                return frame, None

            def fingerprint_matches(self, crop, limit=24, map_ids=None):
                return {"matches": [
                    {"map_id": "900000001", "name": "同区候选",
                     "score": 0.62, "crop_index": 0},
                    {"map_id": "800000001", "name": "错误区域",
                     "score": 0.61, "crop_index": 0},
                ]}

            def _subset_entries(self, map_ids):
                names = dict(zip(self.mids, self.names))
                return [{"map_id": mid, "canvas": mid}
                        for mid in map_ids if mid in names]

            def _preprocess(self, crop):
                return crop, None

            def _qcrops(self, gray):
                return [gray]

            def _score_one(self, query, canvas, scales):
                return {"900000000": 0.95}.get(canvas, 0.20)

        frame = np.zeros((64, 120), dtype=np.uint8)
        score, _box, result = identify_map_fingerprint(
            frame, [10, 10, 110, 58], FakeIdentifier())
        self.assertGreaterEqual(score, 0.9)
        self.assertEqual(result["candidates"][0]["map_id"], "900000000")
        self.assertEqual(result["candidates"][0]["name"], "天空之城")

    def test_sky_city_screenshot_recovers_missing_fingerprint_candidate(self):
        class SeedOnlyIdentifier(mapid.MapIdentifier):
            def fingerprint_matches(self, crop, limit=24, map_ids=None):
                # 固定模拟线上出现的漏召回：粗筛只送出同区段的另一个地图，
                # 正确的 200000000 必须靠同区段扩展进入原尺寸模板复核。
                return {"matches": [{
                    "map_id": "200000200", "name": "天空之城公园",
                    "score": 0.62, "crop_index": 0,
                }]}

        hud = cv2.imread(str(ASSETS / "sky_city_orbis_hud.png"))
        self.assertIsNotNone(hud)
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[:hud.shape[0], :hud.shape[1]] = hud
        identifier = SeedOnlyIdentifier(quiet=True, fingerprint_only=True)
        best = identify_map_fingerprint(
            frame, [6, 72, 190, 184], identifier, top_k=3)
        self.assertIsNotNone(best)
        score, _box, result = best
        self.assertEqual(result["candidates"][0]["map_id"], "200000000")
        self.assertEqual(result["candidates"][0]["name"], "天空之城")
        self.assertGreaterEqual(score, 0.8)


if __name__ == "__main__":
    unittest.main()
