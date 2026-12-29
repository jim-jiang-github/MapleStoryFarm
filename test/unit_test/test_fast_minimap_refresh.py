# -*- coding: utf-8 -*-
"""Fast neighbour-first minimap refresh without a full library scan."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from nav import mapid, nearby_maps  # noqa: E402


def _write_map(root, map_id, image):
    directory = root / map_id
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / "minimap.png"), image)
    (directory / "minimap.json").write_text(json.dumps({
        "file": "minimap.png", "w": 80, "h": 40,
        "sx": 1, "sy": 1, "center_x": 40, "center_y": 20, "scale": 1,
        "name": f"map-{map_id}",
    }), encoding="utf-8")


class FastMinimapRefreshTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.maproot = base / "mapdata"
        self.navroot = base / "navdata"
        self.profile = base / "profile"
        self.profile.mkdir()
        self.current = np.full((40, 80, 3), 63, np.uint8)
        self.current[4:-4, 4:-4] = np.random.default_rng(11).integers(
            35, 210, (32, 72, 3), dtype=np.uint8)
        self.next_map = np.full((40, 80, 3), 63, np.uint8)
        self.next_map[4:-4, 4:-4] = np.random.default_rng(23).integers(
            35, 210, (32, 72, 3), dtype=np.uint8)
        _write_map(self.maproot, "001000000", self.current)
        _write_map(self.maproot, "001000001", self.next_map)
        _write_map(self.maproot, "009000000", self.current)
        for mid, target in (("001000000", 1000001), ("001000001", 1000000)):
            directory = self.navroot / mid
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "annotations.json").write_text(json.dumps({
                "map_id": mid, "name": mid,
                "prev_map": "001000001", "next_map": "001000001",
                "link": {"from": mid, "to": "009000000"},
                "portals": [{"name": "out00", "pt": 2, "world": [0, 0],
                            "target_map": target}],
            }), encoding="utf-8")
        self.frame = np.full((240, 400, 3), 40, np.uint8)
        self.frame[20:60, 15:95] = self.next_map
        self.patches = [
            patch.dict(os.environ, {
                "TIMESAVER_MAPDATA_DIR": str(self.maproot),
                "TIMESAVER_NAVDATA_DIR": str(self.navroot),
            }, clear=False),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        nearby_maps.invalidate_cache()
        self.addCleanup(nearby_maps.invalidate_cache)

    def test_neighbour_lookup_prioritises_portal_targets(self):
        ids = nearby_maps.neighbour_map_ids("001000000")
        self.assertEqual(ids[0], "001000000")
        self.assertIn("001000001", ids[:3])
        self.assertNotIn("009000000", ids)

    def test_fast_identify_loads_only_candidate_maps(self):
        identifier = mapid.MapIdentifier(quiet=True)
        with patch.object(mapid, "iter_minimap_dirs",
                          side_effect=AssertionError("full scan triggered")):
            result = identifier.identify_fast(
                self.next_map, ["001000000", "001000001"], stop_at=0.88)
        self.assertFalse(identifier._loaded)
        self.assertTrue(result["candidates"])
        self.assertEqual(result["candidates"][0]["map_id"], "001000001")
        self.assertGreaterEqual(result["candidates"][0]["conf"], 0.9)

    def test_fingerprint_index_is_persisted_and_reused(self):
        from nav import mapid

        with patch.dict(os.environ, {"TIMESAVER_DATA_DIR": str(self.profile)},
                        clear=False):
            first = mapid.MapIdentifier(quiet=True, fingerprint_only=True)
            first._ensure_entries()
            self.assertEqual(sorted(first.mids),
                             ["001000000", "001000001", "009000000"])
            self.assertEqual(first.entries, [])
            cache_files = list((self.profile / "cache").glob(
                "minimap-fingerprints-v4_*.txt"))
            self.assertEqual(len(cache_files), 1)

            with patch.dict(mapid._INDEX_CACHE, clear=True), \
                    patch.dict(mapid._FINGERPRINT_CACHE, clear=True), \
                    patch.object(mapid.MapIdentifier, "_build_entries",
                                 side_effect=AssertionError("cache not used")):
                second = mapid.MapIdentifier(quiet=True, fingerprint_only=True)
                second._ensure_entries()
                self.assertEqual(second.mids, first.mids)
                self.assertEqual(second.thumbs.shape, first.thumbs.shape)

            _write_map(self.maproot, "001000002", self.current)
            with patch.dict(mapid._INDEX_CACHE, clear=True), \
                    patch.dict(mapid._FINGERPRINT_CACHE, clear=True):
                third = mapid.MapIdentifier(quiet=True, fingerprint_only=True)
                third._ensure_entries()
                self.assertIn("001000002", third.mids)

    def test_refresh_identifies_map_with_fingerprints_without_template_match(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from infra import paths as apppaths
        from web.routes import minimap as route

        cfg_patch = patch.object(apppaths, "DATA_DIR", self.profile)
        frame_patch = patch.object(route.screen, "grabber",
                                   SimpleSnapshot(self.frame))
        cfg_patch.start()
        frame_patch.start()
        self.addCleanup(cfg_patch.stop)
        self.addCleanup(frame_patch.stop)
        route._load_cfg()
        (self.profile / "navdbg.json").write_text(json.dumps({
            "map_id": "001000000",
            "hud_box_manual": [15, 20, 95, 60],
            "hud_box_frame": [400, 240],
        }), encoding="utf-8")
        app = FastAPI()
        app.include_router(route.router)
        client = TestClient(app)
        with patch.object(mapid.MapIdentifier, "identify",
                          side_effect=AssertionError("template match triggered")), \
                patch.object(mapid.MapIdentifier, "identify_fast",
                             side_effect=AssertionError("template match triggered")):
            response = client.post("/api/mm/detect_hud_box", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["map_id"], "001000001")
        self.assertEqual(data["match"]["method"], "fingerprint")
        self.assertGreaterEqual(data["match"]["score"], 0.7)


class SimpleSnapshot:
    def __init__(self, frame):
        self.frame = frame

    def snapshot(self):
        return self.frame


if __name__ == "__main__":
    unittest.main()
