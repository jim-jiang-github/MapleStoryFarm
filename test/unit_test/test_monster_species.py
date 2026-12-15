# -*- coding: utf-8 -*-
"""Monster species candidate classifier smoke tests."""
import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

def _isolated_data_dir_with_appdata_models():
    """Copy the externally managed AppData models into a temporary data root."""
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    source = (Path(appdata) / "MapleStoryFarm" / "resources" / "models"
              / "monster_species")
    if not source.is_dir():
        raise FileNotFoundError(f"AppData 模型目录不存在: {source}")
    data_root = Path(tempfile.mkdtemp(prefix="msf-species-"))
    shutil.copytree(source, data_root / "resources" / "models" / "monster_species")
    return data_root


TEST_DATA_ROOT = _isolated_data_dir_with_appdata_models()
os.environ["MAPLE_DATA_DIR"] = str(TEST_DATA_ROOT)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from vision import monster_species as ms


class MonsterSpeciesTest(unittest.TestCase):
    def setUp(self):
        resource_patch = patch.object(
            ms.apppaths, "RESOURCE_ROOT", TEST_DATA_ROOT / "resources")
        legacy_patch = patch.object(
            ms.apppaths, "LEGACY_RESOURCE_ROOT", TEST_DATA_ROOT / "empty-resources")
        resource_patch.start()
        legacy_patch.start()
        self.addCleanup(resource_patch.stop)
        self.addCleanup(legacy_patch.stop)

    def test_normalize_map_id(self):
        self.assertEqual(ms.normalize_map_id("50000"), "000050000")
        self.assertEqual(ms.normalize_map_id("102000000"), "102000000")
        self.assertEqual(ms.normalize_map_id(None), "")

    def test_feature_vector_has_index_dim(self):
        image = np.full((48, 32, 3), 40, dtype=np.uint8)
        cv2 = __import__("cv2")
        cv2.rectangle(image, (8, 6), (24, 42), (180, 120, 60), -1)
        vec = ms.feature_vector(image)
        self.assertEqual(vec.shape, (1828,))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_hog_fallback_matches_opencv(self):
        cv2 = __import__("cv2")
        if not hasattr(cv2, "HOGDescriptor"):
            self.skipTest("OpenCV build has no HOGDescriptor reference")
        image = np.random.default_rng(7).integers(0, 256, (64, 64), dtype=np.uint8)
        reference = cv2.HOGDescriptor(
            (64, 64), (16, 16), (8, 8), (8, 8), 9).compute(image).reshape(-1)
        fallback = ms._FallbackHOG().compute(image)
        self.assertEqual(fallback.shape, (1764,))
        cosine = float(np.dot(reference, fallback)
                       / (np.linalg.norm(reference) * np.linalg.norm(fallback)))
        self.assertGreater(cosine, 0.999)

    def test_classify_tracks_keeps_coarse_name(self):
        class FakeIndex:
            candidate_ids = [1]

            def set_map(self, map_id):
                self.map_id = map_id

            def classify(self, tid, crop, conf):
                return {"id": "1110100", "name": "绿蘑菇", "score": 0.91,
                        "margin": 0.35, "state": "ok", "raw_id": "1110100"}

            def forget_missing(self, active_tids):
                pass

        tracks = [{"tid": 7, "name": "mob", "box": [4, 4, 40, 40],
                   "conf": 0.92, "hits": 4}]
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        with (patch.object(ms, "_INDEX", FakeIndex()),
              patch.object(ms, "_load_conf", return_value={
                  "enabled": True, "min_score": 0.42, "min_margin": 0.04,
                  "vote_window": 5, "min_votes": 2})):
            ms.classify_tracks(frame, tracks, "100020000")
        track = tracks[0]
        self.assertEqual(track["name"], "mob")
        self.assertEqual(track["species_name"], "绿蘑菇")
        self.assertEqual(track["species_state"], "ok")

    def test_map_override_supplies_current_client_candidates(self):
        idx = ms._Index()
        idx.set_map("101040001")
        names = [idx.mobs[idx.order[row]]["name"] for row in idx.candidate_ids]
        self.assertEqual(names, ["野猪", "黑斧木妖", "幼魔精灵"])

    def test_local_map_annotations_supply_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "900000001").mkdir()
            (root / "900000001" / "annotations.json").write_text(json.dumps({
                "map_id": "900000001",
                "life_points": [
                    {"type": "m", "id": "2230102", "name": "野猪"},
                    {"type": "m", "id": "3230300", "name": "幼魔精灵"},
                    {"type": "m", "id": "2230102", "name": "野猪"},
                    {"type": "n", "id": "9000000", "name": "NPC"},
                ],
            }, ensure_ascii=False), encoding="utf-8")
            with patch.object(ms.apppaths, "mapdata_dir", return_value=tmp):
                idx = ms._Index()
                idx.set_map("900000001")
            names = [idx.mobs[idx.order[row]]["name"] for row in idx.candidate_ids]
        self.assertEqual(names, ["野猪", "幼魔精灵"])

    def test_per_mob_margin_guard_rejects_ambiguous_match(self):
        idx = object.__new__(ms._Index)
        idx.candidate_matrix = np.array([[0.8, 0.0], [0.75, 0.0]], dtype=np.float32)
        idx.candidate_ids = [0, 1]
        idx.order = ["3230300", "2230102"]
        idx.mobs = {
            "3230300": {"name": "幼魔精灵"},
            "2230102": {"name": "野猪"},
        }
        idx.min_margins = {"3230300": 0.10}
        idx.votes = {}
        idx.last_run = {}
        idx.last_result = {}
        conf = {"min_score": 0.42, "min_margin": 0.005, "vote_window": 5,
                "min_votes": 2, "interval_s": 0.0}
        with patch.object(ms, "feature_vector", return_value=np.array([1.0, 0.0], dtype=np.float32)):
            result = idx.classify(7, np.zeros((16, 16, 3), dtype=np.uint8), conf)
        self.assertEqual(result["raw_id"], "3230300")
        self.assertFalse(result["raw_accepted"])
        self.assertEqual(result["state"], "voting")

    def test_min_margin_override_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map_overrides.json"
            path.write_text(json.dumps({
                "min_margins": {"3230300": 0.08},
            }, ensure_ascii=False), encoding="utf-8")
            margins = ms._Index._load_min_margins(path)
        self.assertAlmostEqual(margins["3230300"], 0.08)

    def test_set_enabled_persists_global_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "speciesconf.json"
            conf.write_text(json.dumps({
                "version": 2,
                "enabled": True,
                "min_score": 0.42,
                "min_margin": 0.005,
            }, ensure_ascii=False), encoding="utf-8")
            with patch.object(ms, "CONF_FILE", conf):
                self.assertFalse(ms.set_enabled(False))
                self.assertFalse(json.loads(conf.read_text(encoding="utf-8"))["enabled"])
                self.assertTrue(ms.set_enabled(True))
                self.assertTrue(json.loads(conf.read_text(encoding="utf-8"))["enabled"])

    def test_toggle_route_updates_species_switch(self):
        from web.routes import detect as detect_route

        with (
            patch.object(detect_route.monster_species, "set_enabled", return_value=False) as setter,
            patch.object(detect_route.monster_species, "status", return_value={
                "enabled": False, "configured": False, "available": True,
            }),
        ):
            response = asyncio.run(detect_route.detect_species(on=0))
        setter.assert_called_once_with(False)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(json.loads(response.body)["configured"])

    def test_webui_exposes_species_switch(self):
        source = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="speciesSwitch"', source)
        self.assertIn('/api/detect/species?on=', source)

    def test_legacy_margin_default_is_migrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "speciesconf.json"
            conf.write_text(json.dumps({
                "enabled": True,
                "min_score": 0.42,
                "min_margin": 0.04,
            }, ensure_ascii=False), encoding="utf-8")
            with patch.object(ms, "CONF_FILE", conf):
                data = ms._load_conf()
        self.assertEqual(data["version"], 2)
        self.assertEqual(data["min_margin"], 0.005)

    def test_index_loads_and_maps_candidates(self):
        idx = ms._Index()
        idx.set_map("100020000")
        self.assertGreater(len(idx.candidate_ids), 0)
        self.assertIn("1110100", [idx.order[row] for row in idx.candidate_ids])

    def test_model_comes_from_isolated_appdata_copy(self):
        expected = (TEST_DATA_ROOT / "resources" / "models" / "monster_species").resolve()
        actual = Path(ms.apppaths.model_dir(ms.INDEX_NAME)).resolve()
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
