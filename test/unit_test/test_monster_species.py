# -*- coding: utf-8 -*-
"""Monster species candidate classifier smoke tests."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="msf-species-"))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from vision import monster_species as ms


class MonsterSpeciesTest(unittest.TestCase):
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
        self.assertEqual(names, ["野猪", "黑斧木妖"])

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


if __name__ == "__main__":
    unittest.main()
