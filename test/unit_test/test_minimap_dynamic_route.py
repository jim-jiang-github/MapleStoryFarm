# -*- coding: utf-8 -*-
"""Dynamic auto-map identification must stay single-flight and preserve state on misses."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from infra import paths as apppaths  # noqa: E402
from web.routes import minimap as route  # noqa: E402


class DynamicMapRouteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.profile = Path(self.tmp.name)
        self.frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.cfg = {
            "map_id": "101030400",
            "hud_box_manual": [6, 72, 216, 201],
            "hud_box_frame": [1366, 768],
        }
        (self.profile / "navdbg.json").write_text(
            json.dumps(self.cfg), encoding="utf-8")
        self.patches = [
            patch.object(apppaths, "DATA_DIR", self.profile),
            patch.object(route, "refine_hud_content_box",
                         return_value=[6, 72, 137, 217]),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def test_overlapping_identification_is_skipped_not_queued(self):
        with route._identify_lock:
            with patch.object(route, "_identify_basic_map") as identify:
                self.assertIsNone(route.dynamic_check(self.frame))
                identify.assert_not_called()

    def test_failed_identification_keeps_previous_map_id(self):
        with patch.object(route, "_identify_basic_map", return_value=None):
            self.assertIsNone(route.dynamic_check(self.frame))
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["map_id"], "101030400")

    def test_low_score_identification_keeps_previous_map_id(self):
        weak = {"map_id": "999999999", "name": "wrong", "score": 0.3}
        with patch.object(route, "_identify_basic_map", return_value=weak):
            self.assertIsNone(route.dynamic_check(self.frame))
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["map_id"], "101030400")

    def test_successful_dynamic_check_updates_box_and_notifies_listener(self):
        found = {"map_id": "101030400", "name": "东部岩山Ⅰ", "score": 0.99}
        listener = Mock()
        route.set_hud_box_listener(listener)
        self.addCleanup(lambda: route._hud_box_listeners.remove(listener)
                        if listener in route._hud_box_listeners else None)
        with patch.object(route, "_identify_basic_map", return_value=found):
            data = route.dynamic_check(self.frame)
        self.assertIsNotNone(data)
        self.assertEqual(data["map_id"], "101030400")
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["map_id"], "101030400")
        self.assertEqual(cfg["hud_box_refined"], [6, 72, 137, 217])
        listener.assert_called_once_with(
            [6, 72, 137, 217], [1366, 768], map_id="101030400")

    def test_clear_minimap_removes_box_and_match_and_notifies_listener(self):
        clear_listener = Mock()
        route.set_hud_box_clear_listener(clear_listener)
        self.addCleanup(
            lambda: route._hud_box_clear_listeners.remove(clear_listener)
            if clear_listener in route._hud_box_clear_listeners else None)
        with patch.object(route.minimap, "reload_profile") as reload_profile:
            route.clear_minimap()
        self.assertEqual(reload_profile.call_count, 1)
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        for key in ("hud_box_manual", "hud_box_refined", "hud_box_frame",
                    "hud_seed_point", "hud_seed_frame"):
            self.assertIsNone(cfg[key])
        self.assertEqual(cfg["map_id"], "")
        clear_listener.assert_called_once_with()

    def test_clear_then_dynamic_check_reidentifies_and_restores_box(self):
        found = {"map_id": "101030401", "name": "废弃都市", "score": 0.98}
        listener = Mock()
        route.set_hud_box_listener(listener)
        self.addCleanup(lambda: route._hud_box_listeners.remove(listener)
                        if listener in route._hud_box_listeners else None)
        route.clear_minimap()
        with patch.object(route, "_identify_basic_map", return_value=found):
            data = route.dynamic_check(self.frame)
        self.assertIsNotNone(data)
        self.assertEqual(data["map_id"], "101030401")
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["map_id"], "101030401")
        self.assertEqual(cfg["hud_box_manual"], [6, 72, 137, 217])
        self.assertEqual(cfg["hud_box_refined"], [6, 72, 137, 217])
        listener.assert_called_once_with(
            [6, 72, 137, 217], [1366, 768], map_id="101030401")


if __name__ == "__main__":
    unittest.main()
