# -*- coding: utf-8 -*-
"""Basic minimap runtime and routes without full navigation resources."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets" / "hud_box"
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-mm-runtime-"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from nav import minidata  # noqa: E402
from nav.minilocator import MinimapLocator  # noqa: E402
from vision import minimap  # noqa: E402


def write_basic_map(root: Path, map_id: str, dot=(31, 13)): 
    directory = root / map_id
    directory.mkdir(parents=True, exist_ok=True)
    image = np.full((40, 80, 3), 40, np.uint8)
    image[8:24, 12:66] = (90, 140, 40)
    cv2.circle(image, dot, 4, (0, 230, 250), -1)
    self_path = directory / "minimap.png"
    cv2.imwrite(str(self_path), image)
    (directory / "minimap.json").write_text(json.dumps({
        "file": "minimap.png", "w": 80, "h": 40,
        "sx": 1, "sy": 1, "center_x": 40, "center_y": 20, "scale": 1,
        "name": f"map-{map_id}",
    }), encoding="utf-8")
    return image


class BasicMinimapResourcesTest(unittest.TestCase):
    def test_runtime_map_box_prefers_refined_over_stale_manual(self):
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        box = minimap._runtime_map_box({
            "hud_box_manual": [1, 2, 190, 130],
            "hud_box_refined": [15, 20, 95, 60],
            "hud_box_frame": [400, 240],
        }, frame)
        self.assertEqual(box, [15, 20, 95, 60])

    def test_low_confidence_match_discards_stale_hud_alignment_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            directory = data / "resources" / "mapdata" / "001000000"
            directory.mkdir(parents=True)
            rng = np.random.default_rng(7)
            canvas = rng.integers(35, 220, (40, 80, 3), dtype=np.uint8)
            cv2.circle(canvas, (35, 20), 4, (0, 230, 250), -1)
            cv2.imwrite(str(directory / "minimap.png"), canvas)
            (directory / "minimap.json").write_text(json.dumps({
                "file": "minimap.png", "w": 80, "h": 40,
                "sx": 1, "sy": 1, "center_x": 40, "center_y": 20,
                "scale": 1, "name": "cache-recovery",
            }), encoding="utf-8")

            frame = np.full((120, 160, 3), 20, np.uint8)
            frame[15:55, 15:95] = canvas
            with patch.dict(os.environ, {"TIMESAVER_DATA_DIR": str(data)},
                            clear=False):
                os.environ.pop("TIMESAVER_MAPDATA_DIR", None)
                os.environ.pop("TIMESAVER_NAVDATA_DIR", None)
                locator = MinimapLocator("001000000", quiet=True)
            locator.set_hud_box([10, 10, 100, 60])
            locator._refined_box = [10, 10, 100, 60]
            locator._hud_patch_offset = (0, 0)

            result = locator.locate(frame)

            self.assertTrue(result["ok"])
            self.assertGreater(result["conf"], 0.9)

    def test_minimap_and_navigation_roots_are_resolved_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            basic = data / "resources" / "mapdata" / "001000000"
            nav = data / "mapdata" / "002000000"
            basic.mkdir(parents=True)
            nav.mkdir(parents=True)
            (basic / "minimap.json").write_text(json.dumps({
                "file": "minimap.png", "w": 80, "h": 40,
                "center_x": 1, "center_y": 2, "scale": 1,
            }), encoding="utf-8")
            (nav / "annotations.json").write_text(json.dumps({
                "fullmap": {"w": 100, "h": 100}, "footholds": [{"id": 1}],
            }), encoding="utf-8")
            (nav / "fullmap.png").write_bytes(b"full")
            with patch.dict(os.environ, {"TIMESAVER_DATA_DIR": str(data)},
                            clear=False):
                os.environ.pop("TIMESAVER_MAPDATA_DIR", None)
                os.environ.pop("TIMESAVER_NAVDATA_DIR", None)
                self.assertEqual(minidata.minimap_root(), data / "resources" / "mapdata")
                self.assertEqual(minidata.navigation_root(), data / "mapdata")

    def test_dedicated_navdata_root_takes_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            basic = data / "resources" / "mapdata" / "001000000"
            basic.mkdir(parents=True)
            (basic / "minimap.json").write_text(json.dumps({
                "file": "minimap.png", "w": 80, "h": 40,
                "center_x": 1, "center_y": 2, "scale": 1,
            }), encoding="utf-8")
            dedicated = data / "resources" / "navdata" / "001000000"
            dedicated.mkdir(parents=True)
            (dedicated / "annotations.json").write_text(json.dumps({
                "fullmap": {"w": 100, "h": 100},
                "footholds": [{"id": 1}],
            }), encoding="utf-8")
            (dedicated / "fullmap.png").write_bytes(b"full")
            legacy = data / "mapdata" / "002000000"
            legacy.mkdir(parents=True)
            (legacy / "annotations.json").write_text(json.dumps({
                "fullmap": {"w": 100, "h": 100},
                "footholds": [{"id": 1}],
            }), encoding="utf-8")
            (legacy / "fullmap.png").write_bytes(b"full")
            with patch.dict(os.environ, {"TIMESAVER_DATA_DIR": str(data)},
                            clear=False):
                os.environ.pop("TIMESAVER_MAPDATA_DIR", None)
                os.environ.pop("TIMESAVER_NAVDATA_DIR", None)
                self.assertEqual(minidata.minimap_root(), data / "resources" / "mapdata")
                self.assertEqual(minidata.navigation_root(), data / "resources" / "navdata")

    def test_explicit_navdata_env_does_not_change_minimap_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            basic = data / "resources" / "mapdata" / "001000000"
            basic.mkdir(parents=True)
            (basic / "minimap.json").write_text(json.dumps({
                "file": "minimap.png", "w": 80, "h": 40,
                "center_x": 1, "center_y": 2, "scale": 1,
            }), encoding="utf-8")
            nav = data / "navdata"
            nav.mkdir()
            with patch.dict(os.environ, {
                    "TIMESAVER_DATA_DIR": str(data), "TIMESAVER_NAVDATA_DIR": str(nav)},
                    clear=False):
                os.environ.pop("TIMESAVER_MAPDATA_DIR", None)
                self.assertEqual(minidata.minimap_root(), data / "resources" / "mapdata")
                self.assertEqual(minidata.navigation_root(), nav)

    def test_standalone_minimap_metadata_loads_without_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_basic_map(root, "001000000")
            directory = root / "001000000"
            meta = minidata.load_minimap_meta(directory)
            self.assertEqual(meta["file"], "minimap.png")
            self.assertTrue(minidata.has_minimap(directory))
            self.assertFalse(minidata.has_navigation(directory))

    def test_legacy_annotations_remain_a_valid_basic_minimap_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "001000000"
            directory.mkdir()
            image = np.full((40, 80, 3), 90, np.uint8)
            cv2.imwrite(str(directory / "minimap.png"), image)
            (directory / "annotations.json").write_text(json.dumps({
                "name": "legacy-map",
                "minimap": {"file": "minimap.png", "w": 80, "h": 40,
                            "center_x": 40, "center_y": 20, "scale": 1},
                "fullmap": {"w": 100, "h": 100},
                "footholds": [{"id": 1}],
            }), encoding="utf-8")
            (directory / "fullmap.png").write_bytes(b"full")
            meta = minidata.load_minimap_meta(directory)
            self.assertEqual(meta["file"], "minimap.png")
            self.assertEqual(meta["name"], "legacy-map")
            self.assertTrue(minidata.has_minimap(directory))
            self.assertTrue(minidata.has_navigation(directory))


class BasicMinimapRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.maproot = self.root / "mapdata"
        self.profile = self.root / "profile"
        self.profile.mkdir()
        self.map_image = write_basic_map(self.maproot, "001000000")
        self.frame = np.full((240, 400, 3), 40, np.uint8)
        self.frame[20:60, 15:95] = self.map_image
        self.patches = [
            patch.dict(os.environ, {"TIMESAVER_MAPDATA_DIR": str(self.maproot)},
                       clear=False),
            patch.object(minimap.apppaths, "DATA_DIR", self.profile),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.old_cfg_source = minimap._cfg_source[0]
        self.old_frame_source = minimap._frame_source[0]
        self.old_player_x_source = minimap._player_screen_x_source[0]
        minimap.set_config_source(lambda: {})
        minimap.set_frame_source(lambda: self.frame)
        minimap.set_player_screen_x_source(lambda: None)
        minimap.reset_profile_state()
        self.addCleanup(minimap.set_config_source, self.old_cfg_source)
        self.addCleanup(minimap.set_frame_source, self.old_frame_source)
        self.addCleanup(minimap.set_player_screen_x_source, self.old_player_x_source)
        self.addCleanup(minimap.reset_profile_state)

    def write_cfg(self, map_id="001000000", box=None):
        (self.profile / "navdbg.json").write_text(json.dumps({
            "map_id": map_id,
            "hud_box_manual": box or [15, 20, 95, 60],
            "hud_box_frame": [400, 240],
        }), encoding="utf-8")
        minimap.reset_profile_state()

    def test_template_match_publishes_hud_dot_and_view(self):
        self.write_cfg()
        result = minimap._detect_independent(self.frame)
        self.assertEqual(result["source"], "minimap")
        self.assertEqual(result["hud"], [15, 20, 95, 60])
        self.assertIsNotNone(result["view"])
        self.assertAlmostEqual(result["px"][0], 46.0, delta=1.0)
        self.assertAlmostEqual(result["px"][1], 33.0, delta=1.0)

        self.assertTrue(minimap._publish_detection(result))
        info = minimap.mm_info()
        self.assertTrue(info["ok"])
        self.assertEqual(info["map_id"], "001000000")
        self.assertIsNotNone(info["dot"])
        self.assertIsNotNone(info["view"])

    def test_detected_view_uses_character_screen_x_as_anchor(self):
        self.write_cfg()
        centered = minimap._detect_independent(self.frame)["view"]
        minimap.set_player_screen_x_source(lambda: 300.0)
        anchored = minimap._detect_independent(self.frame)["view"]
        self.assertIsNotNone(centered)
        self.assertIsNotNone(anchored)
        self.assertLess(anchored[0], centered[0])
        # 400px 基准图的 scale=1，视野投影宽 400px；黄点 x=46 必须
        # 正好落在锚定前 300/400 的视野位置。
        self.assertAlmostEqual(anchored[0], (46.0 - 300.0) / 400.0, delta=0.004)
        self.assertAlmostEqual(anchored[2], (46.0 - 300.0 + 400.0) / 400.0,
                               delta=0.004)

    def test_match_failure_keeps_an_estimated_view_for_preview_range_lines(self):
        self.write_cfg()
        old = minimap._detect_independent(self.frame)
        minimap._publish_detection(old)
        self.assertIsNotNone(minimap.mm_state["view"])

        failed = np.full((240, 400, 3), 120, np.uint8)
        failed[20:60, 15:95] = np.random.default_rng(4).integers(
            0, 255, (40, 80, 3), dtype=np.uint8)
        cv2.circle(failed, (45, 35), 4, (0, 230, 250), -1)
        result = minimap._detect_independent(failed)
        self.assertEqual(result["source"], "dot")
        self.assertIsNotNone(result["view"])
        self.assertTrue(all(np.isfinite(float(v)) for v in result["view"]))
        self.assertIsNotNone(result["dot"])

        self.assertTrue(minimap._publish_detection(result))
        self.assertIsNotNone(minimap.mm_state["dot"])
        self.assertIsNotNone(minimap.mm_state["view"])

    def test_no_detection_clears_previous_dot_and_view_immediately(self):
        self.write_cfg()
        minimap._publish_detection(minimap._detect_independent(self.frame))
        empty = np.zeros_like(self.frame)
        self.assertFalse(minimap._publish_detection(
            minimap._detect_independent(empty)))
        self.assertIsNone(minimap.mm_state["dot"])
        self.assertIsNone(minimap.mm_state["px"])
        self.assertIsNone(minimap.mm_state["view"])
        self.assertEqual(minimap.mm_state["ts"], 0.0)

    def test_no_range_config_still_publishes_minimap_state(self):
        self.write_cfg()
        minimap.set_config_source(lambda: {})
        minimap._publish_detection(minimap._detect_independent(self.frame))
        info = minimap.mm_info()
        self.assertTrue(info["ok"])
        self.assertEqual(info["zone"], [])
        self.assertIsNotNone(info["hud"])

    def test_profile_reset_clears_locator_and_all_published_state(self):
        self.write_cfg()
        minimap._publish_detection(minimap._detect_independent(self.frame))
        self.assertIsNotNone(minimap._runtime["locator"])
        self.assertIsNotNone(minimap.mm_state["hud"])
        minimap.reset_profile_state()
        self.assertIsNone(minimap._runtime["locator"])
        self.assertIsNone(minimap._runtime["key"])
        self.assertIsNone(minimap.mm_state["dot"])
        self.assertIsNone(minimap.mm_state["hud"])
        self.assertIsNone(minimap.mm_state["view"])
        self.assertIsNone(minimap.mm_state["map_id"])

    def test_profile_switch_clears_basic_minimap_even_without_navigation(self):
        from infra import profile_wiring
        from navui import feature

        with patch.object(feature, "available", False), \
             patch.object(minimap, "reset_profile_state") as reset:
            self.assertFalse(profile_wiring._stop_navigation())
        reset.assert_called_once_with()

        with patch.object(feature, "reload_profile") as reload_nav, \
             patch.object(minimap, "reload_profile") as reload_mm:
            profile_wiring._reload_navigation()
        reload_mm.assert_called_once_with()
        reload_nav.assert_called_once_with()


class BasicMinimapRouteTest(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from web.routes import minimap as route

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.profile = Path(self.tmp.name) / "profile"
        self.profile.mkdir()
        self.maproot = Path(self.tmp.name) / "maps"
        self.maproot.mkdir()
        self.frame = cv2.imread(str(ASSETS / "hud_box_river_frame.png"))
        self.assertIsNotNone(self.frame)
        self.patches = [
            patch.object(route.apppaths, "DATA_DIR", self.profile),
            patch.dict(os.environ, {"TIMESAVER_MAPDATA_DIR": str(self.maproot)},
                       clear=False),
            patch.object(route.screen, "grabber",
                         SimpleNamespace(snapshot=lambda: self.frame)),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(minimap.reset_profile_state)
        minimap.reset_profile_state()
        app = FastAPI()
        app.include_router(route.router)
        self.client = TestClient(app)

    def test_basic_map_identification_uses_only_minimap_resources(self):
        route = sys.modules["web.routes.minimap"]
        image = write_basic_map(self.maproot, "001000000")
        frame = np.full((240, 400, 3), 40, np.uint8)
        frame[20:60, 15:95] = image
        match = route._identify_basic_map(frame, [15, 20, 95, 60])
        self.assertIsNotNone(match)
        self.assertEqual(match["map_id"], "001000000")
        self.assertEqual(match["method"], "fingerprint")
        self.assertGreaterEqual(match["score"], 0.6)

    def test_hud_point_detection_and_basic_setup_routes(self):
        response = self.client.post("/api/mm/detect_hud_box", json={
            "point": [120, 110], "frame": [self.frame.shape[1], self.frame.shape[0]],
        })
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["box"], [6, 72, 225, 143])

        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["hud_box_manual"], [6, 72, 225, 143])
        self.assertEqual(cfg["hud_seed_point"], [120, 110])

        setup = self.client.get("/api/mm/setup").json()
        self.assertEqual(setup["mode"], "basic")
        self.assertEqual(setup["cfg"]["hud_box_refined"], [6, 72, 225, 143])

    def test_hud_refresh_is_automatic_for_1366x768(self):
        response = self.client.post("/api/mm/detect_hud_box", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["automatic"])
        self.assertEqual(data["box"], [6, 72, 225, 143])
        self.assertEqual(data["point"], [100, 110])

    def test_hud_refresh_notifies_navigation_without_depending_on_it(self):
        from web.routes import minimap as route

        old_listeners = list(route._hud_box_listeners)
        route._hud_box_listeners[:] = []
        self.addCleanup(lambda: route._hud_box_listeners.__setitem__(
            slice(None), old_listeners))
        calls = []
        route.set_hud_box_listener(
            lambda box, size, map_id=None: calls.append((box, size, map_id)))

        response = self.client.post("/api/mm/detect_hud_box", json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(calls, [([6, 72, 225, 143], [1366, 768], "")])

    def test_known_target_refresh_skips_full_map_identification(self):
        from web.routes import minimap as route

        self.client.post("/api/mm/detect_hud_box", json={})
        cfg = route._load_cfg()
        cfg["map_id"] = "000040001"
        route._save_cfg(cfg)
        with patch.object(route, "_identify_basic_map",
                          side_effect=AssertionError("unexpected full match")):
            response = route._detect_hud_sync(
                {}, identify=False, expected_map_id="000040001",
                skip_if_unchanged=True)
        payload = json.loads(response.body.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["unchanged"])
        self.assertEqual(payload["box"], [6, 72, 225, 143])

    def test_manual_hud_box_and_clear_routes_work_without_navigation(self):
        response = self.client.post("/api/mm/hud_box", json={
            "box": [10, 20, 210, 150],
            "frame": [self.frame.shape[1], self.frame.shape[0]],
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["box"], [10, 20, 210, 150])
        self.assertEqual(response.json()["cfg"]["map_id"], "")

        cleared = self.client.post("/api/mm/hud_box", json={"box": None})
        self.assertEqual(cleared.status_code, 200, cleared.text)
        cfg = json.loads((self.profile / "navdbg.json").read_text(encoding="utf-8"))
        self.assertIsNone(cfg["hud_box_manual"])
        self.assertEqual(cfg["map_id"], "")

    def test_dot_route_returns_full_frame_normalized_coordinates(self):
        minimap._publish_detection({
            "dot": [0.5, 0.5], "px": [200.0, 100.0],
            "hud": [0, 0, 100, 100], "view": [0.1, 0.2, 0.3, 0.4],
            "frame_size": [400, 200], "map_id": "001000000",
            "source": "minimap", "conf": 0.9,
        })
        data = self.client.get("/api/mm/dot").json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["dot"], [0.5, 0.5])
        self.assertEqual(data["view"], [0.1, 0.2, 0.3, 0.4])


if __name__ == "__main__":
    unittest.main()
