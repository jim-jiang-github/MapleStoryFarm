# -*- coding: utf-8 -*-
"""Dynamic minimap change triggers: name bar signature and black flash."""
from __future__ import annotations

import json
import os
import threading
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets" / "mapid"
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="msfarm-dyn-mm-"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from vision import minimap  # noqa: E402
from infra import paths as apppaths  # noqa: E402
from navui import debugger as navdebug  # noqa: E402


def _frame(lines):
    frame = np.full((768, 1366, 3), (180, 180, 180), dtype=np.uint8)
    x0, y0, x1, y1 = minimap.NAME_BOX_1366
    frame[y0:y1, x0:x1] = (155, 182, 198)
    for idx, line in enumerate(lines):
        cv2.putText(frame, line, (x0 + 6, y0 + 14 + idx * 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
    return frame


class DynamicMinimapChangeTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.clears = []
        self.match = {"ok": True, "map_id": "101030400"}

        def check(frame):
            self.calls.append(frame)
            return self.match

        minimap.set_map_check_callback(check)
        minimap.set_black_clear_callback(lambda: self.clears.append(True))
        apppaths.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (apppaths.DATA_DIR / "navdbg.json").write_text(
            json.dumps({"map_id": "101030400"}), encoding="utf-8")
        minimap.reset_profile_state()
        minimap._change_state["startup_checked"] = True
        self.interval = patch.object(minimap, "MAP_CHECK_MIN_INTERVAL", 0.0)
        self.interval.start()
        self.addCleanup(self.interval.stop)
        self.stride = patch.object(minimap, "MAP_CHECK_FRAME_STRIDE", 1)
        self.stride.start()
        self.addCleanup(self.stride.stop)
        self.settle = patch.object(minimap, "BLACK_SETTLE_SECONDS", 0.0)
        self.settle.start()
        self.addCleanup(self.settle.stop)
        self.addCleanup(minimap.set_map_check_callback, None)
        self.addCleanup(minimap.set_black_clear_callback, None)
        self.addCleanup(minimap.reset_profile_state)
        self.same = _frame(["金银岛", "历史部落东入口"])
        self.changed = _frame(["金银岛", "废弃都市"])

    def test_stable_name_bar_does_not_trigger_recheck(self):
        minimap._check_map_change(self.same)
        for _ in range(5):
            minimap._check_map_change(self.same)
        self.assertEqual(len(self.calls), 0)

    def test_name_bar_change_triggers_once(self):
        minimap._check_map_change(self.same)
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.calls[0], self.changed)
        # 成功后以新名字为基线，继续稳定画面不再重复识别。
        minimap._check_map_change(self.changed)
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 1)

    def test_black_flash_triggers_recheck_after_frame_recovers(self):
        minimap._check_map_change(self.same)
        black = np.zeros((768, 1366, 3), dtype=np.uint8)
        minimap._check_map_change(black)
        minimap._check_map_change(black)
        self.assertEqual(len(self.calls), 0)
        self.assertEqual(len(self.clears), 1)
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.calls[0], self.changed)
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.clears), 1)

    def test_black_frame_clears_published_detection_and_runtime_cache(self):
        cfg = {
            "map_id": "101030400",
            "hud_box_manual": [6, 72, 216, 201],
            "hud_box_refined": [6, 72, 137, 217],
            "hud_box_frame": [1366, 768],
        }
        (apppaths.DATA_DIR / "navdbg.json").write_text(
            json.dumps(cfg), encoding="utf-8")
        minimap._publish_detection({
            "dot": [0.5, 0.5], "px": [100.0, 140.0],
            "hud": [6, 72, 137, 217], "view": [0.1, 0.2, 0.3, 0.4],
            "conf": 0.9, "map_id": "101030400", "source": "minimap",
            "frame_size": [1366, 768],
        })
        self.assertIsNotNone(minimap._profile_runtime_cfg()["map_id"])

        black = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.assertTrue(minimap._check_map_change(black))
        self.assertEqual(len(self.clears), 1)
        self.assertIsNone(minimap.mm_state["dot"])
        self.assertIsNone(minimap.mm_state["px"])
        self.assertIsNone(minimap.mm_state["view"])
        self.assertIsNone(minimap.mm_state["hud"])
        self.assertIsNone(minimap.mm_state["map_id"])
        self.assertEqual(minimap.mm_state["ts"], 0.0)
        self.assertIsNone(minimap._runtime["locator"])
        self.assertIsNone(minimap._runtime["config_cache"])
        self.assertIsNone(minimap._change_state["name_sig"])

        self.assertFalse(minimap._check_map_change(self.changed))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.clears), 1)

    def test_real_name_bars_separate_two_maps(self):
        def with_bar(name):
            frame = np.full((768, 1366, 3), (180, 180, 180), dtype=np.uint8)
            x0, y0, x1, y1 = minimap.NAME_BOX_1366
            crop = cv2.imread(str(ASSETS / name))
            self.assertIsNotNone(crop)
            frame[y0:y1, x0:x1] = crop
            return frame

        first, second = with_bar("name_bar_1.png"), with_bar("name_bar_2.png")
        sig1, sig2 = minimap._name_signature(first), minimap._name_signature(second)
        self.assertGreater(int(np.count_nonzero(sig1 ^ sig2)),
                           minimap.NAME_DIFF_PIXELS)
        self.assertEqual(int(np.count_nonzero(sig1 ^ minimap._name_signature(first))), 0)

    def test_name_check_is_gated_by_frame_stride(self):
        with patch.object(minimap, "MAP_CHECK_FRAME_STRIDE", 20):
            minimap.reset_profile_state()
            minimap._change_state["startup_checked"] = True
            for _ in range(19):
                minimap._check_map_change(self.same)
            self.assertEqual(len(self.calls), 0)
            self.assertIsNone(minimap._change_state["name_sig"])
            # 第 20 帧才采样一次并建立基线。
            minimap._check_map_change(self.same)
            self.assertIsNotNone(minimap._change_state["name_sig"])
            self.assertEqual(len(self.calls), 0)

    def test_startup_forces_first_match_even_with_saved_map_id(self):
        with patch.object(minimap, "MAP_CHECK_FRAME_STRIDE", 20):
            minimap.reset_profile_state()
            for _ in range(19):
                minimap._check_map_change(self.same)
            self.assertEqual(len(self.calls), 0)
            minimap._check_map_change(self.same)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(minimap._change_state["startup_checked"])

    def test_failed_identification_retries_on_next_sampled_frame(self):
        minimap._check_map_change(self.same)
        self.match = None
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(minimap._change_state["retry_pending"])
        self.match = {"ok": True, "map_id": "101030400"}
        minimap._check_map_change(self.changed)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(minimap._change_state["retry_pending"])

    def test_reload_profile_keeps_change_detection_state(self):
        minimap._check_map_change(self.same)
        minimap._check_map_change(self.changed)
        self.match = None
        minimap._check_map_change(self.same)
        self.assertTrue(minimap._change_state["retry_pending"])
        minimap.reload_profile()
        self.assertTrue(minimap._change_state["retry_pending"])
        self.assertIsNotNone(minimap._change_state["name_sig"])

    def test_sync_hud_box_with_known_map_keeps_map_match(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg.cfg = {"map_id": "", "hud_box_manual": [6, 72, 216, 201]}
        dbg.map_id = ""
        dbg.err = "等待重新匹配"
        applied = []

        def apply_map(mid):
            applied.append(mid)
            dbg.map_id = mid
            dbg.cfg["map_id"] = mid
            return True, ""

        with patch.object(navdebug.NavDebugger, "set_map", side_effect=apply_map):
            ok, err = dbg.sync_hud_box([6, 72, 137, 217], [1366, 768],
                                       map_id="101030400")
        self.assertTrue(ok, err)
        self.assertEqual(applied, ["101030400"])
        self.assertEqual(dbg.cfg["map_id"], "101030400")
        self.assertEqual(dbg.cfg["hud_box_manual"], [6, 72, 137, 217])
        self.assertEqual(dbg.err, "等待重新匹配")

    def test_sync_hud_box_without_map_id_still_waits_for_match(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg.cfg = {"map_id": "101030400", "hud_box_manual": [6, 72, 216, 201]}
        dbg.map_id = "101030400"
        dbg.err = ""
        for attr in ("nav", "graph", "ov", "stab", "route", "goal"):
            setattr(dbg, attr, None)
        dbg.steps, dbg.ids, dbg.trail = [], [], []
        dbg.step_i = 0
        dbg._auto_plan_done = False
        dbg.info = {}
        with patch.object(navdebug.NavDebugger, "_halt") as halt:
            ok, err = dbg.sync_hud_box([6, 72, 137, 217], [1366, 768])
        self.assertTrue(ok, err)
        self.assertEqual(dbg.cfg["map_id"], "")
        self.assertEqual(dbg.map_id, "")
        self.assertEqual(dbg.err, "小地图已刷新，等待重新匹配")
        halt.assert_called_once()

    def test_clear_hud_box_clears_nav_match_and_overlay_state(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg._cfg_file = apppaths.DATA_DIR / "navdbg.json"
        dbg.cfg = {
            "map_id": "101030400",
            "hud_box_manual": [6, 72, 216, 201],
            "hud_box_refined": [6, 72, 137, 217],
            "hud_box_frame": [1366, 768],
            "hud_seed_point": [100, 110],
            "hud_seed_frame": [1366, 768],
        }
        dbg.map_id = "101030400"
        dbg.info = {"mini_hud": [6, 72, 137, 217], "mini_ok": True,
                    "mini_dot_px": [80, 120]}
        dbg.log = []
        dbg.pilot = None
        dbg.release = None
        for attr in ("nav", "graph", "ov", "stab", "route", "goal"):
            setattr(dbg, attr, object())
        dbg.steps, dbg.ids, dbg.trail = [1], [2], [3]
        dbg.step_i = 1
        dbg._auto_plan_done = True
        dbg.err = ""
        with patch.object(navdebug, "_save_cfg"):
            ok, err = dbg.clear_hud_box()
        self.assertTrue(ok, err)
        self.assertEqual(dbg.cfg["map_id"], "")
        self.assertIsNone(dbg.cfg["hud_box_manual"])
        self.assertIsNone(dbg.cfg["hud_box_refined"])
        self.assertIsNone(dbg.cfg["hud_box_frame"])
        self.assertIsNone(dbg.cfg["hud_seed_point"])
        self.assertIsNone(dbg.cfg["hud_seed_frame"])
        self.assertFalse(dbg.info["mini_ok"])
        self.assertIsNone(dbg.info["mini_hud"])
        self.assertIsNone(dbg.nav)
        self.assertEqual(dbg.map_id, "")
        self.assertIn("已删除小地图区域", dbg.err)


if __name__ == "__main__":
    unittest.main()
