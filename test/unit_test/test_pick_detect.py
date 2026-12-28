# -*- coding: utf-8 -*-
"""掉落物品检测拾取：默认关闭、靠近才按、掉落不进攻击池的回归测试。"""
import os
import asyncio
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="timesaver-pick-detect-"))
os.environ.setdefault("TIMESAVER_HEADLESS", "1")
sys.path.insert(0, str(ROOT / "webui"))

import bot  # noqa: E402
from bot import config  # noqa: E402
from vision import detector  # noqa: E402
from web.routes import bot as bot_routes  # noqa: E402
from web.routes import detect as detect_routes  # noqa: E402

import numpy as np  # noqa: E402

CHAR = [600, 300, 660, 320]          # 脚底中心 (630, 310)，牌高 20 → 半径 45px
PICK = bot.DEFAULTS["pick_key"]


def make_state(**kw):
    st = {"fg": True, "hp": 100.0, "mp": None, "char": CHAR,
          "size": (1366, 768), "monsters": [], "dot": None,
          "view": None, "hud": None, "detect_on": True, "drops": []}
    st.update(kw)
    return st


class PickDetectTest(unittest.TestCase):
    def test_default_off_and_clamp(self):
        self.assertFalse(config.DEFAULTS["pick_detect"])
        self.assertFalse(config.clamp_cfg({})["pick_detect"])
        self.assertTrue(config.clamp_cfg({"pick_detect": True})["pick_detect"])

    def test_drop_class_names(self):
        for name in ("item", "drop", "loot", "item_Potion", "drop_Red", "loot_Coin",
                     "dropitem", "mob_drop_item"):
            self.assertTrue(detector.is_drop_name(name), name)
        for name in ("mob", "boss", "class_mob", "player", ""):
            self.assertFalse(detector.is_drop_name(name), name)
        self.assertTrue(detector.is_mob_name("mob"))
        self.assertTrue(detector.is_mob_name("boss"))
        self.assertFalse(detector.is_mob_name("item"))

    def test_pick_only_near_drop_when_enabled(self):
        calls = []
        b = bot.Bot(get_state=lambda: make_state(), sender=lambda n, d: calls.append((n, d)))
        b.cfg = dict(config.DEFAULTS)
        b.cfg["on"] = True
        b.cfg["auto_supplies"] = True
        b.cfg["pick_detect"] = True

        far = [{"name": "item", "box": [900, 300, 920, 320], "conf": 0.9}]
        near = [{"name": "item", "box": [660, 300, 680, 320], "conf": 0.9}]
        on_top = [{"name": "item", "box": [615, 295, 645, 325], "conf": 0.9}]

        b.get_state = lambda: make_state(drops=far)
        b._step(b.cfg, now=100.0)
        self.assertNotIn((PICK, True), calls)

        b.get_state = lambda: make_state(drops=near)
        b._step(b.cfg, now=100.0)
        self.assertIn((PICK, True), calls)

        calls.clear()
        b._step(b.cfg, now=100.1)       # 200ms 间隔未到，不重复按
        self.assertNotIn((PICK, True), calls)
        b._step(b.cfg, now=100.3)
        self.assertIn((PICK, True), calls)

        calls.clear()
        b.get_state = lambda: make_state(drops=on_top)
        b._step(b.cfg, now=100.6)
        self.assertIn((PICK, True), calls)

        calls.clear()
        b.get_state = lambda: make_state(drops=near, detect_on=False)
        b._step(b.cfg, now=101.0)
        self.assertNotIn((PICK, True), calls)

        calls.clear()
        b.get_state = lambda: make_state(drops=near, char=None)
        b._step(b.cfg, now=101.0)
        self.assertNotIn((PICK, True), calls)

        calls.clear()
        b.cfg["pick_detect"] = False
        b.get_state = lambda: make_state(detect_on=False)
        b._step(b.cfg, now=101.0)
        self.assertIn((PICK, True), calls)

    def test_drop_boxes_are_not_attackable(self):
        drop_tr = {"name": "item", "box": [600, 300, 620, 320],
                   "conf": 0.9, "misses": 0}
        mob_tr = {"name": "mob", "box": [700, 300, 740, 340],
                  "conf": 0.9, "misses": 0}
        self.assertFalse(detector.attackable_track(drop_tr))
        self.assertTrue(detector.attackable_track(mob_tr))

    def test_set_detect_drop_clears_drops_when_off(self):
        old_drop = detector.det_state["detect_drop"]
        old_drops = detector.det_state["drops"]
        try:
            detector.det_state["drops"] = [{"name": "item"}]
            detector.set_detect_drop(True)
            self.assertTrue(detector.det_state["detect_drop"])
            detector.set_detect_drop(False)
            self.assertFalse(detector.det_state["detect_drop"])
            self.assertEqual(detector.det_state["drops"], [])
        finally:
            detector.det_state["detect_drop"] = old_drop
            detector.det_state["drops"] = old_drops

    def test_bot_state_forwards_drops_only_when_detect_on(self):
        from runtime import botrun

        drops = [{"name": "item", "box": [620, 300, 640, 320], "conf": 0.9}]
        fake_detector = type("D", (), {"det_state": {
            "vis": [{"name": "mob"}], "enabled": True, "drops": drops},
            "det_lock": threading.Lock(),
            "set_detect_drop": lambda on: None})
        fake_charfinder = type("C", (), {
            "char_lock": threading.Lock(),
            "char_state": {"box": CHAR, "ts": 0.0}})
        fake_bars = type("B", (), {
            "bar_lock": threading.Lock(),
            "bar_state": {"values": {}, "valid": {}}})
        fake_minimap = type("M", (), {
            "mm_lock": threading.Lock(),
            "mm_state": {"dot": None, "view": None, "hud": None, "ts": 0.0}})
        fake_grabber = type("G", (), {"client_size": (1366, 768)})()
        with patch.object(botrun, "charfinder", fake_charfinder), \
             patch.object(botrun, "statusbars", fake_bars), \
             patch.object(botrun, "minimap", fake_minimap), \
             patch.object(botrun, "detector", fake_detector), \
             patch.object(botrun, "_game_foreground", return_value=True), \
             patch.object(botrun.game_bot, "snapshot", return_value=({"pick_detect": False}, {})), \
             patch.object(botrun.screen, "grabber", fake_grabber):
            st = botrun._bot_state()
            self.assertTrue(st["detect_on"])
            self.assertEqual(st["drops"], drops)

            fake_detector.det_state["enabled"] = False
            st = botrun._bot_state()
            self.assertFalse(st["detect_on"])
            self.assertEqual(st["drops"], [])

    def test_bot_set_drop_detect_waits_for_bot_to_be_on(self):
        cfg = {"on": False}
        merged = {"on": False, "pick_detect": True}
        with patch.object(bot_routes.botrun.game_bot, "snapshot", return_value=(dict(cfg), {})), \
             patch.object(bot_routes.botrun.game_bot, "update_cfg", return_value=merged), \
             patch.object(bot_routes, "_focus_game_for_bot_start",
                          new=AsyncMock(return_value=(True, ""))), \
             patch.object(bot_routes.detector, "ensure_enabled") as ensure, \
             patch.object(bot_routes.detector, "set_detect_drop"):
            r = asyncio.run(bot_routes.bot_set(payload={"pick_detect": True}))
        self.assertEqual(json.loads(r.body)["cfg"]["pick_detect"], True)
        ensure.assert_not_called()

    def test_detect_drop_route_toggles_and_ensures_detector(self):
        from runtime import botrun

        cfg = {"pick_detect": False}
        with patch.object(botrun.game_bot, "update_cfg",
                          side_effect=lambda d: cfg.update(d) or dict(cfg)), \
             patch.object(botrun.game_bot, "snapshot",
                          side_effect=lambda: (dict(cfg), {})), \
             patch.object(detect_routes.detector, "ensure_enabled") as ensure, \
             patch.object(detect_routes.detector, "set_detect_drop"):
            r = asyncio.run(detect_routes.detect_drop(on=1))
            self.assertTrue(json.loads(r.body)["pick_detect"])
            ensure.assert_called_once_with()
            r = asyncio.run(detect_routes.detect_drop(on=0))
            self.assertFalse(json.loads(r.body)["pick_detect"])

    def test_drop_boxes_do_not_displace_mob_tracks_and_are_drawn(self):
        """同一个位置出现高分 drop 和高分 mob 时，怪物不能消失，掉落也要画框。"""
        class _Boxes:
            def __init__(self, xyxy, conf, cls):
                self.xyxy = SimpleNamespace(tolist=lambda: list(xyxy))
                self.conf = SimpleNamespace(tolist=lambda: list(conf))
                self.cls = SimpleNamespace(tolist=lambda: list(cls))

            def tolist(self):
                return list(self.xyxy)

        class _Result:
            def __init__(self):
                self.names = {0: "mob", 1: "drop"}
                self.boxes = _Boxes(
                    [[100.0, 100.0, 140.0, 140.0],
                     [200.0, 100.0, 240.0, 140.0],
                     [100.0, 100.0, 140.0, 140.0]],
                    [0.90, 0.88, 0.95], [0, 0, 1])

        class _Model:
            def predict(self, img, **kw):
                return [_Result()]

        frames = 0

        class _StopEvent:
            def is_set(self):
                nonlocal frames
                frames += 1
                return frames > 4

        old_state = {k: detector.det_state.get(k) for k in
                     ("enabled", "ready", "loading", "stage", "max_fps", "mask",
                      "show_conf", "show_hits", "shown", "drop_shown", "vis",
                      "drops", "counts", "detect_drop", "only_mob", "annotated",
                      "raw", "lock", "lock_box", "lock_ts", "error", "species",
                      "base", "next_infer", "mode")}
        old_trackers = detector.tracker, detector.drop_tracker
        try:
            detector.tracker = detector.Tracker()
            detector.drop_tracker = detector.Tracker()
            detector.drop_tracker.next_id = 10000
            detector.det_state.update({
                "enabled": True, "ready": True, "loading": False, "stage": "ready",
                "max_fps": 0, "mask": False, "show_conf": 0.5, "show_hits": 1,
                "shown": {}, "drop_shown": {}, "vis": [], "drops": [],
                "counts": {}, "detect_drop": True, "only_mob": True,
                "annotated": None,
            })
            frame = np.full((400, 600, 3), 40, np.uint8)
            with (
                patch.dict(detector.MODES, {"test": {
                    "imgsz": (736, 736), "conf": 0.35, "dir": "fake"}}),
                patch.object(detector, "det_thread", SimpleNamespace(
                    stopping=_StopEvent())),
                patch.object(detector, "_ensure_model", return_value=_Model()),
                patch.object(detector, "resolve_device", return_value="cpu"),
                patch.object(detector.screen.grabber, "window_found", True),
                patch.object(detector.screen.grabber, "snapshot", return_value=frame),
                patch.object(detector.masks, "fixed_mask_rects", return_value=[]),
                patch.object(detector.monster_species, "classify_tracks",
                             return_value={}),
                patch.object(detector.mobhp_tracker, "observe",
                             return_value=({}, [])),
                patch.object(detector, "est_camera_shift", return_value=(0.0, 0.0)),
            ):
                detector.det_state["mode"] = "test"
                detector.detect_loop()

            vis = detector.det_state["vis"]
            drops = detector.det_state["drops"]
            self.assertEqual(len(vis), 2, vis)
            self.assertTrue(all(m["name"] == "mob" for m in vis))
            self.assertEqual(len(drops), 1, drops)
            self.assertEqual(drops[0]["name"], "drop")
            ann = detector.det_state["annotated"]
            orange = ((ann[:, :, 2] == 255) & (ann[:, :, 1] == 165)
                      & (ann[:, :, 0] == 0)).sum()
            self.assertGreater(orange, 0)
        finally:
            detector.det_state.update(old_state)
            detector.tracker, detector.drop_tracker = old_trackers


if __name__ == "__main__":
    unittest.main()
