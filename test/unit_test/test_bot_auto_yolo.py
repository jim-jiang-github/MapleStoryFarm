# -*- coding: utf-8 -*-
"""启停挂机时同步 YOLO 的回归测试。"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="timesaver-auto-yolo-"))
os.environ.setdefault("TIMESAVER_HEADLESS", "1")
sys.path.insert(0, str(ROOT / "webui"))

from vision import detector  # noqa: E402
from web.routes import bot as bot_routes  # noqa: E402


def body(response):
    return json.loads(response.body.decode("utf-8"))


class BotAutoYoloTest(unittest.TestCase):
    def test_service_start_warms_official_detection_thread(self):
        class FakeWorker:
            def __init__(self):
                self.started = None

            def start(self, target):
                self.started = target

        worker = FakeWorker()
        old_state = dict(detector.det_state)
        old_worker = detector.det_thread
        detector.det_state.update(
            enabled=False,
            startup_warmup=False,
            preloaded=True,
            preload_started=False,
            preload_done=False,
            preload_error="旧错误",
        )
        detector.det_thread = worker
        try:
            with patch.dict(os.environ, {
                "TIMESAVER_HEADLESS": "0",
                "TIMESAVER_NO_ADMIN": "0",
            }):
                detector.start()
            self.assertIs(worker.started, detector.detect_loop)
            self.assertTrue(detector.det_state["startup_warmup"])
            self.assertTrue(detector.det_state["preload_started"])
            self.assertFalse(detector.det_state["preload_done"])
            self.assertFalse(detector.det_state["preloaded"])
            self.assertEqual(detector.det_state["preload_error"], "")
        finally:
            detector.det_state.update(old_state)
            detector.det_thread = old_worker

    def test_startup_status_reports_lie_model_preload(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import status as status_routes

        state = {
            "started": True,
            "done": True,
            "preloaded": True,
            "elapsed_ms": 1234.0,
            "error": "",
        }
        app = FastAPI()
        app.include_router(status_routes.router)
        with patch.object(status_routes.lie, "preload_status", return_value=state):
            payload = TestClient(app).get("/api/startup").json()
        self.assertEqual(payload["lie"], state)

    def test_loading_screen_waits_for_lie_model_preload(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("const lieDone = backend && backend.lie", html)
        self.assertIn("rendererReady && detectorDone && lieDone", html)
        self.assertIn("正在预热测谎模型", html)

    def test_no_ui_switch_for_auto_yolo(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("autoYoloToggle", html)
        self.assertNotIn("挂机开 YOLO", html)

    def test_togo_reset_endpoint_restarts_cycle_from_now(self):
        cfg = {"togo_enabled": True, "togo_interval": 60}
        with patch.object(bot_routes.botrun.game_bot,
                          "reset_togo_time", return_value=cfg) as reset:
            response = asyncio.run(bot_routes.bot_togo_reset())
        reset.assert_called_once_with()
        self.assertTrue(body(response)["ok"])
        self.assertEqual(body(response)["cfg"], cfg)

    def test_toggle_start_calls_ensure(self):
        cfg = {"on": False}
        status = {"act": ""}
        with patch.object(bot_routes.botrun.game_bot, "snapshot", return_value=(cfg, status)), \
             patch.object(bot_routes.botrun.game_bot, "set_on", return_value=True), \
             patch.object(bot_routes.botrun.game_bot, "release_all"), \
             patch.object(bot_routes, "_focus_game_for_bot_start",
                          new=AsyncMock(return_value=(True, ""))), \
             patch.object(bot_routes.detector, "ensure_enabled") as ensure:
            r = asyncio.run(bot_routes.bot_toggle(payload={"on": True}))
        self.assertTrue(body(r)["on"])
        ensure.assert_called_once_with()

    def test_ensure_enabled_uses_worker_owner(self):
        class FakeWorker:
            def __init__(self):
                self.started = None

            def is_alive(self):
                return False

            def start(self, target):
                self.started = target

        fake = FakeWorker()
        old = detector.det_thread
        detector.det_thread = fake
        try:
            detector.det_state["enabled"] = False
            detector.det_state["ready"] = True
            detector._detect_wake.clear()
            detector.ensure_enabled()
            self.assertTrue(detector.det_state["enabled"])
            self.assertTrue(detector._detect_wake.is_set())
            self.assertIs(fake.started, detector.detect_loop)
        finally:
            detector.det_thread = old
            detector._detect_wake.clear()

    def test_bot_set_start_calls_ensure(self):
        prev = {"on": False}
        merged = {"on": True}
        with patch.object(bot_routes.botrun.game_bot, "snapshot", return_value=(dict(prev), {})), \
             patch.object(bot_routes.botrun.game_bot, "update_cfg", return_value=merged), \
             patch.object(bot_routes.botrun.game_bot, "set_on", return_value=True), \
             patch.object(bot_routes, "_focus_game_for_bot_start",
                          new=AsyncMock(return_value=(True, ""))), \
             patch.object(bot_routes.detector, "ensure_enabled") as ensure:
            r = asyncio.run(bot_routes.bot_set(payload={"on": True}))
        self.assertEqual(body(r)["cfg"]["on"], True)
        ensure.assert_called_once_with()

    def test_toggle_stop_disables_detector(self):
        cfg = {"on": True}
        status = {"act": "walking"}
        with patch.object(bot_routes.botrun.game_bot, "snapshot", return_value=(cfg, status)), \
             patch.object(bot_routes.botrun.game_bot, "set_on", return_value=False), \
             patch.object(bot_routes.botrun.game_bot, "release_all"), \
             patch.object(bot_routes.detector, "disable") as disable:
            r = asyncio.run(bot_routes.bot_toggle(payload={"on": False}))
        self.assertFalse(body(r)["on"])
        disable.assert_called_once_with()

    def test_bot_set_stop_disables_detector(self):
        prev = {"on": True, "pick_detect": True}
        merged = {"on": False, "pick_detect": True}
        with patch.object(bot_routes.botrun.game_bot, "snapshot", return_value=(dict(prev), {})), \
             patch.object(bot_routes.botrun.game_bot, "update_cfg", return_value=merged), \
             patch.object(bot_routes.botrun.game_bot, "set_on", return_value=False), \
             patch.object(bot_routes.detector, "set_detect_drop"), \
             patch.object(bot_routes.detector, "ensure_enabled") as ensure, \
             patch.object(bot_routes.detector, "disable") as disable:
            r = asyncio.run(bot_routes.bot_set(payload={"on": False}))
        self.assertFalse(body(r)["cfg"]["on"])
        ensure.assert_not_called()
        disable.assert_called_once_with()

    def test_disable_clears_stale_detection_state(self):
        keys = (
            "enabled", "loading", "annotated", "base", "counts", "vis", "raw",
            "lock", "lock_box",
            "lock_ts", "shown", "drops", "drop_shown",
        )
        saved = {key: detector.det_state[key] for key in keys}
        try:
            detector.det_state.update({
                "enabled": True,
                "loading": True,
                "annotated": object(),
                "base": object(),
                "counts": {"mob": 2},
                "vis": [{"name": "mob"}],
                "raw": [{"name": "mob"}],
                "lock": {"tid": 1},
                "lock_box": [0, 0, 10, 10],
                "lock_ts": 123.0,
                "shown": {"1": {}},
                "drops": [{"name": "meso"}],
                "drop_shown": {"2": {}},
            })
            with patch.object(detector.tracker, "reset") as reset_tracks, \
                 patch.object(detector.drop_tracker, "reset") as reset_drops:
                detector._detect_wake.set()
                detector.disable()
            self.assertFalse(detector.det_state["enabled"])
            self.assertFalse(detector._detect_wake.is_set())
            self.assertFalse(detector.det_state["loading"])
            self.assertIsNone(detector.det_state["annotated"])
            self.assertIsNone(detector.det_state["base"])
            self.assertEqual(detector.det_state["counts"], {})
            self.assertEqual(detector.det_state["vis"], [])
            self.assertEqual(detector.det_state["raw"], [])
            self.assertIsNone(detector.det_state["lock"])
            self.assertIsNone(detector.det_state["lock_box"])
            self.assertEqual(detector.det_state["lock_ts"], 0.0)
            self.assertEqual(detector.det_state["shown"], {})
            self.assertEqual(detector.det_state["drops"], [])
            self.assertEqual(detector.det_state["drop_shown"], {})
            reset_tracks.assert_called_once_with()
            reset_drops.assert_called_once_with()
        finally:
            detector.det_state.update(saved)


if __name__ == "__main__":
    unittest.main()
