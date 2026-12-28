# -*- coding: utf-8 -*-
"""死亡自动复活：模板识别、按钮映射、配置和接口测试。

测试只使用截图和替身输入，不操作真实游戏、HID 或用户配置。
"""
import copy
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
ASSETS = Path(__file__).resolve().parent / "assets"
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-revive-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from bot import config as botconfig  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from runtime import revive  # noqa: E402
from web.routes import revive as revive_route  # noqa: E402


def _image(name):
    image = cv2.imread(str(ASSETS / name), cv2.IMREAD_COLOR)
    if image is None:
        raise AssertionError(f"测试图片不存在: {ASSETS / name}")
    return image


def _fake_worker(*runs):
    values = list(runs)
    return SimpleNamespace(stopping=SimpleNamespace(
        is_set=lambda: values.pop(0) if values else True))


class DeathReviveTest(unittest.TestCase):
    def setUp(self):
        self._enabled_patch = patch.object(revive, "ENABLED", True)
        self._enabled_patch.start()
        with revive._lock:
            self._state = copy.deepcopy(revive._state)
        with revive._lock:
            revive._state.clear()
            revive._state.update({
                "mode": revive.DEFAULT_MODE,
                "last_score": 0.0,
                "last_box": None,
                "clicks": 0,
                "last_click": None,
                "dialog_open": False,
                "error": "",
            })

    def tearDown(self):
        self._enabled_patch.stop()
        with revive._lock:
            revive._state.clear()
            revive._state.update(self._state)

    def test_template_matches_death_screenshot(self):
        frame = _image("revive_dialog.png")
        match = revive.match_death_dialog(frame)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.99)
        self.assertLessEqual(abs(x - 542), 1)
        self.assertLessEqual(abs(y - 183), 1)
        self.assertEqual((width, height), (282, 141))
        self.assertEqual(scale, 1.0)

    def test_scaled_dialog_still_matches_on_game_background(self):
        raw = cv2.imread(
            str(ROOT / "assets" / "revive_dialog_template.png"),
            cv2.IMREAD_UNCHANGED,
        )
        base = _image("bars_hp_normal.png")
        for scale in (0.90, 0.95, 1.05, 1.10):
            with self.subTest(scale=scale):
                frame = base.copy()
                tw = int(round(raw.shape[1] * scale))
                th = int(round(raw.shape[0] * scale))
                piece = cv2.resize(
                    raw, (tw, th), interpolation=cv2.INTER_AREA)
                x = 683 - tw // 2
                y = 253 - th // 2
                alpha = piece[:, :, 3:4].astype(np.float32) / 255.0
                target = frame[y:y + th, x:x + tw]
                frame[y:y + th, x:x + tw] = (
                    piece[:, :, :3] * alpha + target * (1.0 - alpha)
                ).astype(np.uint8)
                match = revive.match_death_dialog(frame)
                self.assertIsNotNone(match)
                self.assertGreaterEqual(match[0], 0.98)
                self.assertEqual(match[5], scale)

    def test_other_screens_do_not_match_death_dialog(self):
        for name in (
            "bars_hp_normal.png",
            "party/party_invite.png",
            "party/party_panel.png",
        ):
            with self.subTest(name=name):
                self.assertIsNone(revive.match_death_dialog(_image(name)))
        for name in (
            "error.png",
            "server.png",
            "select_channel.png",
        ):
            frame = cv2.imread(str(ROOT / "assets" / name), cv2.IMREAD_COLOR)
            self.assertIsNotNone(frame)
            with self.subTest(name=name):
                self.assertIsNone(revive.match_death_dialog(frame))
        blank = np.zeros((320, 420, 3), dtype=np.uint8)
        self.assertIsNone(revive.match_death_dialog(blank))

    def test_default_mode_is_cancel_and_config_clamps_invalid_values(self):
        self.assertEqual(botconfig.DEFAULTS["revive_mode"], "town")
        self.assertEqual(botconfig.clamp_cfg({})["revive_mode"], "town")
        self.assertEqual(
            botconfig.clamp_cfg({"revive_mode": "bad"})["revive_mode"],
            "town",
        )
        self.assertEqual(
            botconfig.clamp_cfg({"revive_mode": "here"})["revive_mode"],
            "here",
        )

    def test_configure_persists_selected_mode(self):
        with patch.object(botconfig, "save_cfg") as save:
            data = revive.set_mode("here")
            self.assertEqual(data["mode"], "here")
            self.assertEqual(data["mode_label"], "原地复活")
            self.assertEqual(data["mode_action"], "确定")
            saved = save.call_args.args[0]
            self.assertEqual(saved["revive_mode"], "here")
            old = revive.set_mode("town")
            self.assertEqual(old["mode_action"], "取消")
        with self.assertRaises(ValueError):
            revive.set_mode("bad")

    def test_click_targets_correct_button_center(self):
        frame = _image("revive_dialog.png")
        match = revive.match_death_dialog(frame)
        self.assertIsNotNone(match)
        calls = []

        def fake_click(point, kind, frame_point=None, frame=None, focus=True):
            calls.append((point, kind, frame_point, frame))
            return "hid"

        with (
            patch.object(revive.partyinvite, "_screen_point",
                         side_effect=lambda f, x, y: (int(round(x)), int(round(y)))),
            patch.object(revive.partyinvite, "click_point",
                         side_effect=fake_click),
        ):
            revive._click_revive(frame, match, "here")
            revive._click_revive(frame, match, "town")

        self.assertEqual(len(calls), 2)
        confirm = calls[0]
        cancel = calls[1]
        self.assertEqual(confirm[1], "death-revive-here")
        self.assertEqual(cancel[1], "death-revive-town")
        self.assertLessEqual(abs(confirm[2][0] - 655.26), 1.0)
        self.assertLessEqual(abs(confirm[2][1] - 304.98), 1.0)
        self.assertLessEqual(abs(cancel[2][0] - 711.06), 1.0)
        self.assertLessEqual(abs(cancel[2][1] - 305.05), 1.0)
        self.assertEqual(revive.status()["clicks"], 2)

    def test_worker_clicks_death_dialog_using_selected_mode(self):
        frame = _image("revive_dialog.png")
        revive._state["mode"] = "here"
        calls = []

        def fake_click(point, kind, frame_point=None, frame=None, focus=True):
            calls.append((point, kind, frame_point))
            return "soft"

        original_interval = revive.CHECK_INTERVAL_S
        revive.CHECK_INTERVAL_S = 0.0
        with (
            patch.object(revive, "_worker", _fake_worker(False, False, True)),
            patch.object(revive.screen.grabber, "window_found", True),
            patch.object(revive.screen.grabber, "snapshot", return_value=frame),
            patch.object(revive, "_lie_running", return_value=False),
            patch.object(revive.partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(revive.partyinvite, "_screen_point",
                         side_effect=lambda f, x, y: (int(round(x)), int(round(y)))),
            patch.object(revive.partyinvite, "click_point",
                         side_effect=fake_click),
            patch.object(revive.time, "sleep"),
        ):
            try:
                revive._loop()
            finally:
                revive.CHECK_INTERVAL_S = original_interval

        # 弹窗仍在时可能连续轮询两帧，但冷却期内不能重复点击。
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "death-revive-here")
        data = revive.status()
        self.assertEqual(data["clicks"], 1)
        self.assertTrue(data["dialog_open"])
        self.assertGreaterEqual(data["last_score"], 0.99)

    def test_worker_skips_click_while_lie_detector_runs(self):
        frame = _image("revive_dialog.png")
        with (
            patch.object(revive, "_worker", _fake_worker(False, True)),
            patch.object(revive.screen.grabber, "window_found", True),
            patch.object(revive.screen.grabber, "snapshot", return_value=frame) as snap,
            patch.object(revive, "_lie_running", return_value=True),
            patch.object(revive.partyinvite, "click_point") as click,
            patch.object(revive.time, "sleep"),
        ):
            revive._loop()
        snap.assert_not_called()
        click.assert_not_called()

    def test_worker_blocks_click_when_uipi_will_reject_it(self):
        frame = _image("revive_dialog.png")
        with (
            patch.object(revive, "_worker", _fake_worker(False, True)),
            patch.object(revive.screen.grabber, "window_found", True),
            patch.object(revive.screen.grabber, "snapshot", return_value=frame),
            patch.object(revive, "_lie_running", return_value=False),
            patch.object(revive.partyinvite, "_uipi_would_block_click",
                         return_value=True),
            patch.object(revive.partyinvite, "_uipi_error_message",
                         return_value="UIPI blocked"),
            patch.object(revive.partyinvite, "click_point") as click,
            patch.object(revive.time, "sleep"),
        ):
            revive._loop()
        click.assert_not_called()
        self.assertEqual(revive.status()["error"], "UIPI blocked")

    def test_routes_read_and_save_mode(self):
        app = FastAPI()
        app.include_router(revive_route.router)
        client = TestClient(app)
        with patch.object(botconfig, "save_cfg"):
            got = client.get("/api/revive/status")
            self.assertEqual(got.status_code, 200)
            self.assertEqual(got.json()["mode"], "town")
            saved = client.post("/api/revive/set", json={"mode": "here"})
            self.assertEqual(saved.status_code, 200)
            self.assertTrue(saved.json()["ok"])
            self.assertEqual(saved.json()["mode"], "here")
        bad = client.post("/api/revive/set", json={"mode": "bad"})
        self.assertEqual(bad.status_code, 400)
        missing = client.post("/api/revive/set", json={})
        self.assertEqual(missing.status_code, 400)

    def test_frontend_and_server_wire_up_revive_option(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="reviveMode"', 'value="town" selected', 'value="here"',
            "回城复活（取消）", "原地复活（确定）",
            "/api/revive/status", "/api/revive/set",
        ):
            self.assertIn(token, html)
        import server
        paths = {route.path for route in server.app.routes}
        self.assertIn("/api/revive/status", paths)
        self.assertIn("/api/revive/set", paths)
        names = {name for name, _start, _stop in server.services.resources}
        self.assertIn("revive", names)


class DeathReviveDisabledTest(unittest.TestCase):
    def test_disabled_by_default_and_start_does_not_spawn_worker(self):
        self.assertFalse(revive.ENABLED)
        with patch.object(revive._worker, "start") as start:
            revive.start()
        start.assert_not_called()
        app = FastAPI()
        app.include_router(revive_route.router)
        with patch.object(revive.partyinvite, "input_route",
                          return_value="hid"), TestClient(app) as client:
            self.assertFalse(client.get("/api/revive/status").json()["enabled"])
            result = client.post("/api/revive/set", json={"mode": "here"})
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.json()["ok"])
        self.assertIn("屏蔽", result.json()["msg"])


if __name__ == "__main__":
    unittest.main()
