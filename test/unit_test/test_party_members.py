# -*- coding: utf-8 -*-
"""右下角队伍面板人数识别与自动组队行显示。"""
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
ASSETS = Path(__file__).resolve().parent / "assets" / "party"
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-party-members-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from runtime import botrun, partyinvite  # noqa: E402
from bot import config as botconfig  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from web.routes import partyinvite as party_route  # noqa: E402


def _image(name):
    image = cv2.imread(str(ASSETS / name))
    if image is None:
        raise AssertionError(f"测试图片不存在: {ASSETS / name}")
    return image


def _fake_worker(*runs):
    values = list(runs)
    return SimpleNamespace(stopping=SimpleNamespace(
        is_set=lambda: values.pop(0) if values else True))


class PartyMembersTest(unittest.TestCase):
    def setUp(self):
        with partyinvite._lock:
            self._state = dict(partyinvite._state)

    def tearDown(self):
        with partyinvite._lock:
            partyinvite._state.clear()
            partyinvite._state.update(self._state)

    def test_three_full_screenshots_count_total_and_active_members(self):
        cases = (
            ("party_members_6.png", 6, 6),
            ("party_members_5.png", 5, 5),
            ("party_members_1.png", 6, 1),
        )
        for name, total, active in cases:
            with self.subTest(name=name):
                counts = partyinvite.party_member_counts(_image(name))
                self.assertEqual(counts, {"total": total, "active": active})

    def test_cropped_panels_count_total_and_active_members(self):
        cases = (
            ("party_members_crop_6.png", 6, 6),
            ("party_members_crop_5.png", 5, 5),
            ("party_members_crop_1of6.png", 6, 1),
            ("party_members_crop_lowhp.png", 6, 6),
        )
        for name, total, active in cases:
            with self.subTest(name=name):
                counts = partyinvite.party_member_counts(_image(name))
                self.assertEqual(counts, {"total": total, "active": active})

    def test_legacy_active_counter_matches_new_result(self):
        frame = _image("party_members_1.png")
        self.assertEqual(partyinvite.count_party_members(frame), 1)

    def test_no_red_bars_means_zero_members(self):
        blank = np.zeros((768, 1366, 3), np.uint8)
        self.assertEqual(partyinvite.party_member_counts(blank),
                         {"total": 0, "active": 0})
        self.assertEqual(partyinvite.party_member_counts(None),
                         {"total": 0, "active": 0})
        for name in ("error.png", "server.png"):
            unrelated = cv2.imread(str(ROOT / "assets" / name))
            self.assertIsNotNone(unrelated)
            self.assertEqual(partyinvite.party_member_counts(unrelated),
                             {"total": 0, "active": 0}, name)

    def test_refresh_members_updates_status(self):
        frame = _image("party_members_5.png")
        with patch.object(partyinvite, "party_member_counts",
                          return_value={"total": 6, "active": 4}):
            partyinvite._refresh_members(frame, 123.0)
        data = partyinvite.status()
        self.assertEqual(data["party_members"], 4)
        self.assertEqual(data["party_member_total"], 6)
        self.assertEqual(data["party_members_at"], 123.0)

    def test_loop_updates_members_when_bot_runs_even_if_auto_join_is_off(self):
        frame = _image("party_members_5.png")
        with partyinvite._lock:
            partyinvite._state["enabled"] = False
            partyinvite._state["party_members"] = 0
            partyinvite._state["party_member_total"] = 0
        with (
            patch.object(partyinvite, "_worker", _fake_worker(False, True)),
            patch.object(partyinvite.screen.grabber, "window_found", True),
            patch.object(partyinvite.screen.grabber, "snapshot", return_value=frame),
            patch.object(partyinvite, "_lie_running", return_value=False),
            patch.object(partyinvite, "_bot_running", return_value=True),
            patch.object(partyinvite, "match_party_invite") as invite_match,
            patch.object(partyinvite.time, "sleep"),
        ):
            partyinvite._loop()

        invite_match.assert_not_called()
        data = partyinvite.status()
        self.assertEqual(data["party_member_total"], 5)
        self.assertEqual(data["party_members"], 5)

    def test_loop_skips_member_detection_when_bot_is_off(self):
        with partyinvite._lock:
            partyinvite._state.update(enabled=True, party_members=0,
                                      party_member_total=0)
        with (
            patch.object(partyinvite, "_worker", _fake_worker(False, True)),
            patch.object(partyinvite.screen.grabber, "window_found", True),
            patch.object(partyinvite.screen.grabber, "snapshot") as snapshot,
            patch.object(partyinvite, "_lie_running", return_value=False),
            patch.object(partyinvite, "_bot_running", return_value=False),
            patch.object(partyinvite.time, "sleep"),
        ):
            partyinvite._loop()
            data = partyinvite.status()

        snapshot.assert_not_called()
        self.assertFalse(data["detecting"])
        self.assertEqual(data["party_member_total"], 0)
        self.assertEqual(data["party_members"], 0)

    def test_status_detecting_requires_enabled_bot_and_no_lie(self):
        with partyinvite._lock:
            partyinvite._state["enabled"] = True
        with patch.object(partyinvite, "_bot_running", return_value=True), \
                patch.object(partyinvite, "_lie_running", return_value=False):
            self.assertTrue(partyinvite.status()["detecting"])
        with patch.object(partyinvite, "_bot_running", return_value=False), \
                patch.object(partyinvite, "_lie_running", return_value=False):
            self.assertFalse(partyinvite.status()["detecting"])
        with patch.object(partyinvite, "_bot_running", return_value=True), \
                patch.object(partyinvite, "_lie_running", return_value=True):
            self.assertFalse(partyinvite.status()["detecting"])

    def test_frontend_has_party_count_display(self):
        html = (ROOT / "webui" / "index.html").read_text("utf-8")
        self.assertIn('id="partyCount"', html)
        self.assertIn("s.party_members", html)
        self.assertIn("s.party_member_total", html)
        self.assertIn("partyCount.textContent", html)
        self.assertIn('id="partyLeaveBelow"', html)
        self.assertIn('id="partyLeaveMinutes"', html)
        self.assertRegex(
            html,
            r'id="partyLeaveMinutes"[^>]*value="2"',
        )
        self.assertIn('min="1"', html)
        self.assertIn("有效人数小于等于", html)
        self.assertIn("分钟自动退队", html)
        self.assertIn('id="partyLeaveTimer"', html)
        self.assertIn("后自动退队", html)
        self.assertIn("s.auto_leave_counting", html)
        self.assertIn("leave_below", html)

    def test_leave_below_defaults_to_two_and_clamps(self):
        self.assertEqual(botconfig.DEFAULTS["party_leave_below"], 2)
        template = json.loads((ROOT / "webui" / "defaults" / "botconf.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(template["party_leave_below"], 2)
        self.assertEqual(botconfig.clamp_cfg({})["party_leave_below"], 2)
        self.assertEqual(partyinvite.DEFAULT_LEAVE_BELOW, 2)
        self.assertEqual(
            botconfig.clamp_cfg({"party_leave_below": 9})["party_leave_below"], 6)
        self.assertEqual(
            botconfig.clamp_cfg({"party_leave_below": -2})["party_leave_below"], 1)

    def test_leave_minutes_defaults_to_two_and_clamps(self):
        self.assertEqual(botconfig.DEFAULTS["party_leave_minutes"], 2)
        template = json.loads((ROOT / "webui" / "defaults" / "botconf.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(template["party_leave_minutes"], 2)
        self.assertEqual(botconfig.clamp_cfg({})["party_leave_minutes"], 2)
        self.assertEqual(partyinvite.DEFAULT_LEAVE_MINUTES, 2)
        self.assertEqual(
            botconfig.clamp_cfg({"party_leave_minutes": 0})["party_leave_minutes"], 1)
        self.assertEqual(
            botconfig.clamp_cfg({"party_leave_minutes": 99})["party_leave_minutes"], 30)

    def test_set_leave_below_validates_and_saves(self):
        with patch.object(botrun.game_bot, "update_cfg") as save:
            data = partyinvite.set_leave_below(4)
        self.assertEqual(data["leave_below"], 4)
        save.assert_called_once_with(
            {"party_leave_below": 4}, source="party-leave")
        for value in (-1, 0, 7, 1.5, "bad", True):
            with self.assertRaises(ValueError, msg=value):
                partyinvite.set_leave_below(value)

    def test_leave_below_round_trips_through_bot_config(self):
        partyinvite.set_leave_below(4)
        self.assertEqual(botconfig.load_cfg()["party_leave_below"], 4)

    def test_set_leave_minutes_validates_and_saves(self):
        with partyinvite._lock:
            partyinvite._state["auto_leave_low_since"] = 100.0
        with patch.object(botrun.game_bot, "update_cfg") as save:
            data = partyinvite.set_leave_minutes(7)
        self.assertEqual(data["leave_minutes"], 7)
        self.assertIsNone(data["auto_leave_low_since"])
        save.assert_called_once_with(
            {"party_leave_minutes": 7}, source="party-leave")
        for value in (-1, 0, 31, 1.5, "bad", True):
            with self.assertRaises(ValueError, msg=value):
                partyinvite.set_leave_minutes(value)

    def test_leave_minutes_round_trips_through_bot_config(self):
        partyinvite.set_leave_minutes(6)
        self.assertEqual(botconfig.load_cfg()["party_leave_minutes"], 6)

    def test_leave_settings_survive_later_bot_config_save(self):
        partyinvite.set_leave_below(4)
        partyinvite.set_leave_minutes(7)
        botrun.game_bot.update_cfg({"hp_pct": 55}, source="test")
        saved = botconfig.load_cfg()
        self.assertEqual(saved["party_leave_below"], 4)
        self.assertEqual(saved["party_leave_minutes"], 7)

    def test_start_loads_saved_leave_below(self):
        started = []
        worker = SimpleNamespace(start=lambda target: started.append(target))
        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "0"}),
            patch.object(partyinvite, "_worker", worker),
            patch.object(partyinvite, "_load_saved_leave_below", return_value=5),
            patch.object(partyinvite, "_load_saved_leave_minutes", return_value=8),
        ):
            partyinvite.start()
        self.assertEqual(partyinvite.status()["leave_below"], 5)
        self.assertEqual(partyinvite.status()["leave_minutes"], 8)
        self.assertEqual(len(started), 1)

    def test_set_endpoint_updates_leave_below(self):
        status = {"enabled": True, "leave_below": 4}
        app = FastAPI()
        app.include_router(party_route.router)
        client = TestClient(app)
        with (
            patch.object(party_route.partyinvite, "set_leave_below", return_value=status) as setter,
            patch.object(party_route.partyinvite, "status", return_value=status),
        ):
            response = client.post("/api/party-invite/set", json={"leave_below": 4})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["leave_below"], 4)
        setter.assert_called_once_with(4)

        with patch.object(party_route.partyinvite, "set_leave_below",
                          side_effect=ValueError("阈值无效")):
            bad = client.post("/api/party-invite/set", json={"leave_below": 9})
        self.assertEqual(bad.status_code, 400)

        minute_status = {"enabled": True, "leave_minutes": 7}
        with (
            patch.object(party_route.partyinvite, "set_leave_minutes",
                         return_value=minute_status) as set_minutes,
            patch.object(party_route.partyinvite, "status", return_value=minute_status),
        ):
            response = client.post("/api/party-invite/set", json={"leave_minutes": 7})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["leave_minutes"], 7)
        set_minutes.assert_called_once_with(7)

    def _run_auto_leave(self, counts, *, bot_on=True, enabled=False,
                        times=None, leave_minutes=3):
        times = list((0.0, 180.0) if times is None else times)
        original_interval = partyinvite.MEMBER_CHECK_INTERVAL_S
        partyinvite.MEMBER_CHECK_INTERVAL_S = 0
        try:
            runs = [False] * len(times) + [True]
            sequenced = isinstance(counts, (list, tuple))
            with (
                patch.object(partyinvite, "_worker", _fake_worker(*runs)),
                patch.object(partyinvite.screen.grabber, "window_found", True),
                patch.object(partyinvite.screen.grabber, "snapshot",
                             return_value=object()),
                patch.object(partyinvite.time, "monotonic", side_effect=times),
                patch.object(partyinvite, "_lie_running", return_value=False),
                patch.object(partyinvite, "_bot_running", return_value=bot_on),
                patch.object(partyinvite, "party_member_counts",
                             side_effect=counts if sequenced else None,
                             return_value=None if sequenced else counts),
                patch.object(partyinvite, "leave_once",
                             return_value={"ok": True, "closed": True}) as leave,
                patch.object(partyinvite.time, "sleep"),
            ):
                with partyinvite._lock:
                    partyinvite._state["enabled"] = enabled
                    partyinvite._state["leave_minutes"] = leave_minutes
                partyinvite._loop()
            return leave
        finally:
            partyinvite.MEMBER_CHECK_INTERVAL_S = original_interval

    def test_auto_leaves_after_three_minutes_below_threshold(self):
        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        leave = self._run_auto_leave({"total": 6, "active": 2})
        leave.assert_called_once_with()
        self.assertEqual(partyinvite._state["auto_leaves"], 1)
        self.assertIsNotNone(partyinvite._state["auto_leave_last"])

    def test_status_exposes_auto_leave_countdown_progress(self):
        now = 1000.0
        with partyinvite._lock:
            partyinvite._state["auto_leave_low_since"] = now - 60.0
        with patch.object(partyinvite.time, "monotonic", return_value=now):
            data = partyinvite.status()
        self.assertTrue(data["auto_leave_counting"])
        self.assertEqual(data["auto_leave_elapsed_s"], 60.0)
        self.assertEqual(data["auto_leave_remaining_s"], 60.0)
        self.assertEqual(data["auto_leave_wait_s"], 120.0)

        with partyinvite._lock:
            partyinvite._state["auto_leave_low_since"] = None
        with patch.object(partyinvite.time, "monotonic",
                          side_effect=AssertionError("无需计时")):
            data = partyinvite.status()
        self.assertFalse(data["auto_leave_counting"])
        self.assertEqual(data["auto_leave_remaining_s"], 120.0)

    def test_auto_leaves_when_active_equals_threshold(self):
        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        leave = self._run_auto_leave({"total": 6, "active": 3})
        leave.assert_called_once_with()

    def test_auto_leave_waits_full_three_minutes(self):
        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        not_yet = self._run_auto_leave(
            {"total": 6, "active": 2}, times=(0.0, 179.9))
        not_yet.assert_not_called()
        self.assertEqual(partyinvite._state["auto_leave_low_since"], 0.0)

        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        reached = self._run_auto_leave(
            {"total": 6, "active": 2}, times=(0.0, 179.9, 180.0))
        reached.assert_called_once_with()

    def test_auto_leave_uses_configured_minutes(self):
        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        not_yet = self._run_auto_leave(
            {"total": 6, "active": 2}, times=(0.0, 59.9), leave_minutes=1)
        not_yet.assert_not_called()
        reached = self._run_auto_leave(
            {"total": 6, "active": 2}, times=(0.0, 60.0), leave_minutes=1)
        reached.assert_called_once_with()

    def test_auto_leave_timer_resets_when_members_recover(self):
        with partyinvite._lock:
            partyinvite._state.update(leave_below=3, auto_leaves=0)
        low = {"total": 6, "active": 2}
        recovered = {"total": 6, "active": 4}
        leave = self._run_auto_leave(
            [low, low, recovered, low, low],
            times=(0.0, 100.0, 200.0, 350.0, 450.0))
        leave.assert_not_called()
        self.assertEqual(partyinvite._state["auto_leaves"], 0)

    def test_auto_leave_respects_threshold_total_and_bot_state(self):
        cases = (
            ({"total": 6, "active": 4}, True, 3),
            ({"total": 6, "active": 2}, True, 1),
            ({"total": 0, "active": 0}, True, 3),
            ({"total": 6, "active": 0}, False, 3),
        )
        for counts, bot_on, threshold in cases:
            with self.subTest(counts=counts, bot_on=bot_on, threshold=threshold):
                with partyinvite._lock:
                    partyinvite._state.update(leave_below=threshold, auto_leaves=0)
                leave = self._run_auto_leave(counts, bot_on=bot_on)
                leave.assert_not_called()
                self.assertEqual(partyinvite._state["auto_leaves"], 0)

    def test_party_panel_matches_six_member_screenshot(self):
        frame = _image("party_panel_6_members.png")
        match = partyinvite.match_party_panel(frame)
        self.assertIsNotNone(match)
        score, x, y, width, height, scale = match
        self.assertGreaterEqual(score, 0.98)
        self.assertEqual((width, height), (306, 383))
        cx = int(round(x + partyinvite.EXIT_REL[0] * scale))
        cy = int(round(y + partyinvite.EXIT_REL[1] * scale))
        hsv = cv2.cvtColor(frame[cy - 6:cy + 6, cx - 18:cx + 18],
                           cv2.COLOR_BGR2HSV)
        self.assertGreater(float(hsv[:, :, 1].mean()), 60)
        self.assertFalse(partyinvite._exit_button_is_grey(frame, match))
        self.assertIsNone(partyinvite.match_party_left_panel(frame))

    def test_panel_and_left_state_stay_distinct_after_masking(self):
        panel = _image("party_panel.png")
        left = _image("party_panel_left.png")
        self.assertIsNotNone(partyinvite.match_party_panel(panel))
        self.assertIsNone(partyinvite.match_party_left_panel(panel))
        self.assertIsNotNone(partyinvite.match_party_left_panel(left))

    def test_old_five_tab_and_new_six_tab_panels_both_match(self):
        old_panel = _image("party_panel.png")
        old_left = _image("party_panel_left.png")
        new_live = _image("party_panel_6_members.png")
        self.assertIsNotNone(partyinvite.match_party_panel(old_panel))
        self.assertIsNotNone(partyinvite.match_party_panel(new_live))
        self.assertIsNotNone(partyinvite.match_party_left_panel(old_left))

        # 新版 6 标签页 + 退出成功后的灰色按钮，同样必须能识别。
        match = partyinvite.match_party_panel(new_live)
        self.assertIsNotNone(match)
        _score, x, y, width, height, _scale = match
        new_panel = new_live[y:y + height, x:x + width]
        combined = old_left.copy()
        combined[18:49, 3:303] = new_panel[18:49, 3:303]
        frame = np.full((768, 1366, 3), 28, np.uint8)
        # 把新版 6 标签栏贴到旧版退出成功图上，验证标签差异被遮罩忽略。
        frame[120:120 + combined.shape[0], 500:500 + combined.shape[1]] = combined
        self.assertIsNotNone(partyinvite.match_party_left_panel(frame))


if __name__ == "__main__":
    unittest.main()
