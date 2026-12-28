# -*- coding: utf-8 -*-
"""好友申请模板与自动同意的安全门禁回归测试。"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="timesaver-friend-request-"))
os.environ.setdefault("TIMESAVER_HEADLESS", "1")
sys.path.insert(0, str(ROOT / "webui"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from runtime import friendrequest, partyinvite  # noqa: E402
from web.routes import friendrequest as friend_routes  # noqa: E402


def _fake_worker(*runs):
    class StopEvent:
        def __init__(self):
            self.values = list(runs)

        def wait(self, timeout=None):
            return self.values.pop(0)

    return SimpleNamespace(stopping=StopEvent())


class FriendRequestTest(unittest.TestCase):
    def setUp(self):
        self._state = dict(friendrequest._state)
        friendrequest._state.update({
            "enabled": True, "last_score": 0.0, "last_box": None,
            "clicks": 0, "last_click": None, "error": "",
        })

    def tearDown(self):
        friendrequest._state.clear()
        friendrequest._state.update(self._state)

    def test_template_matches_and_differs_from_party_invite(self):
        raw = cv2.imread(str(friendrequest.TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(raw)
        self.assertEqual(raw.shape[2], 4)
        self.assertEqual((raw.shape[1], raw.shape[0]), (151, 35))
        # 玩家昵称区域挖空，固定边框、加号、同意/拒绝按钮和“好友申请。”保留
        self.assertEqual(int(raw[8, 80, 3]), 0)
        self.assertEqual(int(raw[25, 80, 3]), 255)
        self.assertEqual(int(raw[9, 141, 3]), 255)

        # 用模板可见像素合成一帧，验证带掩码匹配能找回准确位置
        frame = np.full((400, 800, 3), 40, np.uint8)
        x, y = 120, 90
        visible = raw[:, :, 3] > 0
        frame[y:y + raw.shape[0], x:x + raw.shape[1]][visible] = raw[:, :, :3][visible]
        match = friendrequest.match_friend_request(frame)
        self.assertIsNotNone(match)
        self.assertGreater(match[0], 0.99)
        self.assertEqual((match[1], match[2], match[3], match[4]), (x, y, 151, 35))

        group = cv2.imread(str(partyinvite.TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        self.assertIsNone(friendrequest.match_friend_request(group))

    def test_accept_button_relative_point_is_orange_circle(self):
        raw = cv2.imread(str(friendrequest.TEMPLATE_FILE), cv2.IMREAD_UNCHANGED)
        x, y = (int(round(friendrequest.ACCEPT_REL[0])),
                int(round(friendrequest.ACCEPT_REL[1])))
        roi = raw[y - 3:y + 4, x - 3:x + 4, :3]
        b, g, r = cv2.split(roi)
        orange = ((r > 180) & (g > 60) & (g < 190) & (b < 100)).sum()
        self.assertGreaterEqual(orange, 8)

    def test_loop_respects_bot_off_lie_and_disabled(self):
        match = (0.99, 10, 20, 151, 35, 1.0)
        for label, kwargs in (
            ("bot off", {"_bot_running": False}),
            ("lie on", {"_lie_running": True}),
            ("disabled", {"enabled": False}),
        ):
            with self.subTest(label):
                friendrequest._state["enabled"] = kwargs.get("enabled", True)
                with (
                    patch.object(friendrequest, "_worker", _fake_worker(False, True)),
                    patch.object(friendrequest, "_bot_running",
                                 return_value=kwargs.get("_bot_running", True)),
                    patch.object(friendrequest, "_lie_running",
                                 return_value=kwargs.get("_lie_running", False)),
                    patch.object(friendrequest.screen.grabber, "window_found", True),
                    patch.object(friendrequest.screen.grabber,
                                 "snapshot", return_value=object()),
                    patch.object(friendrequest, "match_friend_request",
                                 return_value=match),
                    patch.object(friendrequest, "_click_accept") as click,
                    patch.object(friendrequest.time, "sleep"),
                ):
                    friendrequest._loop()
                click.assert_not_called()

    def test_status_reports_detecting_only_when_enabled_in_bot(self):
        friendrequest._state["enabled"] = True
        with patch.object(friendrequest, "_bot_running", return_value=True), \
                patch.object(friendrequest, "_lie_running", return_value=False):
            self.assertTrue(friendrequest.status()["detecting"])
        with patch.object(friendrequest, "_bot_running", return_value=False), \
                patch.object(friendrequest, "_lie_running", return_value=False):
            self.assertFalse(friendrequest.status()["detecting"])
        with patch.object(friendrequest, "_bot_running", return_value=True), \
                patch.object(friendrequest, "_lie_running", return_value=True):
            self.assertFalse(friendrequest.status()["detecting"])

    def test_loop_clicks_after_confirm_hits(self):
        match = (0.99, 10, 20, 151, 35, 1.0)
        with (
            patch.object(friendrequest, "_worker", _fake_worker(False, False, False, True)),
            patch.object(friendrequest, "_bot_running", return_value=True),
            patch.object(friendrequest, "_lie_running", return_value=False),
            patch.object(friendrequest.screen.grabber, "window_found", True),
            patch.object(friendrequest.screen.grabber,
                         "snapshot", return_value=object()),
            patch.object(friendrequest, "match_friend_request",
                         return_value=match),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=False),
            patch.object(friendrequest, "_click_accept") as click,
            patch.object(friendrequest.time, "sleep"),
        ):
            friendrequest._loop()
        click.assert_called_once()

    def test_accept_once_uipi_block(self):
        match = (0.99, 10, 20, 151, 35, 1.0)
        with (
            patch.object(friendrequest.screen.grabber,
                         "snapshot", return_value=object()),
            patch.object(friendrequest, "match_friend_request",
                         return_value=match),
            patch.object(partyinvite, "_uipi_would_block_click", return_value=True),
            patch.object(friendrequest, "_click_accept") as click,
        ):
            result = friendrequest.accept_once()
        self.assertFalse(result["ok"])
        self.assertIn("管理员", result["msg"])
        click.assert_not_called()

    def test_routes(self):
        r = asyncio.run(friend_routes.friend_request_set(payload={"enabled": False}))
        self.assertFalse(json.loads(r.body)["enabled"])
        r = asyncio.run(friend_routes.friend_request_set(payload={"enabled": True}))
        self.assertTrue(json.loads(r.body)["enabled"])
        r = asyncio.run(friend_routes.friend_request_status())
        self.assertTrue(json.loads(r.body)["enabled"])


if __name__ == "__main__":
    unittest.main()
