# -*- coding: utf-8 -*-
"""手机快捷按钮配置与发送接口回归测试。"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TIMESAVER_DATA_DIR", tempfile.mkdtemp(prefix="timesaver-mobile-key-"))
os.environ.setdefault("TIMESAVER_HEADLESS", "1")
sys.path.insert(0, str(ROOT / "webui"))

from bot import config  # noqa: E402
from web.routes import bot as bot_routes  # noqa: E402


def body(response):
    return json.loads(response.body.decode("utf-8"))


class MobileKeyConfigTest(unittest.TestCase):
    def test_defaults_and_template_include_mobile_key(self):
        self.assertEqual(config.DEFAULTS["mobile_key"], "")
        self.assertEqual(config.DEFAULTS["mobile_key_label"], "快捷")
        self.assertEqual(config.DEFAULTS["custom_keys"], [])
        template = json.loads(
            (ROOT / "webui" / "defaults" / "botconf.json").read_text(encoding="utf-8")
        )
        self.assertEqual(template["mobile_key"], "")
        self.assertEqual(template["mobile_key_label"], "快捷")
        self.assertEqual(template["custom_keys"], [])

    def test_clamp_mobile_key_and_label(self):
        cfg = config.clamp_cfg({"mobile_key": "KeyQ", "mobile_key_label": "  技能  "})
        self.assertEqual(cfg["mobile_key"], "KeyQ")
        self.assertEqual(cfg["mobile_key_label"], "技能")
        self.assertEqual(config.clamp_cfg({"mobile_key": "NotAKey"})["mobile_key"], "")
        self.assertEqual(
            config.clamp_cfg({"mobile_key": "KeyQ"})["custom_keys"],
            [{"name": "", "key": "KeyQ", "action": "send_once"}],
        )
        self.assertEqual(
            config.clamp_cfg({"mobile_key_label": "   "})["mobile_key_label"], "快捷")
        self.assertEqual(
            config.clamp_cfg({"mobile_key_label": "123456789012345"})["mobile_key_label"],
            "123456789012",
        )

    def test_clamp_custom_keys_keeps_valid_entries(self):
        cfg = config.clamp_cfg({
            "custom_keys": [
                {"name": "  回城键  ", "key": "KeyQ", "action": "send_once"},
                {"key": "NotAKey", "action": "unknown"},
                "bad-entry",
            ]
        })
        self.assertEqual(cfg["custom_keys"], [
            {"name": "回城键", "key": "KeyQ", "action": "send_once"},
            {"name": "", "key": "", "action": "send_once"},
        ])


class MobileKeyRouteTest(unittest.TestCase):
    def _run(self, cfg, *, foreground=True, pulse_result=(True, "hid"), err=""):
        sender = Mock()
        sender.pulse.return_value = pulse_result
        sender.err = err
        with (
            patch.object(bot_routes.botrun.game_bot, "snapshot",
                         return_value=(dict(cfg), {})),
            patch.object(bot_routes.botrun.game_bot, "input_info",
                         return_value={"now": "CH9329F COM5", "route": "hid"}),
            patch.object(bot_routes.botrun.game_bot, "sender", sender),
            patch.object(bot_routes.botrun, "_game_foreground",
                         return_value=foreground),
        ):
            response = asyncio.run(bot_routes.bot_mobile_key())
        return response, sender

    def test_sends_configured_key_through_current_sender(self):
        response, sender = self._run({"mobile_key": "KeyQ"})
        self.assertEqual(response.status_code, 200)
        data = body(response)
        self.assertTrue(data["ok"])
        self.assertEqual(data["key"], "KeyQ")
        self.assertEqual(data["route"], "hid")
        sender.pulse.assert_called_once_with("KeyQ", 80)

    def test_rejects_unset_or_invalid_key(self):
        for cfg in ({"mobile_key": ""}, {"mobile_key": "NotAKey"}):
            response, sender = self._run(cfg)
            self.assertEqual(response.status_code, 400)
            self.assertIn("error", body(response))
            sender.pulse.assert_not_called()

    def test_requires_game_foreground(self):
        response, sender = self._run({"mobile_key": "KeyQ"}, foreground=False)
        self.assertEqual(response.status_code, 409)
        self.assertIn("前台", body(response)["error"])
        sender.pulse.assert_not_called()

    def test_reports_sender_failure(self):
        response, sender = self._run(
            {"mobile_key": "KeyQ"},
            pulse_result=(False, "hid"),
            err="CH9329 不可用",
        )
        self.assertEqual(response.status_code, 502)
        self.assertIn("CH9329", body(response)["error"])
        sender.pulse.assert_called_once_with("KeyQ", 80)

    def _run_custom(self, cfg, payload, *, foreground=True, pulse_result=(True, "hid")):
        sender = Mock()
        sender.pulse.return_value = pulse_result
        sender.err = ""
        with (
            patch.object(bot_routes.botrun.game_bot, "snapshot",
                         return_value=(dict(cfg), {})),
            patch.object(bot_routes.botrun.game_bot, "input_info",
                         return_value={"now": "CH9329F COM5", "route": "hid"}),
            patch.object(bot_routes.botrun.game_bot, "sender", sender),
            patch.object(bot_routes.botrun, "_game_foreground",
                         return_value=foreground),
        ):
            response = asyncio.run(bot_routes.bot_custom_key(payload))
        return response, sender

    def test_custom_key_executes_selected_entry(self):
        cfg = {"custom_keys": [
            {"key": "KeyQ", "action": "send_once"},
            {"key": "KeyE", "action": "send_once"},
        ]}
        response, sender = self._run_custom(cfg, {"index": 1})
        self.assertEqual(response.status_code, 200)
        data = body(response)
        self.assertEqual(data["index"], 1)
        self.assertEqual(data["key"], "KeyE")
        sender.pulse.assert_called_once_with("KeyE", 80)

    def test_custom_key_rejects_invalid_entry_or_action(self):
        cases = [
            ({"custom_keys": [{"key": "", "action": "send_once"}]}, {"index": 0}, 400),
            ({"custom_keys": [{"key": "KeyQ", "action": "unknown"}]}, {"index": 0}, 400),
            ({"custom_keys": []}, {"index": 0}, 404),
            ({"custom_keys": []}, {}, 400),
        ]
        for cfg, payload, status in cases:
            response, sender = self._run_custom(cfg, payload)
            self.assertEqual(response.status_code, status)
            sender.pulse.assert_not_called()

    def test_custom_key_requires_game_foreground(self):
        cfg = {"custom_keys": [{"key": "KeyQ", "action": "send_once"}]}
        response, sender = self._run_custom(cfg, {"index": 0}, foreground=False)
        self.assertEqual(response.status_code, 409)
        self.assertIn("前台", body(response)["error"])
        sender.pulse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
