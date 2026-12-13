# -*- coding: utf-8 -*-
"""开始挂机时默认拉起 YOLO 的回归测试。"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MAPLE_DATA_DIR", tempfile.mkdtemp(prefix="maple-auto-yolo-"))
os.environ.setdefault("MAPLE_HEADLESS", "1")
sys.path.insert(0, str(ROOT / "webui"))

from web.routes import bot as bot_routes  # noqa: E402


def body(response):
    return json.loads(response.body.decode("utf-8"))


class BotAutoYoloTest(unittest.TestCase):
    def test_no_ui_switch_for_auto_yolo(self):
        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("autoYoloToggle", html)
        self.assertNotIn("挂机开 YOLO", html)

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


if __name__ == "__main__":
    unittest.main()
