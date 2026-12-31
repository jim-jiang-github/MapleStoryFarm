"""Bark 推送开关、后台队列和配置持久化测试。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TIMESAVER_DATA_DIR",
    tempfile.mkdtemp(prefix="timesaver-push-"),
)
sys.path.insert(0, str(ROOT / "webui"))

from runtime.push_service import BarkPushService  # noqa: E402


class BarkPushServiceTest(unittest.TestCase):
    def test_lie_and_chat_toggles_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            sent = []
            delivered = threading.Event()

            def transport(endpoint, payload, timeout):
                sent.append((endpoint, payload, timeout))
                delivered.set()
                return 200

            service = BarkPushService(
                conf_file=Path(tmp) / "pushconf.json", transport=transport)
            service.configure({
                "bark_key": "device-key-123",
                "push_lie": True,
                "push_chat": False,
            })
            service.start()
            try:
                self.assertTrue(service.notify_lie("自动检测"))
                self.assertTrue(delivered.wait(1.0))
                self.assertFalse(service.notify_chat())
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0][0], "https://api.day.app/push")
                self.assertEqual(sent[0][1]["device_key"], "device-key-123")
                self.assertIn("自动检测", sent[0][1]["body"])

                service.configure({"push_lie": False, "push_chat": True})
                delivered.clear()
                self.assertFalse(service.notify_lie("不应发送"))
                self.assertTrue(service.notify_chat())
                self.assertTrue(delivered.wait(1.0))
                self.assertEqual(sent[-1][1]["title"], "游戏聊天")
            finally:
                service.stop()

            saved = json.loads(
                (Path(tmp) / "pushconf.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, {
                "bark_key": "device-key-123",
                "push_lie": False,
                "push_chat": True,
            })

    def test_invalid_device_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = BarkPushService(
                conf_file=Path(tmp) / "pushconf.json",
                transport=lambda *_args: 200,
            )
            with self.assertRaises(ValueError):
                service.configure({"bark_key": "bad key"})


if __name__ == "__main__":
    unittest.main()
