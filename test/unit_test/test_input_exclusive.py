# -*- coding: utf-8 -*-
"""全局输入出口的自动解锁独占测试。

挂机、Buff、补给、测谎等自动来源共用同一个 Sender。自动解锁持有独占期间，
非强制按下和鼠标操作必须被拦住，松开操作仍要放行。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from inputs import sender as sender_module  # noqa: E402
from inputs.sender import Sender  # noqa: E402


class InputExclusiveTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.sender = Sender("soft", defer_start=True)
        self.patches = [
            patch.object(
                sender_module.sendinput, "send_key",
                side_effect=lambda name, down: (
                    self.calls.append(("key", name, down)) or 1)),
            patch.object(
                sender_module.sendinput, "send_keys",
                side_effect=lambda names, down: (
                    self.calls.append(("keys", tuple(names), down))
                    or len(names))),
            patch.object(
                sender_module.sendinput, "move_mouse_abs",
                side_effect=lambda x, y: (
                    self.calls.append(("move", x, y)) or 1)),
            patch.object(
                sender_module.sendinput, "send_mouse_button",
                side_effect=lambda down: (
                    self.calls.append(("mouse", down)) or 1)),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

    def test_exclusive_blocks_other_automation_and_allows_password_sender(self):
        self.assertTrue(self.sender.begin_exclusive("autounlock"))
        self.assertFalse(self.sender.begin_exclusive("other"))

        self.assertEqual(self.sender("KeyA", True), (False, "soft"))
        self.assertEqual(
            self.sender.set_keys(("KeyA", "KeyB"), True), (False, "soft"))
        self.assertEqual(self.sender.pulse("KeyC", 5), (False, "soft"))
        self.assertIn("正在解锁屏幕", self.sender.err)
        self.assertEqual(self.calls, [])

        self.assertEqual(
            self.sender("KeyA", True, force=True), (True, "soft"))
        self.assertEqual(
            self.sender.set_keys(("KeyA", "KeyB"), True, force=True),
            (True, "soft"))
        self.assertEqual(
            self.sender.pulse("KeyC", 5, force=True), (True, "soft"))
        self.assertEqual(
            self.sender("KeyA", False), (True, "soft"))

        with self.assertRaises(RuntimeError):
            self.sender.mouse_move_abs(100, 100, 1920, 1080)
        with self.assertRaises(RuntimeError):
            self.sender.mouse_button(True)
        self.assertEqual(self.sender.mouse_button(False), "soft")

        self.assertFalse(self.sender.end_exclusive("other"))
        self.assertTrue(self.sender.end_exclusive("autounlock"))
        self.assertEqual(self.sender("KeyA", True), (True, "soft"))

    def test_other_input_is_allowed_again_after_release(self):
        self.assertTrue(self.sender.begin_exclusive("autounlock"))
        self.assertEqual(self.sender("KeyB", True), (False, "soft"))
        self.assertTrue(self.sender.end_exclusive("autounlock"))
        self.assertEqual(self.sender("KeyB", True), (True, "soft"))
        self.assertEqual(
            self.calls, [("key", "KeyB", True)])

    def test_chat_owner_sees_chat_error_instead_of_unlock_error(self):
        self.assertTrue(self.sender.begin_exclusive("chat"))
        self.assertEqual(self.sender("KeyA", True), (False, "soft"))
        self.assertEqual(self.sender.err, "自动输入已暂停：正在发送聊天")
        self.assertTrue(self.sender.end_exclusive("chat"))


if __name__ == "__main__":
    unittest.main()

