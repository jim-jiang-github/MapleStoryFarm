# -*- coding: utf-8 -*-
"""开始挂机前的下绳动作：方向键 + 跳跃键必须通过统一 sender 发出。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))
import bot  # noqa: E402

JUMP = bot.DEFAULTS["jump_key"]


class RopeJumpTest(unittest.TestCase):
    def make(self, face=0, jump_key=None):
        calls = []
        b = bot.Bot(get_state=lambda: {}, sender=lambda name, down: calls.append((name, down)))
        b.cfg = dict(bot.DEFAULTS)
        b.cfg["bot_mode"] = "area"  # 只有范围模式需要在启动时下绳
        b.cfg["on"] = False
        if jump_key is not None:
            b.cfg["jump_key"] = jump_key
        b._face = face
        b._ensure_thread = lambda: None
        return b, calls

    def test_left_face_jumps_left(self):
        b, calls = self.make(face=-1)
        b.set_on(True, save=False)
        self.assertEqual(calls, [("left", True), (JUMP, True), (JUMP, False), ("left", False)])

    def test_right_face_jumps_right(self):
        b, calls = self.make(face=1)
        b.set_on(True, save=False)
        self.assertEqual(calls, [("right", True), (JUMP, True), (JUMP, False), ("right", False)])

    def test_unknown_face_defaults_to_right(self):
        b, calls = self.make(face=0)
        b.set_on(True, save=False)
        self.assertEqual(calls[0], ("right", True))
        self.assertEqual(calls[-1], ("right", False))

    def test_jump_key_follows_config(self):
        b, calls = self.make(face=-1, jump_key="KeyQ")
        b.set_on(True, save=False)
        self.assertIn(("KeyQ", True), calls)
        self.assertIn(("KeyQ", False), calls)

    def test_fixed_start_does_not_jump(self):
        b, calls = self.make(face=-1)
        b.cfg["bot_mode"] = "fixed"
        b.set_on(True, save=False)
        self.assertEqual(calls, [])

    def test_stop_does_not_jump(self):
        b, calls = self.make(face=-1)
        b.cfg["on"] = True
        b.set_on(False, save=False)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
