# -*- coding: utf-8 -*-
"""走动时连续跳跃：只在挂机移动且没有可攻击目标时按配置间隔点跳。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

TEST_DATA = tempfile.TemporaryDirectory(prefix="timesaver-move-jump-")
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))
from bot import config  # noqa: E402
from bot.brain import Bot  # noqa: E402

JUMP = config.DEFAULTS["jump_key"]
CHAR = [600, 300, 660, 320]
ZONE = [0.0, 0.0, 1.0, 1.0]


class MoveJumpTest(unittest.TestCase):
    def make(self, **cfg_patch):
        calls = []
        b = Bot(get_state=lambda: {}, sender=lambda name, down: calls.append((name, down)))
        b.cfg = config.clamp_cfg({
            "on": True,
            "auto_supplies": False,
            "bot_mode": "area",
            "mm_zone": ZONE,
            "move_jump": True,
            **cfg_patch,
        })
        b._t_jump = 0.0
        return b, calls

    def step(self, b, now, monsters=(), dot=(0.5, 0.5)):
        b.get_state = lambda: {
            "fg": True, "hp": 100.0, "mp": None, "char": CHAR,
            "size": (1280, 720), "monsters": list(monsters),
            "dot": list(dot) if dot is not None else None,
            "view": [0, 0, 1280, 720], "hud": [0, 0, 120, 120],
        }
        b._step(b.cfg, now=now)

    def test_defaults_and_clamp(self):
        self.assertFalse(config.DEFAULTS["move_jump"])
        self.assertEqual(config.DEFAULTS["move_jump_ms"], 900)
        self.assertEqual(config.clamp_cfg({"move_jump_ms": 100})["move_jump_ms"], 400)
        self.assertEqual(config.clamp_cfg({"move_jump_ms": 9999})["move_jump_ms"], 3000)
        self.assertEqual(config.clamp_cfg({"move_jump_ms": "bad"})["move_jump_ms"], 900)
        self.assertTrue(config.clamp_cfg({"move_jump": True})["move_jump"])

    def test_area_walk_jumps_while_direction_stays_held(self):
        b, calls = self.make()
        self.step(b, 1000.0)
        self.assertEqual(calls[0], ("right", True))
        self.assertIn((JUMP, True), calls)
        self.assertIn((JUMP, False), calls)
        self.assertEqual(calls[-1], (JUMP, False))
        self.assertEqual(b._held, 1)
        self.assertIn("边走边跳", b.snapshot()[1]["act"])
        self.assertEqual(b.snapshot()[1]["jmp"], 1)

    def test_interval_gates_repeated_jumps(self):
        b, calls = self.make()
        self.step(b, 1000.0)
        self.assertEqual(calls.count((JUMP, True)), 1)
        self.step(b, 1000.5)
        self.assertEqual(calls.count((JUMP, True)), 1)
        self.step(b, 1000.85)
        self.assertEqual(calls.count((JUMP, True)), 1)
        self.step(b, 1000.95)
        self.assertEqual(calls.count((JUMP, True)), 2)

    def test_custom_jump_key_and_interval(self):
        b, calls = self.make(jump_key="KeyQ", move_jump_ms=500)
        self.step(b, 1000.0)
        self.assertIn(("KeyQ", True), calls)
        calls.clear()
        self.step(b, 1000.3)
        self.assertNotIn(("KeyQ", True), calls)
        self.step(b, 1000.5)
        self.assertIn(("KeyQ", True), calls)

    def test_disabled_does_not_jump(self):
        b, calls = self.make(move_jump=False)
        self.step(b, 1000.0)
        self.assertIn(("right", True), calls)
        self.assertNotIn((JUMP, True), calls)

    def test_monster_in_attack_range_stops_move_jump(self):
        b, calls = self.make()
        mon = [{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}]
        self.step(b, 1000.0, monsters=mon)
        self.assertNotIn((JUMP, True), calls)
        self.step(b, 1000.2, monsters=mon)
        self.assertNotIn((JUMP, True), calls)

    def test_monster_outside_attack_range_chases_with_jump(self):
        b, calls = self.make()
        b.cfg["bot_mode"] = "patrol"   # 旧巡逻分支保留追怪能力，clamp_cfg 会归一到 area
        far = [{"name": "Stump", "box": [1100, 300, 1160, 360], "conf": 0.9}]
        self.step(b, 1000.0, monsters=far, dot=None)
        self.assertIn(("right", True), calls)
        self.assertIn((JUMP, True), calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
