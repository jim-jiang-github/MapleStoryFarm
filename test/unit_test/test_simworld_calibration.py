# -*- coding: utf-8 -*-
"""角色标定参数进入无头模拟器的回归测试。"""
import math
import unittest

from nav.mapdata import MapData
from nav.simworld import SimWorld, sim_reachable


def _flat_map():
    md = MapData.__new__(MapData)
    stair = {
        "id": 1, "x1": 0.0, "y1": 0.0, "x2": 2000.0, "y2": 0.0,
        "prev": 0, "next": 0, "layer": 1,
    }
    md.map_id = 1
    md.footholds = [stair]
    md._by_id = {1: stair}
    md.ropes = []
    md.ladders = []
    md.body_half_w = 0.0
    return md


class SimWorldCalibrationTest(unittest.TestCase):
    def test_from_calibration_uses_the_role_physics(self):
        world = SimWorld.from_calibration(
            _flat_map(),
            {
                "walk_speed": 245.0,
                "jump_gravity": 1000.0,
                "jump_takeoff_vy": 200.0,
                "jump_air_speed": 310.0,
            },
            start=(100.0, 0.0), air_physics=True,
        )

        self.assertEqual(world.walk_speed, 245.0)
        self.assertEqual(world.gravity, 1000.0)
        self.assertEqual(world.takeoff_v0, 200.0)
        self.assertEqual(world.air_speed, 310.0)
        self.assertAlmostEqual(world.hmax, 20.0)

    def test_calibrated_walk_speed_changes_simulated_displacement(self):
        world = SimWorld.from_calibration(
            _flat_map(), {"walk_speed": 250.0},
            start=(100.0, 0.0), air_physics=True,
        )
        world("right", True)
        for _ in range(20):
            world.advance(0.01)
        world("right", False)

        self.assertAlmostEqual(world.feet()[0], 150.0, places=5)

    def test_calibrated_jump_physics_changes_peak_height(self):
        world = SimWorld.from_calibration(
            _flat_map(),
            {"jump_gravity": 1000.0, "jump_takeoff_vy": 200.0},
            start=(100.0, 0.0), air_physics=True,
        )
        world("jump", True)
        world.advance(0.01)
        world("jump", False)
        peak = 0.0
        for _ in range(100):
            world.advance(0.01)
            peak = max(peak, -world.feet()[1])
            if world.mode == "ground":
                break

        # 离散积分每帧比连续解析峰值少约 v*dt/2，允许一帧误差。
        self.assertAlmostEqual(peak, 20.0, delta=1.5)
        self.assertAlmostEqual(world.feet()[1], 0.0, places=5)

    def test_old_calibration_without_takeoff_speed_is_reconstructed(self):
        world = SimWorld.from_calibration(
            _flat_map(),
            {"jump_gravity": 1600.0, "jump_airtime": 0.5},
            start=(100.0, 0.0), air_physics=True,
        )

        self.assertAlmostEqual(world.takeoff_v0, 400.0)
        self.assertAlmostEqual(world.hmax, 50.0)

    def test_custom_reachability_uses_calibrated_parabola(self):
        self.assertTrue(sim_reachable(
            60.0, -20.0, air_speed=300.0, gravity=1000.0, takeoff_v0=200.0))
        self.assertFalse(sim_reachable(
            60.0, -21.0, air_speed=300.0, gravity=1000.0, takeoff_v0=200.0))
        self.assertTrue(math.isfinite(sim_reachable(0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
