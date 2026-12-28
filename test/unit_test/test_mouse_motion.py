# -*- coding: utf-8 -*-
"""拟人鼠标轨迹测试（纯计算，不发送真实输入）。"""
import math
import random
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from inputs.mouse_motion import plan_human_move  # noqa: E402


class HumanMouseMotionTest(unittest.TestCase):
    def test_long_move_is_curved_and_does_not_jump_to_target(self):
        start, target = (120, 140), (760, 480)
        samples = plan_human_move(
            start, target, rng=random.Random(7), bounds=(0, 0, 1920, 1080))
        points = [(sample.x, sample.y) for sample in samples]

        self.assertGreater(len(points), 20)
        self.assertLess(math.dist(start, points[0]), 8.0)
        self.assertEqual(points[-1], target)
        self.assertNotEqual(points[-2], target)

        dx, dy = target[0] - start[0], target[1] - start[1]
        length = math.hypot(dx, dy)
        deviation = max(
            abs((x - start[0]) * dy - (y - start[1]) * dx) / length
            for x, y in points
        )
        self.assertGreater(deviation, 12.0)
        self.assertLess(max(math.dist(a, b) for a, b in zip(points, points[1:])),
                        80.0)

    def test_move_wiggles_around_target_before_final_landing(self):
        target = (800, 500)
        samples = plan_human_move(
            (200, 200), target, rng=random.Random(11),
            bounds=(0, 0, 1920, 1080))
        points = [(sample.x, sample.y) for sample in samples]

        self.assertEqual(points[-1], target)
        tail = points[-5:-1]
        self.assertTrue(all(math.dist(point, target) > 0.3 for point in tail))
        self.assertGreater(len({round(math.atan2(y - target[1],
                                                  x - target[0]), 1)
                                for x, y in tail}), 1)

    def test_random_seeds_generate_different_paths(self):
        kwargs = dict(bounds=(0, 0, 1920, 1080))
        first = plan_human_move((100, 100), (800, 500),
                                rng=random.Random(1), **kwargs)
        second = plan_human_move((100, 100), (800, 500),
                                 rng=random.Random(2), **kwargs)
        self.assertNotEqual([(p.x, p.y) for p in first],
                            [(p.x, p.y) for p in second])

    def test_all_samples_stay_inside_monitor_and_have_positive_delays(self):
        bounds = (0, 0, 1920, 1080)
        samples = plan_human_move((1910, 1070), (1918, 1),
                                  rng=random.Random(5), bounds=bounds)
        self.assertTrue(all(0 <= p.x < 1920 and 0 <= p.y < 1080
                            for p in samples))
        self.assertTrue(all(p.delay_s > 0 for p in samples))
        self.assertEqual((samples[-1].x, samples[-1].y), (1918, 1))

    def test_zero_distance_move_still_has_a_small_wiggle(self):
        target = (400, 300)
        samples = plan_human_move(target, target, rng=random.Random(4),
                                  bounds=(0, 0, 1920, 1080))
        self.assertGreater(len(samples), 5)
        self.assertTrue(any(math.dist((p.x, p.y), target) > 0.5
                            for p in samples[:-1]))
        self.assertEqual((samples[-1].x, samples[-1].y), target)


if __name__ == "__main__":
    unittest.main()
