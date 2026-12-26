# -*- coding: utf-8 -*-
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from runtime.lie_mouse import HumanMouseController, TargetInterpolator, simulate_mouse_path


class HumanMouseControllerTest(unittest.TestCase):
    def test_same_seed_is_reproducible(self):
        points = [(100 + i * 2, 120 + math.sin(i / 5) * 30) for i in range(90)]
        first = simulate_mouse_path(points, fps=15, seed=42)
        second = simulate_mouse_path(points, fps=15, seed=42)
        self.assertEqual(first, second)

    def test_cursor_has_reaction_delay_before_chasing(self):
        model = HumanMouseController(100, 100, 750, 500, seed=7, settings={"reaction_delay": (0.12, 0.12), "noise_sigma": 0})
        self.assertTrue(math.isclose(model.x, 100.0) and math.isclose(model.y, 100.0))
        model.step(200, 100)
        model.step(200, 100)
        self.assertLess(math.dist((model.x, model.y), (100, 100)), 0.1)
        for _ in range(120):
            model.step(200, 100)
        self.assertLess(math.dist((model.x, model.y), (200, 100)), 4.0)

    def test_initial_target_is_chased_on_first_tick(self):
        model = HumanMouseController(
            100, 100, 750, 500, seed=7,
            settings={"reaction_delay": (0.12, 0.12), "noise_sigma": 0},
            initial_target=(200, 100),
        )
        for _ in range(20):
            model.step(200, 100)
        self.assertGreater(model.x, 120.0)
        self.assertLess(abs(model.y - 100.0), 1.0)

    def test_snap_to_resets_delay_and_velocity(self):
        model = HumanMouseController(
            100, 100, 750, 500, seed=7,
            settings={"reaction_delay": (0.12, 0.12), "noise_sigma": 0},
            initial_target=(200, 100),
        )
        for _ in range(20):
            model.step(200, 100)
        self.assertGreater(model.vx, 0.0)

        model.snap_to(500, 400)
        self.assertEqual((model.x, model.y), (500.0, 400.0))
        self.assertEqual((model.vx, model.vy), (0.0, 0.0))
        self.assertEqual(model._last_seen, (500.0, 400.0))
        self.assertTrue(all(point == (500.0, 400.0) for point in model._targets))
        self.assertEqual(model.step(500, 400), (500.0, 400.0))

    def test_position_stays_inside_strict_roi(self):
        points = [(100, 100), (800, 520), (749, 499), (0, 0), (375, 250)] * 30
        path = simulate_mouse_path(points, fps=15, seed=3)
        self.assertTrue(all(0 <= x <= 750 and 0 <= y <= 500 for x, y in path))

    def test_hid_profile_leads_repeated_motion_without_reaction_delay(self):
        lead = HumanMouseController(
            100, 100, 750, 500, hz=60, preset="hid",
            initial_target=(100, 100))
        no_lead = HumanMouseController(
            100, 100, 750, 500, hz=60, preset="hid",
            settings={"predict_s": 0.0}, initial_target=(100, 100))
        for target_x in (120, 140, 160, 180):
            for _ in range(4):
                lead.step(target_x, 100)
                no_lead.step(target_x, 100)
        self.assertGreater(lead.x, no_lead.x)
        self.assertEqual(lead.reaction_delay, 0.0)


class TargetInterpolatorTest(unittest.TestCase):
    def test_spreads_detection_update_until_next_update(self):
        target = TargetInterpolator(0, 0, now=9.8)
        target.update(100, 0, now=10.0)
        self.assertAlmostEqual(target.value(10.0)[0], 0.0)
        self.assertAlmostEqual(target.value(10.06)[0], 30.0)
        self.assertAlmostEqual(target.value(10.2)[0], 100.0)

    def test_next_update_starts_from_current_interpolated_point(self):
        target = TargetInterpolator(0, 0, now=9.8)
        target.update(100, 0, now=10.0)
        current = target.value(10.12)[0]
        target.update(200, 0, now=10.12)
        self.assertAlmostEqual(target.value(10.12)[0], current)
        self.assertAlmostEqual(current, 60.0)


if __name__ == "__main__":
    unittest.main()
