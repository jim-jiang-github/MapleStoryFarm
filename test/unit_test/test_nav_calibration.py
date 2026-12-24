# -*- coding: utf-8 -*-
import math
import unittest

from nav.calibration import (JumpLandingDetector, TrajectoryFitError,
                             analyze_walk_samples, fit_jump_trajectory,
                             summarize_jump_trials)


class CalibrationFitTest(unittest.TestCase):
    def test_vertical_jump_fit_measures_peak_airtime_and_gravity(self):
        y0, vy, gravity = 600.0, 520.0, 1400.0
        samples = []
        for i in range(18):
            t = i * 0.065
            y = y0 - vy * t + 0.5 * gravity * t * t
            samples.append((t, 100.0, y))
        fit = fit_jump_trajectory(samples, y0)
        self.assertAlmostEqual(fit["takeoff_vy_up"], vy, places=1)
        self.assertAlmostEqual(fit["gravity"], gravity, places=1)
        self.assertAlmostEqual(fit["peak_height"], vy * vy / (2 * gravity),
                               places=1)
        self.assertAlmostEqual(fit["airtime"], 2 * vy / gravity, places=2)
        self.assertAlmostEqual(fit["horizontal_dx"], 0.0, places=1)

    def test_diagonal_jump_fit_measures_constant_horizontal_speed(self):
        y0, vy, gravity, vx = 600.0, 455.0, 1400.0, 205.0
        samples = []
        for i in range(16):
            t = i * 0.065
            x = 400.0 + vx * t
            y = y0 - vy * t + 0.5 * gravity * t * t
            samples.append((t, x, y))
        fit = fit_jump_trajectory(samples, y0)
        airtime = 2 * vy / gravity
        self.assertAlmostEqual(fit["horizontal_speed"], vx, places=1)
        self.assertAlmostEqual(fit["horizontal_dx"], vx * airtime, places=1)

    def test_fit_rejects_incomplete_or_clear_false_jump_tracks(self):
        with self.assertRaises(TrajectoryFitError):
            fit_jump_trajectory([(0.0, 0.0, 600.0),
                                 (0.1, 0.0, 598.0),
                                 (0.2, 0.0, 599.0)], 600.0)
        rising_only = [(i * 0.06, 0.0, 600.0 - 30.0 * i + 4.0 * i * i)
                       for i in range(5)]
        with self.assertRaises(TrajectoryFitError):
            fit_jump_trajectory(rising_only, 600.0)

    def test_summary_uses_median_so_one_bad_trial_does_not_win(self):
        trials = [
            {"peak_height": 72.0, "airtime": 0.70, "horizontal_dx": 140.0,
             "horizontal_speed": 200.0, "gravity": 1400.0,
             "takeoff_vy_up": 510.0},
            {"peak_height": 74.0, "airtime": 0.72, "horizontal_dx": 146.0,
             "horizontal_speed": 202.0, "gravity": 1410.0,
             "takeoff_vy_up": 516.0},
            {"peak_height": 76.0, "airtime": 0.74, "horizontal_dx": 150.0,
             "horizontal_speed": 204.0, "gravity": 1420.0,
             "takeoff_vy_up": 522.0},
        ]
        got = summarize_jump_trials(trials)
        self.assertEqual(got["peak_height"], 74.0)
        self.assertEqual(got["airtime"], 0.72)
        self.assertAlmostEqual(got["horizontal_dx"], 145.4)
        self.assertEqual(got["peak_spread"], 4.0)

    def test_summary_uses_observed_apex_and_consistent_gravity(self):
        trials = [
            {"peak_height": 90.0, "observed_peak": 75.0,
             "airtime": 0.55, "horizontal_dx": 1.0,
             "horizontal_speed": 125.0, "gravity": 1.0,
             "takeoff_vy_up": 1.0},
            {"peak_height": 74.0, "observed_peak": 76.0,
             "airtime": 0.57, "horizontal_dx": 1.0,
             "horizontal_speed": 127.0, "gravity": 1.0,
             "takeoff_vy_up": 1.0},
        ]
        got = summarize_jump_trials(trials)
        self.assertEqual(got["peak_height"], 75.5)
        expected_g = 8.0 * 75.5 / (0.56 * 0.56)
        self.assertAlmostEqual(got["gravity"], expected_g, delta=0.5)
        self.assertAlmostEqual(got["horizontal_dx"], 126.0 * 0.56,
                               delta=0.2)

    def test_summary_jointly_fits_multiple_noisy_flights(self):
        gravity, vy, ground = 1820.0, 520.0, 600.0
        airtime = 2.0 * vy / gravity
        trials = []
        for delay, bias in ((0.12, 0.0), (0.18, 0.7), (0.09, -0.5)):
            trajectory = [(delay, 100.0, ground)]
            for step in range(1, 16):
                t = step * 0.04
                y = ground - vy * t + 0.5 * gravity * t * t + bias
                trajectory.append((delay + t, 100.0, y))
            trajectory.append((delay + airtime, 100.0, ground))
            trials.append({
                "peak_height": vy * vy / (2.0 * gravity),
                "observed_peak": vy * vy / (2.0 * gravity),
                "airtime": 0.50,
                "horizontal_speed": 130.0,
                "takeoff_vy_up": 480.0,
                "gravity": 2100.0,
                "from": [100.0, ground],
                "ground_y": ground,
                "trajectory": trajectory,
            })

        got = summarize_jump_trials(trials)

        self.assertAlmostEqual(got["gravity"], gravity, delta=30.0)
        self.assertAlmostEqual(got["takeoff_vy_up"], vy, delta=5.0)
        self.assertAlmostEqual(got["airtime"], airtime, delta=0.01)
        self.assertAlmostEqual(got["horizontal_dx"], 130.0 * airtime,
                               delta=1.5)

    def test_walk_fit_excludes_input_latency_and_measures_coast(self):
        samples = [(i * 0.05, 100.0 + 125.0 * i * 0.05) for i in range(17)]
        # release at 0.80s; 125px/s 逐渐滑行，累计额外 18px
        for j, x in enumerate((202.0, 205.0, 209.0, 213.0, 216.0, 218.0), 1):
            samples.append((0.80 + j * 0.06, x))
        got = analyze_walk_samples(samples, 0.80, coast_end=1.3)
        self.assertAlmostEqual(got["speed"], 125.0, places=1)
        self.assertAlmostEqual(got["coast"], 18.0, places=1)
        self.assertAlmostEqual(got["brake"], 18.0 / 125.0, places=3)


class JumpLandingDetectorTest(unittest.TestCase):
    def test_stationary_frames_never_count_as_landing(self):
        detector = JumpLandingDetector(600.0)
        for i in range(20):
            self.assertFalse(detector.update(i * 0.05, 600.0))
        self.assertFalse(detector.seen_air)

    def test_requires_takeoff_then_sustained_return_to_ground(self):
        detector = JumpLandingDetector(600.0)
        self.assertFalse(detector.update(0.10, 580.0))
        self.assertTrue(detector.seen_air)
        self.assertFalse(detector.update(0.55, 598.0))
        self.assertFalse(detector.update(0.66, 599.0))
        self.assertTrue(detector.update(0.72, 600.0))
        self.assertTrue(detector.update(0.80, 600.0))

    def test_bounce_after_first_contact_resets_settle_window(self):
        detector = JumpLandingDetector(600.0)
        detector.update(0.10, 580.0)
        self.assertFalse(detector.update(0.50, 598.0))
        self.assertFalse(detector.update(0.60, 589.0))
        self.assertFalse(detector.update(0.66, 598.0))
        self.assertTrue(detector.update(0.84, 600.0))

    def test_airborne_judgement_is_scale_safe(self):
        # 只是确认 6px 阈值不会被 1px 定位抖动触发。
        detector = JumpLandingDetector(600.0)
        self.assertFalse(detector.update(0.1, 594.5))
        self.assertFalse(detector.seen_air)
        self.assertFalse(math.isnan(detector.ground_y))


if __name__ == "__main__":
    unittest.main()
