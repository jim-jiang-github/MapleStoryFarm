# -*- coding: utf-8 -*-
"""Regression tests for evidence-gated trajectory recapture."""
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from runtime.lie_viterbi import StreamViterbiSelector  # noqa: E402


def _det(x, y, conf=0.9):
    return (float(x), float(y), 8.0, 8.0, float(conf), 0, 0.0, 0.0, 0)


class TentativeRecaptureTest(unittest.TestCase):
    PARAMS = {
        "beam": 32,
        "min_conf": 0.005,
        "w_jump": 0.0,
        "wbg": 0.0,
        "tentative_min_hits": 3,
        "tentative_max_misses": 2,
        "tentative_max_age": 10,
        "tentative_gate": 45.0,
        "tentative_sep": 40.0,
        "tentative_clear_conf": 1.1,
        "tentative_weak_support_conf": 0.15,
        "tentative_unsupported_frames": 2,
        "tentative_unsupported_max": 8,
        "tentative_strong_unsupported_frames": 1,
        "tentative_strong_conf_sum": 2.0,
        "tentative_strong_mean_conf": 0.5,
        "tentative_strong_min_bg": 0.0,
        "tentative_min_bg": 0.0,
        "tentative_max_mean_resid": 30.0,
        "tentative_bonus": 10.0,
        "tentative_fast_hits": 0,
        "tentative_reset_commit": True,
    }

    def test_confirmed_distant_track_replaces_lost_main_track(self):
        selector = StreamViterbiSelector(start=(375, 230), params=self.PARAMS)
        for i in range(5):
            selector.update([_det(375 + i * 2, 230)])
        selector.update([_det(600, 100, 0.85)])
        selector.update([_det(602, 101, 0.85)])
        self.assertLess(selector.target[0], 430.0)
        selector.update([_det(604, 102, 0.85)])
        self.assertGreater(selector.target[0], 580.0)

    def test_single_far_false_detection_does_not_take_over(self):
        selector = StreamViterbiSelector(start=(375, 230), params=self.PARAMS)
        for i in range(5):
            selector.update([_det(375 + i * 2, 230)])
        selector.update([_det(600, 100, 0.99)])
        selector.update([])
        selector.update([_det(385, 230)])
        self.assertLess(selector.target[0], 430.0)


if __name__ == "__main__":
    unittest.main()
