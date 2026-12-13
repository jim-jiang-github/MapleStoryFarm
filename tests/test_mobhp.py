import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webui"))
import numpy as np  # noqa: E402
from vision import mobhp  # noqa: E402


BOX = [78, 55, 139, 120]
BAR_X = 89
BAR_Y = 28
BAR_W = 46


def make_frame(fill=1.0, bar_x=BAR_X, bar_y=BAR_Y):
    img = np.full((200, 300, 3), 180, np.uint8)
    img[bar_y:bar_y + 8, bar_x:bar_x + BAR_W] = (20, 20, 20)
    inner_w = BAR_W - 3
    width = int(round(inner_w * fill))
    if width:
        img[bar_y + 2:bar_y + 6, bar_x + 2:bar_x + 2 + width] = (0, 180, 0)
    return img


class MobHpTests(unittest.TestCase):
    def test_reads_high_and_low_bar(self):
        high = mobhp._find_bar(make_frame(0.9), BOX)
        low = mobhp._find_bar(make_frame(0.1), BOX)
        self.assertIsNotNone(high)
        self.assertIsNotNone(low)
        self.assertGreater(high["pct"], 80)
        self.assertLess(low["pct"], 15)
        self.assertEqual(high["source"], "green")

    def test_reads_bar_farther_above_monster_box(self):
        result = mobhp._find_bar(make_frame(0.8, bar_y=22), BOX)
        self.assertIsNotNone(result)
        self.assertGreater(result["pct"], 70)

    def test_does_not_expand_horizontally(self):
        self.assertIsNone(mobhp._find_bar(make_frame(0.9, bar_x=150), BOX))

    def test_green_effect_connected_to_large_dark_background_is_rejected(self):
        img = np.full((200, 300, 3), 180, np.uint8)
        img[20:55, 78:139] = (20, 20, 20)
        img[40:43, 101:106] = (0, 180, 0)
        self.assertIsNone(mobhp._find_bar(img, BOX))

    def test_dark_rectangle_without_prior_bar_is_not_empty_hp(self):
        self.assertIsNone(mobhp._find_bar(make_frame(0.0), BOX))

    def test_true_empty_bar_can_be_read_after_valid_green_bar(self):
        previous = mobhp._find_bar(make_frame(0.8), BOX)
        empty = mobhp._find_bar(make_frame(0.0), BOX, expected=previous["box"])
        self.assertIsNotNone(empty)
        self.assertEqual(empty["source"], "empty")

    def test_empty_bar_requires_continuous_frames_and_time(self):
        tracker = mobhp.MobHpTracker()
        mob = {"tid": 7, "name": "mob", "box": BOX, "conf": 0.9}
        first, _ = tracker.observe(make_frame(0.9), [mob], now=100.0)
        self.assertEqual(first[7]["hp_state"], "alive")

        second, _ = tracker.observe(make_frame(0.0), [mob], now=100.1)
        self.assertNotEqual(second[7]["hp_state"], "dead")
        self.assertEqual(second[7]["hp_pct"], first[7]["hp_pct"])

        third, _ = tracker.observe(make_frame(0.0), [mob], now=100.2)
        self.assertNotEqual(third[7]["hp_state"], "dead")

        fourth, _ = tracker.observe(make_frame(0.0), [mob], now=100.4)
        self.assertEqual(fourth[7]["hp_state"], "dead")
        self.assertEqual(fourth[7]["hp_pct"], 0.0)

    def test_brief_bar_disappearance_does_not_mark_dead(self):
        tracker = mobhp.MobHpTracker()
        mob = {"tid": 8, "name": "mob", "box": BOX, "conf": 0.9}
        tracker.observe(make_frame(0.08), [mob], now=200.0)
        blank = np.full((200, 300, 3), 180, np.uint8)
        result, _ = tracker.observe(blank, [mob], now=200.2)
        self.assertEqual(result[8]["hp_state"], "low")
        self.assertNotEqual(result[8]["hp_state"], "dead")
        self.assertLess(result[8]["hp_pct"], 10)

    def test_missing_body_keeps_live_target_while_bar_visible(self):
        tracker = mobhp.MobHpTracker()
        mob = {"tid": 9, "name": "mob", "box": BOX, "conf": 0.9}
        tracker.observe(make_frame(0.8), [mob], now=200.0)
        _, ghosts = tracker.observe(make_frame(0.8), [], now=200.1)
        self.assertEqual(len(ghosts), 1)
        self.assertEqual(ghosts[0]["tid"], 9)


if __name__ == "__main__":
    unittest.main()
