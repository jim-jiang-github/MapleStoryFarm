# -*- coding: utf-8 -*-
"""材料委托流程的模板定位与点击顺序测试（不发送真实输入）。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="timesaver-quest-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from runtime import quest  # noqa: E402
from web.routes import quest as quest_route  # noqa: E402


def _paste(frame, asset, x, y, scale=1.0):
    image = cv2.imread(str(asset), cv2.IMREAD_COLOR)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    frame[y:y + height, x:x + width] = image
    return width, height


class QuestTemplateTest(unittest.TestCase):
    def test_building_anchor_survives_players_covering_the_npc(self):
        frame = np.full((768, 1366, 3), 110, np.uint8)
        width, height = _paste(frame, quest.BUILDING_FILE, 590, 92)
        # 人物本体被玩家完全盖住；建筑模板在人物上方，匹配仍应成立。
        frame[335:430, 570:690] = (15, 20, 240)
        match = quest.match_vendor_building(frame)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(match[0], quest.BUILDING_THRESHOLD)
        self.assertEqual(match[1:5], (590, 92, width, height))
        self.assertEqual(quest.vendor_click_point(match), (610, 365))

    def test_building_anchor_tracks_camera_scroll_and_scale(self):
        frame = np.full((614, 1093, 3), 110, np.uint8)
        width, height = _paste(frame, quest.BUILDING_FILE, 260, 80, 0.8)
        match = quest.match_vendor_building(frame)
        self.assertIsNotNone(match)
        self.assertAlmostEqual(match[5], 0.8, places=3)
        self.assertEqual(match[1:3], (260, 80))
        self.assertEqual(match[3:5], (width, height))
        self.assertEqual(quest.vendor_click_point(match), (276, 298))

    def test_clear_face_has_priority_over_roof_anchors(self):
        frame = np.full((768, 1366, 3), 110, np.uint8)
        _paste(frame, quest.ROOF_TOP_FILE, 625, 75)
        _paste(frame, quest.FACE_FILE, 599, 377)
        located = quest.locate_vendor(frame)
        self.assertIsNotNone(located)
        kind, match = located
        self.assertEqual(kind, "face")
        self.assertGreaterEqual(match[0], quest.FACE_THRESHOLD)
        self.assertEqual(match[1:5], (599, 377, 35, 35))
        self.assertEqual(quest.vendor_click_point(match, kind), (617, 395))

    def test_blocked_face_falls_back_to_roof_top(self):
        frame = np.full((768, 1366, 3), 110, np.uint8)
        _paste(frame, quest.FACE_FILE, 599, 377)
        # 手形光标或玩家把脸完全盖住，脸部模板应低于阈值，改用屋顶定位。
        frame[377:412, 599:634] = 110
        _paste(frame, quest.ROOF_TOP_FILE, 625, 75)
        located = quest.locate_vendor(frame)
        self.assertIsNotNone(located)
        kind, match = located
        self.assertEqual(kind, "roof_top")
        self.assertEqual(quest.vendor_click_point(match, kind), (610, 365))

    def test_all_roof_and_upper_anchors_map_to_vendor(self):
        cases = (
            ("roof_top", quest.ROOF_TOP_FILE, 625, 75),
            ("upper_anchor", quest.UPPER_ANCHOR_FILE, 905, 43),
            ("roof_eave", quest.ROOF_EAVE_FILE, 555, 205),
            ("building", quest.BUILDING_FILE, 590, 92),
        )
        for kind, path, x, y in cases:
            with self.subTest(kind=kind):
                frame = np.full((768, 1366, 3), 110, np.uint8)
                _paste(frame, path, x, y)
                located = quest.locate_vendor(frame)
                self.assertIsNotNone(located)
                found_kind, match = located
                self.assertEqual(found_kind, kind)
                self.assertEqual(
                    quest.vendor_click_point(match, found_kind), (610, 365))

    def test_upper_anchor_tracks_camera_scale(self):
        frame = np.full((614, 1093, 3), 110, np.uint8)
        _paste(frame, quest.UPPER_ANCHOR_FILE, 724, 34, 0.8)
        located = quest.locate_vendor(frame)
        self.assertIsNotNone(located)
        kind, match = located
        self.assertEqual(kind, "upper_anchor")
        self.assertAlmostEqual(match[5], 0.8, places=3)
        self.assertEqual(quest.vendor_click_point(match, kind), (488, 292))

    def test_dialog_next_and_yes_buttons_resolve_to_centers(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.NEXT_BUTTON_FILE, 869, 408)
        next_match = quest.match_dialog_next(frame)
        self.assertIsNotNone(next_match)
        self.assertEqual(quest.next_click_point(next_match), (894, 420))

        frame[:] = 210
        _paste(frame, quest.YES_BUTTON_FILE, 839, 458)
        yes_match = quest.match_dialog_yes(frame)
        self.assertIsNotNone(yes_match)
        self.assertEqual(quest.yes_click_point(yes_match), (863, 469))

    def test_yes_and_next_templates_do_not_cross_match(self):
        next_frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(next_frame, quest.NEXT_BUTTON_FILE, 869, 408)
        self.assertIsNone(quest.match_dialog_yes(next_frame))

        yes_frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(yes_frame, quest.YES_BUTTON_FILE, 839, 458)
        self.assertIsNone(quest.match_dialog_next(yes_frame))

    def test_dialog_matchers_ignore_the_dialog_body(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        # 即使正文区域碰巧出现同样图案，也只读取固定的按钮小块。
        _paste(frame, quest.NEXT_BUTTON_FILE, 620, 330)
        _paste(frame, quest.YES_BUTTON_FILE, 650, 360)
        _paste(frame, quest.END_BUTTON_FILE, 420, 350)
        self.assertEqual(quest._dialog_button_matches(frame), (None, None, None))

    def test_dialog_visible_preserves_the_matched_button_tuple(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.NEXT_BUTTON_FILE, 869, 408)
        match = quest._dialog_visible(frame)
        self.assertIsInstance(match, tuple)
        self.assertEqual(match[1:5], (869, 408, 50, 24))
        quest._note_match(match)

    def test_dialog_visibility_keeps_waiting_while_next_button_remains(self):
        transition, closed = object(), object()
        next_match = (0.99, 869, 408, 50, 24, 1.0)
        with (
            patch.object(quest, "match_dialog_next",
                         side_effect=lambda frame: (next_match if frame is transition
                                                    else None)),
            patch.object(quest, "match_dialog_yes", return_value=None),
            patch.object(quest, "match_dialog_end", return_value=None),
        ):
            self.assertIs(quest._dialog_visible(transition), next_match)
            self.assertIsNone(quest._dialog_visible(closed))

    def test_wait_until_gone_ignores_closing_frame_with_stale_next_button(self):
        transition, closed = object(), object()
        next_match = (0.99, 869, 408, 50, 24, 1.0)
        quest._stop_event.clear()
        with (
            patch.object(quest.screen.grabber, "snapshot",
                         side_effect=[transition, closed]) as snapshot,
            patch.object(quest.screen.grabber, "stamp", side_effect=[10, 11]),
            patch.object(quest, "_wait_for_new_capture", return_value=True),
            patch.object(quest, "match_dialog_next",
                         side_effect=lambda frame: (next_match if frame is transition
                                                    else None)),
            patch.object(quest, "match_dialog_yes", return_value=None),
            patch.object(quest, "match_dialog_end", return_value=None),
        ):
            self.assertTrue(quest._wait_until_gone(quest._dialog_visible, 2.5))
        self.assertEqual(snapshot.call_count, 2)

    def test_insufficient_items_prefix_matches_warning_text(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.INSUFFICIENT_PREFIX_FILE, 580, 340)
        match = quest.match_insufficient_items(frame)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(match[0], 0.95)

    def test_end_button_anchor_finds_scrollbar_and_maps_visible_row(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.END_BUTTON_FILE, 428, 461)
        # 列表滑块颜色与实测截图一致；放在相对结束按钮 y=-170 的位置。
        frame[461 - 181:461 - 160, 428 + 492:428 + 501] = (153, 102, 34)
        end_match = quest.match_dialog_end(frame)
        self.assertIsNotNone(end_match)
        thumb = quest._thumb_center_rel(frame, end_match)
        self.assertIsNotNone(thumb)
        self.assertAlmostEqual(thumb, -170.0, delta=1.5)
        row_y = quest.item_row_rel_y(16, thumb)
        self.assertGreaterEqual(row_y, quest.SCROLL_VISIBLE_MIN_REL_Y)
        self.assertLessEqual(row_y, quest.SCROLL_VISIBLE_MAX_REL_Y)

    def test_tall_item_list_buttons_are_still_inside_the_button_rois(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.NEXT_BUTTON_FILE, 861, 468)
        _paste(frame, quest.END_BUTTON_FILE, 428, 521)
        next_match = quest.match_dialog_next(frame)
        end_match = quest.match_dialog_end(frame)
        self.assertIsNotNone(next_match)
        self.assertIsNotNone(end_match)
        self.assertEqual(quest.next_click_point(next_match), (886, 480))
        self.assertEqual(quest.end_click_point(end_match), (470, 530))

    def test_short_dialog_blue_pixels_are_not_mistaken_for_item_list(self):
        frame = np.full((768, 1366, 3), 210, np.uint8)
        _paste(frame, quest.NEXT_BUTTON_FILE, 869, 408)
        _paste(frame, quest.END_BUTTON_FILE, 427, 461)
        # 模拟动画过渡时滚动条裁剪区里出现的一小块蓝色。
        frame[180:210, 920:927] = (153, 102, 34)
        end_match = quest.match_dialog_end(frame)
        self.assertIsNotNone(quest._thumb_center_rel(frame, end_match))
        self.assertFalse(quest._is_item_list(frame, end_match))

        frame[:] = 210
        _paste(frame, quest.END_BUTTON_FILE, 428, 521)
        frame[260:290, 920:927] = (153, 102, 34)
        end_match = quest.match_dialog_end(frame)
        self.assertTrue(quest._is_item_list(frame, end_match))

    def test_item_names_are_unique_and_do_not_include_quantity(self):
        self.assertEqual(len(quest.ITEM_NAMES), 25)
        self.assertEqual(len(set(quest.ITEM_NAMES)), 25)
        self.assertEqual(quest.ITEM_NAMES[0], "独角狮硬角")
        self.assertEqual(quest.ITEM_NAMES[16], "白狼之尾")
        self.assertEqual(quest.ITEM_NAMES[-1], "火焰猎犬的项链")
        self.assertTrue(all("100" not in name for name in quest.ITEM_NAMES))

    def test_scroll_mapping_matches_recorded_list_positions(self):
        self.assertAlmostEqual(quest.item_row_rel_y(0, -250.5), -218.0, delta=0.2)
        self.assertAlmostEqual(quest.item_row_rel_y(16, -167.5), -66.0, delta=0.2)
        self.assertAlmostEqual(quest.item_row_rel_y(24, -79.5), -66.0, delta=0.2)
        for index in range(len(quest.ITEM_NAMES)):
            target = quest.target_thumb_rel_y(index)
            row_y = quest.item_row_rel_y(index, target)
            self.assertGreaterEqual(row_y, quest.SCROLL_VISIBLE_MIN_REL_Y)
            self.assertLessEqual(row_y, quest.SCROLL_VISIBLE_MAX_REL_Y)


class QuestFlowTest(unittest.TestCase):
    def setUp(self):
        quest.reset()

    def test_status_lists_sergeant_charlie_as_a_quest_category(self):
        state = quest.status()

        self.assertEqual(state["category"], "sergeant_charlie")
        self.assertEqual(state["category_name"], "查理中士的任务")
        self.assertEqual(state["categories"], [{
            "id": "sergeant_charlie",
            "name": "查理中士的任务",
            "items": list(quest.ITEM_NAMES),
        }])
        self.assertEqual(state["items"], list(quest.ITEM_NAMES))

    def test_run_loops_selected_item_exact_count(self):
        with (
            patch.object(quest, "_bot_running", return_value=False),
            patch.object(quest, "_focus_game"),
            patch.object(quest, "_complete_one") as complete,
            patch.object(quest.partyinvite, "park_cursor") as park,
            patch.object(quest, "_play_done_sound") as done_sound,
        ):
            result = quest.run_once("白狼之尾", 3)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["completed"], 3)
        self.assertEqual(complete.call_count, 3)
        complete.assert_called_with("白狼之尾")
        park.assert_called_once_with()
        done_sound.assert_called_once_with()
        self.assertFalse(result["insufficient"])

    def test_run_accepts_the_explicit_sergeant_charlie_category(self):
        with (
            patch.object(quest, "_bot_running", return_value=False),
            patch.object(quest, "_focus_game"),
            patch.object(quest, "_complete_one") as complete,
            patch.object(quest.partyinvite, "park_cursor"),
            patch.object(quest, "_play_done_sound"),
        ):
            result = quest.run_once(
                "白狼之尾", 1, category="sergeant_charlie")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["category"], "sergeant_charlie")
        self.assertEqual(result["category_name"], "查理中士的任务")
        complete.assert_called_once_with("白狼之尾")

    def test_invalid_item_and_loop_count_are_rejected(self):
        with self.assertRaises(ValueError):
            quest.run_once("不存在的物品", 1)
        with self.assertRaises(ValueError):
            quest.run_once("白狼之尾", 1, category="不存在的大类")
        with self.assertRaises(ValueError):
            quest.run_once("不存在的物品", 1, category="sergeant_charlie")
        with self.assertRaises(ValueError):
            quest.run_once("白狼之尾", 0)
        with self.assertRaises(ValueError):
            quest.run_once("白狼之尾", 1000)

    def test_initial_dialog_chain_reaches_item_list(self):
        idle, next_frame, yes_frame, list_frame = object(), object(), object(), object()
        building = (0.97, 590, 92, 180, 138, 1.0)
        next_match = (0.98, 445, 122, 50, 24, 1.0)
        yes_match = (0.99, 415, 172, 50, 21, 1.0)
        end_match = (0.99, 428, 521, 85, 18, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest.screen.grabber, "snapshot", return_value=idle),
            patch.object(quest, "match_dialog_end",
                         side_effect=lambda frame: end_match if frame is list_frame else None),
            patch.object(quest, "match_dialog_yes",
                         side_effect=lambda frame: yes_match if frame is yes_frame else None),
            patch.object(quest, "match_dialog_next",
                         side_effect=lambda frame: next_match if frame is next_frame else None),
            patch.object(quest, "_frame_with_timeout", side_effect=[
                (idle, ("building", building)),
                (next_frame, next_match),
                (yes_frame, ("yes", yes_match)),
                (list_frame, ("list", end_match)),
            ]),
            patch.object(quest, "_wait_until_gone", return_value=True),
            patch.object(quest, "_thumb_center_rel", return_value=-160.0),
            patch.object(quest, "_click", side_effect=click),
        ):
            frame, match, thumb = quest._ensure_selection_list()

        self.assertIs(frame, list_frame)
        self.assertEqual(match, end_match)
        self.assertEqual(thumb, -160.0)
        self.assertEqual(clicks, [
            ("quest-vendor", (610, 365)),
            ("quest-dialog-next", (470, 134)),
            ("quest-start-yes", (439, 183)),
        ])

    def test_dialog_with_next_and_end_advances_to_yes_instead_of_closing(self):
        dialog_frame, yes_frame, list_frame = object(), object(), object()
        end_match = (0.99, 427, 521, 85, 18, 1.0)
        next_match = (0.99, 445, 122, 50, 24, 1.0)
        yes_match = (0.99, 839, 458, 50, 21, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest.screen.grabber, "snapshot", return_value=dialog_frame),
            patch.object(quest, "match_dialog_end", return_value=end_match),
            patch.object(quest, "match_dialog_next",
                         side_effect=lambda frame: (
                             next_match if frame is dialog_frame else None)),
            patch.object(quest, "match_dialog_yes",
                         side_effect=lambda frame: (
                             yes_match if frame is yes_frame else None)),
            patch.object(quest, "_thumb_center_rel",
                         side_effect=[None, -160.0]),
            patch.object(quest, "_frame_with_timeout", side_effect=[
                (yes_frame, ("yes", yes_match)),
                (list_frame, ("list", end_match)),
            ]),
            patch.object(quest, "_click", side_effect=click),
        ):
            frame, match, thumb = quest._ensure_selection_list()

        self.assertIs(frame, list_frame)
        self.assertEqual(match, end_match)
        self.assertEqual(thumb, -160.0)
        self.assertEqual(clicks, [
            ("quest-dialog-next", (470, 134)),
            ("quest-start-yes", (863, 469)),
        ])

    def test_complete_one_selects_item_confirms_and_ends_dialog(self):
        frame = object()
        end_match = (0.99, 400, 500, 85, 18, 1.0)
        yes_match = (0.99, 415, 172, 50, 21, 1.0)
        success_end = (0.99, 500, 400, 85, 18, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest, "_ensure_selection_list"),
            patch.object(quest, "_scroll_to_item", return_value=(
                frame, end_match, -150.0, -140.0)),
            patch.object(quest, "_click", side_effect=click),
            patch.object(quest, "_frame_with_timeout",
                         return_value=(frame, ("yes", yes_match))),
            patch.object(quest, "_wait_for_success_dialog",
                         return_value=(frame, success_end)),
            patch.object(quest, "_wait_until_gone", return_value=True) as gone,
        ):
            quest._complete_one("白狼之尾")

        self.assertEqual(clicks, [
            ("quest-select-item", (620, 350)),
            ("quest-confirm-exchange", (439, 183)),
            ("quest-dialog-end", (542, 409)),
        ])
        gone.assert_called_once_with(quest._dialog_visible, 2.5)

    def test_complete_one_retries_item_click_before_failing(self):
        frame = object()
        end_match = (0.99, 428, 521, 85, 18, 1.0)
        yes_match = (0.99, 839, 458, 50, 21, 1.0)
        success_end = (0.99, 428, 521, 85, 18, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest, "_ensure_selection_list"),
            patch.object(quest, "_scroll_to_item", return_value=(
                frame, end_match, -92.0, -250.5)),
            patch.object(quest, "_click", side_effect=click),
            patch.object(quest.screen.grabber, "snapshot", return_value=frame),
            patch.object(quest.screen.grabber, "stamp", return_value=10.0),
            patch.object(quest, "_wait_for_new_capture", return_value=True),
            patch.object(quest, "match_dialog_end", return_value=end_match),
            patch.object(quest, "_thumb_center_rel", return_value=-250.5),
            patch.object(quest, "_frame_with_timeout", side_effect=[
                (frame, None), (frame, ("yes", yes_match))]),
            patch.object(quest, "_wait_for_success_dialog",
                         return_value=(frame, success_end)),
            patch.object(quest, "_wait_until_gone", return_value=True),
        ):
            quest._complete_one("小白雪人皮")

        self.assertEqual(clicks, [
            ("quest-select-item", (648, 429)),
            ("quest-select-item", (648, 429)),
            ("quest-confirm-exchange", (863, 469)),
            ("quest-dialog-end", (470, 530)),
        ])

    def test_complete_one_waits_for_confirm_when_list_is_replaced(self):
        list_frame, probe = object(), object()
        end_match = (0.99, 428, 521, 85, 18, 1.0)
        yes_match = (0.99, 839, 458, 50, 21, 1.0)
        success_end = (0.99, 428, 521, 85, 18, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest, "_ensure_selection_list"),
            patch.object(quest, "_scroll_to_item", return_value=(
                list_frame, end_match, -139.6, -133.5)),
            patch.object(quest, "_click", side_effect=click),
            patch.object(quest.screen.grabber, "snapshot", return_value=probe),
            patch.object(quest.screen.grabber, "stamp", return_value=10.0),
            patch.object(quest, "_wait_for_new_capture", return_value=True),
            patch.object(quest, "match_dialog_end", return_value=None),
            patch.object(quest, "_frame_with_timeout", side_effect=[
                (probe, None), (probe, ("yes", yes_match))]) as wait_confirm,
            patch.object(quest, "_wait_for_success_dialog",
                         return_value=(probe, success_end)),
            patch.object(quest, "_wait_until_gone", return_value=True),
        ):
            quest._complete_one("僵尸丢失的白齿")

        self.assertEqual(clicks, [
            ("quest-select-item", (648, 381)),
            ("quest-confirm-exchange", (863, 469)),
            ("quest-dialog-end", (470, 530)),
        ])
        self.assertEqual(wait_confirm.call_args_list, [
            unittest.mock.call(quest._match_confirm_or_insufficient,
                               quest.ITEM_CONFIRM_WAIT_S),
            unittest.mock.call(quest._match_confirm_or_insufficient,
                               quest.ITEM_CONFIRM_EXTRA_WAIT_S),
        ])
        steps = [entry["step"] for entry in quest.status()["trace"]]
        self.assertIn("confirm-wait", steps)
        self.assertNotIn("item-retry", steps)

    def test_complete_one_stops_cleanly_when_items_are_insufficient(self):
        list_frame = object()
        list_end = (0.99, 428, 521, 85, 18, 1.0)
        short_end = (0.99, 427, 461, 85, 18, 1.0)
        warning = (0.99, 580, 340, 84, 17, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest, "_ensure_selection_list"),
            patch.object(quest, "_scroll_to_item", return_value=(
                list_frame, list_end, -139.6, -133.5)),
            patch.object(quest, "_click", side_effect=click),
            patch.object(quest, "_frame_with_timeout",
                         return_value=(list_frame, ("insufficient", warning))),
            patch.object(quest, "match_dialog_end", return_value=short_end),
            patch.object(quest, "_wait_until_gone", return_value=True),
        ):
            with self.assertRaises(quest._QuestInsufficient):
                quest._complete_one("小猎犬的尖牙")

        self.assertEqual(clicks, [
            ("quest-select-item", (648, 381)),
            ("quest-dialog-end", (469, 470)),
        ])

    def test_next_then_yes_stops_when_warning_replaces_confirm_page(self):
        frame = object()
        next_match = (0.99, 869, 408, 50, 24, 1.0)
        warning = (0.99, 580, 340, 84, 17, 1.0)
        short_end = (0.99, 427, 461, 85, 18, 1.0)
        clicks = []

        def click(_frame, point, kind):
            clicks.append((kind, point))
            return "hid"

        with (
            patch.object(quest, "match_insufficient_items", return_value=None),
            patch.object(quest, "_click", side_effect=click),
            patch.object(quest, "_frame_with_timeout",
                         return_value=(frame, ("insufficient", warning))),
            patch.object(quest, "match_dialog_end", return_value=short_end),
            patch.object(quest, "_wait_until_gone", return_value=True),
        ):
            with self.assertRaises(quest._QuestInsufficient):
                quest._click_next_then_yes(frame, next_match)

        self.assertEqual(clicks, [
            ("quest-dialog-next", (894, 420)),
            ("quest-dialog-end", (469, 470)),
        ])

    def test_run_once_ends_gracefully_when_items_run_out(self):
        def run_out(_item):
            with quest._lock:
                quest._state["completed"] = 26
            raise quest._QuestInsufficient()

        with (
            patch.object(quest, "_bot_running", return_value=False),
            patch.object(quest, "_focus_game"),
            patch.object(quest, "_complete_one", side_effect=run_out),
            patch.object(quest.partyinvite, "park_cursor") as park,
            patch.object(quest, "_play_done_sound") as done_sound,
        ):
            result = quest.run_once("小猎犬的尖牙", 60)

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["done"])
        self.assertTrue(result["insufficient"])
        self.assertEqual(result["completed"], 26)
        self.assertEqual(result["error"], "")
        self.assertIn("材料不足", result["step"])
        park.assert_called_once_with()
        done_sound.assert_called_once_with()

    def test_scrollbar_click_moves_target_item_into_view(self):
        frame = object()
        end_match = (0.99, 4, 294, 85, 18, 1.0)
        with (
            patch.object(quest.screen.grabber, "snapshot", return_value=frame),
            patch.object(quest, "match_dialog_end", return_value=end_match),
            patch.object(quest, "_thumb_center_rel",
                         side_effect=[-251.0, -140.0, -140.0]),
            patch.object(quest, "_click", return_value="hid") as click,
        ):
            _frame, _match, row_y, thumb = quest._scroll_to_item(16)
        self.assertAlmostEqual(thumb, -140.0)
        self.assertAlmostEqual(row_y, -110.9, delta=0.2)
        click.assert_called_once()
        self.assertEqual(click.call_args.args[2], "quest-list-scrollbar")
        self.assertFalse(click.call_args.kwargs.get("park", False))

    def test_bot_running_blocks_manual_quest_input(self):
        with patch.object(quest, "_bot_running", return_value=True):
            result = quest.run_once("白狼之尾", 1)
        self.assertFalse(result["ok"])
        self.assertIn("关闭挂机", result["msg"])

    def test_focus_game_uses_the_same_front_logic_as_bot_start(self):
        with patch.object(quest.window, "bring_to_front",
                          return_value=(True, "已前置")) as bring:
            quest._focus_game()
        bring.assert_called_once_with()

    def test_focus_game_reports_the_front_logic_failure_reason(self):
        with patch.object(quest.window, "bring_to_front",
                          return_value=(False, "前置被系统拒绝")):
            with self.assertRaisesRegex(RuntimeError, "前置被系统拒绝"):
                quest._focus_game()

    def test_click_maps_frame_to_screen_without_a_second_snapshot(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        quest._first_move_pending = True
        with (
            patch.object(quest, "_focus_game"),
            patch.object(quest.partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(quest.partyinvite, "_screen_point",
                         return_value=(915, 488)) as convert,
            patch.object(quest.partyinvite, "click_point",
                         return_value="hid") as click,
            patch.object(quest.screen.grabber, "snapshot",
                         side_effect=AssertionError("点击阶段不应重新抓帧")),
        ):
            route = quest._click(frame, (610, 365), "quest-vendor")

        self.assertEqual(route, "hid")
        convert.assert_called_once_with(frame, 610, 365)
        click.assert_called_once_with(
            (915, 488), "quest-vendor", frame_point=(610, 365), frame=frame,
            settle_s=quest.CLICK_SETTLE_S, hold_s=quest.CLICK_HOLD_S,
            park=False, snap_first=True)
        self.assertEqual(quest.status()["click_point"], [915, 488])
        self.assertFalse(quest._first_move_pending)

    def test_click_snaps_directly_when_human_mouse_is_disabled(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        quest._first_move_pending = False
        with quest._lock:
            quest._state["human_mouse"] = False
        with (
            patch.object(quest, "_focus_game"),
            patch.object(quest.partyinvite, "_uipi_would_block_click",
                         return_value=False),
            patch.object(quest.partyinvite, "_screen_point",
                         return_value=(915, 488)),
            patch.object(quest.partyinvite, "click_point",
                         return_value="hid") as click,
        ):
            quest._click(frame, (610, 365), "quest-dialog-next")
        click.assert_called_once_with(
            (915, 488), "quest-dialog-next", frame_point=(610, 365),
            frame=frame, settle_s=quest.CLICK_SETTLE_S,
            hold_s=quest.CLICK_HOLD_S, park=False, snap_first=True)

    def test_run_once_disables_human_mouse_for_all_clicks_and_park(self):
        with (
            patch.object(quest, "_bot_running", return_value=False),
            patch.object(quest, "_focus_game"),
            patch.object(quest, "_complete_one"),
            patch.object(quest.partyinvite, "park_cursor") as park,
            patch.object(quest, "_play_done_sound") as done_sound,
        ):
            result = quest.run_once("白狼之尾", 2, human_mouse=False)
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["human_mouse"])
        park.assert_called_once_with(direct=True)
        done_sound.assert_called_once_with()

    def test_stop_between_loops_skips_remaining_rounds(self):
        def stop_after_first(_item):
            quest.stop()

        with (
            patch.object(quest, "_bot_running", return_value=False),
            patch.object(quest, "_focus_game"),
            patch.object(quest, "_complete_one", side_effect=stop_after_first) as complete,
            patch.object(quest.partyinvite, "park_cursor") as park,
            patch.object(quest, "_play_done_sound") as done_sound,
        ):
            result = quest.run_once("白狼之尾", 3)

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["stopped"])
        self.assertFalse(result["running"])
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["step"], "已停止")
        complete.assert_called_once_with("白狼之尾")
        park.assert_not_called()
        done_sound.assert_not_called()

    def test_stop_interrupts_a_pending_recognition_wait(self):
        quest._stop_event.clear()

        def snapshot_and_stop():
            quest._stop_event.set()
            return object()

        with patch.object(quest.screen.grabber, "snapshot",
                          side_effect=snapshot_and_stop):
            with self.assertRaises(quest._QuestStopped):
                quest._frame_with_timeout(lambda _frame: None, 5.0)


class QuestRouteTest(unittest.TestCase):
    def test_route_forwards_selected_item_and_loop_count(self):
        app = FastAPI()
        app.include_router(quest_route.router)
        with TestClient(app) as client, \
             patch.object(quest_route.quest, "run_once",
                          return_value={"ok": True}) as run:
            response = client.post(
                "/api/quest/run", json={"item": "白狼之尾", "loops": 4})
            self.assertEqual(response.status_code, 200)
            run.assert_called_once_with("白狼之尾", 4, True)

    def test_route_forwards_disabled_human_mouse(self):
        app = FastAPI()
        app.include_router(quest_route.router)
        with TestClient(app) as client, \
             patch.object(quest_route.quest, "run_once",
                          return_value={"ok": True}) as run:
            response = client.post(
                "/api/quest/run",
                json={"item": "白狼之尾", "loops": 2, "human_mouse": False})
            self.assertEqual(response.status_code, 200)
            run.assert_called_once_with("白狼之尾", 2, False)

    def test_route_forwards_selected_quest_category(self):
        app = FastAPI()
        app.include_router(quest_route.router)
        with TestClient(app) as client, \
             patch.object(quest_route.quest, "run_once",
                          return_value={"ok": True}) as run:
            response = client.post(
                "/api/quest/run",
                json={"category": "sergeant_charlie",
                      "item": "白狼之尾", "loops": 1})
            self.assertEqual(response.status_code, 200)
            run.assert_called_once_with(
                "白狼之尾", 1, True, "sergeant_charlie")

    def test_route_converts_validation_failure_to_400(self):
        app = FastAPI()
        app.include_router(quest_route.router)
        with TestClient(app) as client, \
             patch.object(quest_route.quest, "run_once",
                          side_effect=ValueError("未知的任务物品")):
            response = client.post(
                "/api/quest/run", json={"item": "坏数据", "loops": 1})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["ok"])

    def test_stop_route_returns_without_waiting_for_worker(self):
        app = FastAPI()
        app.include_router(quest_route.router)
        with TestClient(app) as client, \
             patch.object(quest_route.quest, "stop",
                          return_value={"running": True,
                                        "step": "正在停止…"}) as stop:
            response = client.post("/api/quest/stop", json={})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(response.json()["step"], "正在停止…")
        stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

