# -*- coding: utf-8 -*-
"""新手任务：模板识别、步骤状态、执行流程和接口测试。

测试只使用资源模板和替身输入，不操作真实游戏、HID 或用户配置。
"""
import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory(prefix="msfarm-onboarding-")
os.environ.setdefault("TIMESAVER_DATA_DIR", TEST_DATA.name)
sys.path.insert(0, str(ROOT / "webui"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from runtime import onboarding  # noqa: E402
from web.routes import onboarding as route  # noqa: E402


def _frame_with_template(path, x=423, y=252):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    template = raw[:, :, :3]
    frame = np.zeros((768, 1366, 3), dtype=np.uint8)
    frame[y:y + template.shape[0], x:x + template.shape[1]] = template
    return frame, (x, y)


def _frame_with_dialog():
    return _frame_with_template(onboarding.BASE_OPERATION_FILE)


def _fake_complete_book():
    onboarding._set_step("book_icon", "skipped", "当前未出现书本图标")
    onboarding._set_step("book_next", "skipped", "没有书本对话")
    onboarding._set_step("book_finish", "success", "无需书本收尾")


class OnboardingTest(unittest.TestCase):
    def setUp(self):
        self._enabled_patch = patch.object(onboarding, "ENABLED", True)
        self._enabled_patch.start()
        with onboarding._lock:
            self._state = copy.deepcopy(onboarding._state)
        with onboarding._lock:
            onboarding._state.update({
                "running": False,
                "done": False,
                "step": "待机",
                "last_score": 0.0,
                "last_box": None,
                "clicks": 0,
                "last_click": None,
                "error": "",
                "toast_seen": False,
                "toast_score": 0.0,
                "steps": onboarding._fresh_steps(),
                "trace": [],
            })

    def tearDown(self):
        self._enabled_patch.stop()
        with onboarding._lock:
            onboarding._state.clear()
            onboarding._state.update(self._state)

    def test_templates_match_their_icons(self):
        cases = (
            (onboarding.match_baseoperation, onboarding.BASE_OPERATION_FILE,
             onboarding.CONFIRM_REL),
            (onboarding.match_step_icon, onboarding.STEP_ICON_FILE,
             onboarding.ICON_CLICK_REL),
            (onboarding.match_next_button, onboarding.NEXT_BUTTON_FILE,
             onboarding.NEXT_CLICK_REL),
            (onboarding.match_accept_buttons,
             onboarding.ACCEPT_BUTTONS_FILE, onboarding.ACCEPT_CLICK_REL),
            (onboarding.match_quest_confirm,
             onboarding.QUEST_CONFIRM_FILE,
             onboarding.QUEST_CONFIRM_CLICK_REL),
        )
        for match_func, path, relative in cases:
            with self.subTest(path=path.name):
                frame, (x, y) = _frame_with_template(path)
                match = match_func(frame)
                self.assertIsNotNone(match)
                self.assertGreater(match[0], 0.85)
                self.assertEqual((match[1], match[2]), (x, y))
                cx, cy = onboarding._relative_point(match, relative)
                self.assertAlmostEqual(cx, x + relative[0], delta=1.0)
                self.assertAlmostEqual(cy, y + relative[1], delta=1.0)

    def test_scaled_template_is_still_matched(self):
        raw = cv2.imread(str(onboarding.BASE_OPERATION_FILE),
                         cv2.IMREAD_UNCHANGED)[:, :, :3]
        scale = 2.0 / 3.0
        small = cv2.resize(raw, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[220:220 + small.shape[0], 400:400 + small.shape[1]] = small
        self.assertIsNotNone(onboarding.match_baseoperation(frame))

    def test_step_icon_mask_keeps_bulb_and_excludes_mouse_left(self):
        raw = cv2.imread(str(onboarding.STEP_ICON_FILE),
                         cv2.IMREAD_UNCHANGED)
        self.assertEqual(raw.shape[2], 4)
        alpha = raw[:, :, 3]
        self.assertGreater(alpha[20, 35], 0)  # 保留灯泡图形参与动态匹配
        self.assertEqual(alpha[36, 49], 0)  # 闪烁鼠标左键
        self.assertEqual(alpha[2, 2], 0)    # 外部背景
        self.assertEqual(alpha[50, 5], 0)   # 气泡下方人物
        self.assertGreater(alpha[20, 15], 0)  # 气泡稳定区域
        self.assertGreater(alpha[36, 54], 0)  # 鼠标右键

    def test_step_icon_ignores_mouse_left_flicker_and_background(self):
        raw = cv2.imread(str(onboarding.STEP_ICON_FILE),
                         cv2.IMREAD_UNCHANGED)
        rgb, alpha = raw[:, :, :3], raw[:, :, 3]
        frame = np.random.default_rng(7).integers(
            60, 220, (768, 1366, 3), dtype=np.uint8)
        x, y = 280, 310
        roi = frame[y:y + raw.shape[0], x:x + raw.shape[1]]
        roi[alpha > 0] = rgb[alpha > 0]
        cv2.rectangle(roi, (46, 32), (52, 40), (40, 40, 240), -1)
        match = onboarding.match_step_icon(frame)
        self.assertIsNotNone(match)
        self.assertGreater(match[0], onboarding.ICON_MATCH_THRESH)
        self.assertEqual((match[1], match[2]), (x, y))

    def test_dynamic_icon_match_recovers_from_blink_frame(self):
        raw = cv2.imread(str(onboarding.STEP_ICON_FILE),
                         cv2.IMREAD_UNCHANGED)
        rgb = raw[:, :, :3].copy()
        exact, (x, y) = _frame_with_template(onboarding.STEP_ICON_FILE,
                                             280, 310)
        blink = exact.copy()
        blink[y + 10:y + 38, x + 25:x + 45] = np.random.default_rng(3).integers(
            0, 255, (28, 20, 3), dtype=np.uint8)
        self.assertIsNone(onboarding.match_step_icon(blink))
        with patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=[blink, exact]):
            frame, match = onboarding._wait_for_dynamic_match(
                onboarding.match_step_icon, 1.0, frames_per_poll=2)
        self.assertIs(frame, exact)
        self.assertIsNotNone(match)
        self.assertEqual((match[1], match[2]), (x, y))

    def test_quest_toast_ignores_task_name(self):
        raw = cv2.imread(str(onboarding.QUEST_COMPLETE_TOAST_FILE),
                         cv2.IMREAD_UNCHANGED)
        rgb, alpha = raw[:, :, :3], raw[:, :, 3]
        rgb = rgb.copy()
        rgb[17:29, 28:118] = np.random.default_rng(11).integers(
            0, 255, (12, 90, 3), dtype=np.uint8)
        frame, (x, y) = _frame_with_template(
            onboarding.QUEST_COMPLETE_TOAST_FILE, 1013, 663)
        frame[y + 17:y + 29, x + 28:x + 118] = rgb[17:29, 28:118]
        match = onboarding.match_quest_complete_toast(frame)
        self.assertIsNotNone(match)
        self.assertEqual((match[1], match[2]), (x, y))

    def test_full_flow_records_each_step_and_clicks_next_until_gone(self):
        base, _ = _frame_with_dialog()
        base_match = onboarding.match_baseoperation(base)
        icon, _ = _frame_with_template(onboarding.STEP_ICON_FILE, 300, 200)
        icon_match = onboarding.match_step_icon(icon)
        button, _ = _frame_with_template(onboarding.NEXT_BUTTON_FILE, 700, 300)
        button_match = onboarding.match_next_button(button)
        accept, _ = _frame_with_template(onboarding.ACCEPT_BUTTONS_FILE,
                                         600, 400)
        accept_match = onboarding.match_accept_buttons(accept)
        next_calls = {"n": 0}

        def fake_accept_chain(error_prefix, limit, terminal="confirm"):
            self.assertEqual(terminal, "accept")
            return 2, accept_match

        def fake_complete(optional=False):
            onboarding._set_step("confirm", "success", "已点击确定")
            return 2, True, 0.997

        snapshots = {"n": 0}

        def fake_snapshot():
            snapshots["n"] += 1
            if snapshots["n"] <= 2:
                return np.zeros((768, 1366, 3), dtype=np.uint8)
            return button

        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(base, base_match)), \
             patch.object(onboarding, "_wait_until_gone", return_value=True), \
             patch.object(onboarding, "_run_dialog_chain",
                          side_effect=fake_accept_chain) as accept_chain, \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          side_effect=[(None, None), (icon, icon_match)]), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.multiple(onboarding,
                            match_book_icon=lambda _frame: None,
                            match_quest_confirm=lambda _frame: None), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=fake_snapshot), \
             patch.object(onboarding, "_click_confirm",
                          return_value="hid") as confirm, \
             patch.object(onboarding, "_click_icon",
                          return_value="hid") as click_icon, \
             patch.object(onboarding, "_complete_quest_dialog",
                          side_effect=fake_complete) as complete, \
             patch.object(onboarding, "_complete_book_quest",
                          side_effect=_fake_complete_book) as complete_book, \
             patch.multiple(onboarding.partyinvite,
                            _uipi_would_block_click=lambda: False,
                            input_route=lambda: "hid"), \
             patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["step"], "新手任务已完成")
        confirm.assert_called_once_with(base, base_match)
        click_icon.assert_called_once_with(icon, icon_match)
        accept_chain.assert_called_once_with("接受任务后", 1,
                                             terminal="accept")
        complete.assert_called_once_with(optional=True)
        complete_book.assert_called_once_with()
        states = {step["key"]: step["state"] for step in result["steps"]}
        task1_states = {key: states[key]
                        for key in onboarding.TASK_STEPS["task1"]}
        self.assertEqual(task1_states, {
            "focus": "success",
            "base": "success",
            "icon": "success",
            "next": "success",
            "accept": "success",
            "confirm": "success",
            "book_icon": "skipped",
            "book_next": "skipped",
            "book_finish": "success",
            "finish": "success",
        })
        self.assertTrue(result["trace"])

    def test_missing_dialog_is_skipped_and_remaining_steps_run(self):
        icon, _ = _frame_with_template(onboarding.STEP_ICON_FILE, 300, 200)
        icon_match = onboarding.match_step_icon(icon)
        accept, _ = _frame_with_template(onboarding.ACCEPT_BUTTONS_FILE,
                                         600, 400)
        accept_match = onboarding.match_accept_buttons(accept)

        def fake_accept_chain(error_prefix, limit, terminal="confirm"):
            self.assertEqual(terminal, "accept")
            return 1, accept_match

        def fake_complete(optional=False):
            onboarding._set_step("confirm", "success", "已点击确定")
            return 0, False, 0.0

        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(None, None)), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.multiple(onboarding,
                            match_book_icon=lambda _frame: None,
                            match_quest_confirm=lambda _frame: None), \
             patch.object(onboarding, "_run_dialog_chain",
                          side_effect=fake_accept_chain) as accept_chain, \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          side_effect=[(None, None), (icon, icon_match)]), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=accept), \
             patch.object(onboarding, "_click_confirm") as confirm, \
             patch.object(onboarding, "_click_icon") as click_icon, \
             patch.object(onboarding, "_complete_quest_dialog",
                          side_effect=fake_complete) as complete, \
             patch.object(onboarding, "_complete_book_quest",
                          side_effect=_fake_complete_book) as complete_book, \
             patch.multiple(onboarding.partyinvite,
                            _uipi_would_block_click=lambda: False,
                            input_route=lambda: "hid"), \
             patch.object(onboarding.screen.grabber, "window_found", True):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        confirm.assert_not_called()
        click_icon.assert_called_once_with(icon, icon_match)
        accept_chain.assert_called_once_with("接受任务后", 1,
                                             terminal="accept")
        complete.assert_called_once_with(optional=True)
        complete_book.assert_called_once_with()
        self.assertFalse(onboarding.status()["running"])
        self.assertTrue(any("已跳过" in item["message"]
                            for item in result["trace"]))

    def test_first_map_without_task_bubble_skips_to_next_map(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(None, None)), \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(None, None)), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.object(onboarding, "match_next_button",
                          return_value=None), \
             patch.object(onboarding, "match_quest_confirm",
                          return_value=None), \
             patch.object(onboarding, "match_book_icon",
                          return_value=None), \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000010000") as advance, \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.multiple(onboarding.partyinvite,
                            _uipi_would_block_click=lambda: False,
                            input_route=lambda: "hid"), \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertIn("000010000", result["step"])
        advance.assert_called_once_with()
        states = {item["key"]: item["state"]
                  for item in result["steps"]}
        for key in onboarding.TASK_STEPS["task1"]:
            self.assertEqual(states[key], "skipped", key)

    def test_accept_dialog_is_clicked_directly(self):
        accept, _ = _frame_with_template(onboarding.ACCEPT_BUTTONS_FILE,
                                         815, 460)
        accept_match = onboarding.match_accept_buttons(accept)

        def fake_complete(optional=False):
            onboarding._set_step("confirm", "success", "已点击确定")
            return 3, True, 0.998

        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(None, None)), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=accept_match), \
             patch.object(onboarding, "_wait_until_gone", return_value=True), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=accept), \
             patch.object(onboarding, "_click_confirm") as confirm, \
             patch.object(onboarding, "_click_icon") as click_icon, \
             patch.object(onboarding, "_click_next") as click_next, \
             patch.object(onboarding, "_click_accept",
                          return_value="hid") as click_accept, \
             patch.object(onboarding, "_complete_quest_dialog",
                          side_effect=fake_complete) as complete, \
             patch.object(onboarding, "_complete_book_quest",
                          side_effect=_fake_complete_book) as complete_book, \
             patch.object(onboarding.partyinvite, "_uipi_would_block_click",
                          return_value=False), \
             patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), \
             patch.object(onboarding.screen.grabber, "window_found", True):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        confirm.assert_not_called()
        click_icon.assert_not_called()
        click_next.assert_not_called()
        click_accept.assert_called_once_with(accept, accept_match)
        complete.assert_called_once_with(optional=True)
        complete_book.assert_called_once_with()
        states = {step["key"]: step["state"] for step in result["steps"]}
        self.assertEqual({key: states[key] for key in onboarding.TASK_STEPS["task1"]}, {
            "focus": "success",
            "base": "skipped",
            "icon": "skipped",
            "next": "skipped",
            "accept": "success",
            "confirm": "success",
            "book_icon": "skipped",
            "book_next": "skipped",
            "book_finish": "success",
            "finish": "success",
        })

    def test_complete_quest_dialog_clicks_next_until_confirm_and_toast(self):
        confirm_frame, _ = _frame_with_template(
            onboarding.QUEST_CONFIRM_FILE, 483, 191)
        confirm_match = onboarding.match_quest_confirm(confirm_frame)
        toast_frame, _ = _frame_with_template(
            onboarding.QUEST_COMPLETE_TOAST_FILE, 1013, 663)
        toast_match = onboarding.match_quest_complete_toast(toast_frame)
        with patch.object(onboarding, "_note_toast"), \
             patch.object(onboarding, "_run_dialog_chain",
                          return_value=(1, confirm_match)) as chain, \
             patch.object(onboarding, "_wait_for_match",
                          return_value=(toast_frame, toast_match)), \
             patch.object(onboarding.time, "sleep"):
            onboarding._set_step("confirm", "running")
            result = onboarding._complete_quest_dialog()
        chain.assert_called_once_with("接受任务后", onboarding.BOOK_DIALOG_LIMIT)
        self.assertEqual(result, (1, True, round(toast_match[0], 3)))
        confirm_state = next(step["state"]
                             for step in onboarding.status()["steps"]
                             if step["key"] == "confirm")
        self.assertEqual(confirm_state, "success")

    def test_click_dialog_to_confirm_clicks_next_until_confirm(self):
        next_frame, _ = _frame_with_template(
            onboarding.NEXT_BUTTON_FILE, 869, 409)
        next_match = onboarding.match_next_button(next_frame)
        confirm_frame, _ = _frame_with_template(
            onboarding.QUEST_CONFIRM_FILE, 483, 191)
        confirm_match = onboarding.match_quest_confirm(confirm_frame)
        frames = [next_frame, confirm_frame]

        def fake_snapshot():
            return frames.pop(0) if len(frames) > 1 else frames[0]

        with patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=fake_snapshot), \
             patch.object(onboarding, "match_quest_confirm",
                          side_effect=[None, confirm_match]), \
             patch.object(onboarding, "match_next_button",
                          side_effect=[next_match]), \
             patch.object(onboarding, "_wait_until_gone",
                          return_value=True), \
             patch.object(onboarding, "_click_next",
                          return_value="hid") as click_next, \
             patch.object(onboarding, "_click_quest_confirm",
                          return_value="hid") as click_confirm, \
             patch.object(onboarding.time, "sleep"):
            result = onboarding._click_dialog_to_confirm("书本对话")
        self.assertEqual(result, (1, confirm_match))
        click_next.assert_called_once()
        click_confirm.assert_called_once()

    def test_book_template_mask_and_match(self):
        raw = cv2.imread(str(onboarding.BOOK_ICON_FILE),
                         cv2.IMREAD_UNCHANGED)
        self.assertEqual(raw.shape[2], 4)
        alpha = raw[:, :, 3]
        self.assertEqual(alpha[31, 34], 0)  # 鼠标左键闪烁区域
        self.assertGreater(alpha[18, 19], 0)  # 书本图标
        frame, (x, y) = _frame_with_template(onboarding.BOOK_ICON_FILE,
                                             1032, 87)
        match = onboarding.match_book_icon(frame)
        self.assertIsNotNone(match)
        self.assertEqual((match[1], match[2]), (x, y))

    def test_complete_book_quest_clicks_book_and_dialog(self):
        book, _ = _frame_with_template(onboarding.BOOK_ICON_FILE, 1032, 87)
        book_match = onboarding.match_book_icon(book)
        confirm, _ = _frame_with_template(onboarding.QUEST_CONFIRM_FILE,
                                          895, 462)
        confirm_match = onboarding.match_quest_confirm(confirm)
        with patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(book, book_match)), \
             patch.object(onboarding, "_click_book",
                          return_value="hid") as click_book, \
             patch.object(onboarding, "_run_dialog_chain",
                          return_value=(2, confirm_match)) as dialog_chain, \
             patch.object(onboarding.time, "sleep"):
            onboarding._complete_book_quest()
        click_book.assert_called_once_with(book, book_match)
        dialog_chain.assert_called_once_with(
            "书本对话", onboarding.BOOK_DIALOG_LIMIT, terminal="confirm")
        states = {step["key"]: step["state"]
                  for step in onboarding.status()["steps"]}
        self.assertEqual(states["book_icon"], "success")
        self.assertEqual(states["book_next"], "success")
        self.assertEqual(states["book_finish"], "success")

    def test_status_groups_steps_into_tasks(self):
        tasks = {item["key"]: item
                 for item in onboarding.status()["tasks"]}
        self.assertEqual(set(tasks),
                         {"task1", "task2", "skill", "travel",
                          "task3", "task4", "task5", "task6"})
        self.assertEqual(tasks["task1"]["label"], "任务 1")
        self.assertEqual(tasks["task1"]["state"], "pending")
        keys = {step["key"] for step in tasks["task1"]["steps"]}
        for key in ("icon", "accept", "confirm", "book_icon",
                    "book_next", "book_finish"):
            self.assertIn(key, keys)
        for key in ("focus", "base", "icon", "next", "accept",
                    "confirm", "finish", "book_icon", "book_next",
                    "book_finish"):
            onboarding._set_step(key, "success")
        tasks = {item["key"]: item
                 for item in onboarding.status()["tasks"]}
        self.assertEqual(tasks["task1"]["state"], "success")

    def test_book_icon_completes_current_task_directly(self):
        book, _ = _frame_with_template(onboarding.BOOK_ICON_FILE,
                                       1032, 87)
        book_match = onboarding.match_book_icon(book)

        def fake_book(frame, match):
            onboarding._set_step("book_icon", "success", "识别分 1.000")
            onboarding._set_step("book_next", "success", "对话已结束")
            onboarding._set_step("book_finish", "success", "任务 1 完成")
            self.assertIs(frame, book)
            self.assertIs(match, book_match)

        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(None, None)), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(book, book_match)), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=book), \
             patch.object(onboarding, "_click_icon") as click_icon, \
             patch.object(onboarding, "_click_accept") as click_accept, \
             patch.object(onboarding, "_complete_book_quest",
                          side_effect=fake_book) as complete_book, \
             patch.multiple(onboarding.partyinvite,
                            _uipi_would_block_click=lambda: False,
                            input_route=lambda: "hid"), \
             patch.object(onboarding.screen.grabber, "window_found", True):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        click_icon.assert_not_called()
        click_accept.assert_not_called()
        complete_book.assert_called_once_with(book, book_match)
        states = {step["key"]: step["state"] for step in result["steps"]}
        self.assertEqual(states["finish"], "skipped")
        self.assertEqual(states["book_finish"], "success")

    def test_post_accept_dialog_is_completed_directly(self):
        dialog, _ = _frame_with_template(
            onboarding.NEXT_BUTTON_FILE, 869, 409)
        next_match = onboarding.match_next_button(dialog)

        def fake_complete():
            onboarding._set_step("confirm", "success", "已点击确定")
            return 2, True, 0.996

        with patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_wait_for_dialog",
                          return_value=(None, None)), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.object(onboarding, "match_quest_confirm",
                          return_value=None), \
             patch.object(onboarding, "match_next_button",
                          return_value=next_match), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=dialog), \
             patch.object(onboarding, "_click_icon") as click_icon, \
             patch.object(onboarding, "_click_accept") as click_accept, \
             patch.object(onboarding, "_complete_quest_dialog",
                          side_effect=fake_complete) as complete, \
             patch.object(onboarding, "_complete_book_quest",
                          side_effect=_fake_complete_book) as complete_book, \
             patch.object(onboarding.partyinvite, "_uipi_would_block_click",
                          return_value=False), \
             patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), \
             patch.object(onboarding.screen.grabber, "window_found", True):
            result = onboarding.run_once()
        self.assertTrue(result["ok"])
        click_icon.assert_not_called()
        click_accept.assert_not_called()
        complete.assert_called_once_with()
        complete_book.assert_called_once_with()
        states = {step["key"]: step["state"] for step in result["steps"]}
        self.assertEqual({key: states[key] for key in onboarding.TASK_STEPS["task1"]}, {
            "focus": "success",
            "base": "skipped",
            "icon": "skipped",
            "next": "skipped",
            "accept": "skipped",
            "confirm": "success",
            "book_icon": "skipped",
            "book_next": "skipped",
            "book_finish": "success",
            "finish": "success",
        })

    def test_task2_and_skill_templates_match_their_ui(self):
        marker, _ = _frame_with_template(
            onboarding.QUEST2_MARKER_FILE, 360, 220)
        self.assertIsNotNone(onboarding.match_task2_marker(marker))

        inventory, _ = _frame_with_template(
            onboarding.QUEST2_INVENTORY_FILE, 800, 160)
        inv_match = onboarding.match_task2_inventory(inventory)
        self.assertIsNotNone(inv_match)
        self.assertEqual(inv_match[1:3], (800, 160))

        apple, _ = _frame_with_template(
            onboarding.QUEST2_APPLE_FILE, 1020, 260)
        apple_match = onboarding.match_task2_apple(apple)
        self.assertIsNotNone(apple_match)
        self.assertEqual(apple_match[1:3], (1020, 260))

        row = cv2.imread(str(onboarding.SKILL_SNAIL_ROW_FILE),
                         cv2.IMREAD_COLOR)
        plus = cv2.imread(str(onboarding.SKILL_PLUS_FILE),
                          cv2.IMREAD_COLOR)
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[171:171 + row.shape[0], 832:832 + row.shape[1]] = row
        frame[192:192 + plus.shape[0], 953:953 + plus.shape[1]] = plus
        row_match = onboarding.match_skill_snail_row(frame)
        plus_match = onboarding.match_skill_snail_plus(frame, row_match)
        self.assertIsNotNone(row_match)
        self.assertEqual(row_match[1:3], (832, 171))
        self.assertIsNotNone(plus_match)
        self.assertEqual(plus_match[1:3], (953, 192))

        grey = cv2.cvtColor(cv2.cvtColor(plus, cv2.COLOR_BGR2GRAY),
                            cv2.COLOR_GRAY2BGR)
        frame[192:192 + grey.shape[0], 953:953 + grey.shape[1]] = grey
        row_match = onboarding.match_skill_snail_row(frame)
        self.assertIsNotNone(row_match)
        self.assertIsNone(onboarding.match_skill_snail_plus(frame, row_match))

    def test_task2_dialog_clicks_accept_and_next_until_closed(self):
        next_frame, _ = _frame_with_template(
            onboarding.NEXT_BUTTON_FILE, 700, 300)
        accept_frame, _ = _frame_with_template(
            onboarding.ACCEPT_BUTTONS_FILE, 600, 400)
        blank = np.zeros((768, 1366, 3), dtype=np.uint8)
        frames = [next_frame, accept_frame, next_frame] + [blank] * 10
        with patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=frames), \
             patch.object(onboarding, "_click_next",
                          return_value="hid") as click_next, \
             patch.object(onboarding, "_click_accept",
                          return_value="hid") as click_accept, \
             patch.object(onboarding.time, "sleep"):
            counts = onboarding._click_dialog_until_gone(
                "任务 2 对话", allow_accept=True, first_wait=1.0)
        self.assertEqual(counts, {"next": 2, "accept": 1, "confirm": 0})
        self.assertEqual(click_next.call_count, 2)
        click_accept.assert_called_once()

    def test_task2_uses_all_apples_and_closes_inventory(self):
        blank = np.zeros((768, 1366, 3), dtype=np.uint8)
        state = {"open": False, "apples": 2}

        def fake_press(name, **_kwargs):
            self.assertEqual(name, "KeyI")
            state["open"] = not state["open"]
            return "hid"

        def fake_inventory(_frame):
            return ("inv",) if state["open"] else None

        def fake_apple(_frame):
            if state["open"] and state["apples"] > 0:
                return ("apple",)
            return None

        def fake_click_apple(_frame, _match):
            state["apples"] -= 1
            return "hid"

        with patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=blank), \
             patch.object(onboarding, "match_task2_inventory",
                          side_effect=fake_inventory), \
             patch.object(onboarding, "match_task2_apple",
                          side_effect=fake_apple), \
             patch.object(onboarding, "press_key",
                          side_effect=fake_press) as press, \
             patch.object(onboarding, "_click_task2_apple",
                          side_effect=fake_click_apple) as click_apple, \
             patch.object(onboarding.time, "sleep"):
            used = onboarding._use_task2_apple()
        self.assertEqual(used, 2)
        self.assertEqual(state["apples"], 0)
        self.assertFalse(state["open"])
        self.assertEqual(press.call_count, 2)
        self.assertEqual(click_apple.call_count, 2)
        states = {item["key"]: item["state"]
                  for item in onboarding.status()["steps"]}
        self.assertEqual(states["t2_inventory"], "success")
        self.assertEqual(states["t2_apple"], "success")

    def test_skill_allocation_matches_snail_throw_and_stops_when_disabled(self):
        row = cv2.imread(str(onboarding.SKILL_SNAIL_ROW_FILE),
                         cv2.IMREAD_COLOR)
        plus = cv2.imread(str(onboarding.SKILL_PLUS_FILE),
                          cv2.IMREAD_COLOR)
        enabled = np.zeros((768, 1366, 3), dtype=np.uint8)
        enabled[171:171 + row.shape[0], 832:832 + row.shape[1]] = row
        enabled[192:192 + plus.shape[0], 953:953 + plus.shape[1]] = plus
        disabled = enabled.copy()
        grey = cv2.cvtColor(cv2.cvtColor(plus, cv2.COLOR_BGR2GRAY),
                            cv2.COLOR_GRAY2BGR)
        disabled[192:192 + grey.shape[0], 953:953 + grey.shape[1]] = grey
        with patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=[enabled, enabled, disabled]), \
             patch.object(onboarding, "_click_match",
                          return_value="hid") as click, \
             patch.object(onboarding, "_close_skill_window") as close_window, \
             patch.object(onboarding.time, "sleep"):
            added = onboarding._learn_snail_throw()
        self.assertEqual(added, 1)
        click.assert_called_once()
        close_window.assert_called_once()
        args = click.call_args.args
        self.assertEqual(args[2], onboarding.SKILL_PLUS_CLICK_REL)
        states = {item["key"]: item["state"]
                  for item in onboarding.status()["steps"]}
        self.assertEqual(states["skill_window"], "success")
        self.assertEqual(states["skill_add"], "success")
        self.assertEqual(states["skill_done"], "success")

    def test_skill_window_is_closed_after_allocation(self):
        row = cv2.imread(str(onboarding.SKILL_SNAIL_ROW_FILE),
                         cv2.IMREAD_COLOR)
        opened = np.zeros((768, 1366, 3), dtype=np.uint8)
        opened[171:171 + row.shape[0], 832:832 + row.shape[1]] = row
        closed = np.zeros((768, 1366, 3), dtype=np.uint8)
        with patch.object(onboarding.screen.grabber, "snapshot",
                          side_effect=[opened, closed]), \
             patch.object(onboarding, "press_key") as press, \
             patch.object(onboarding.time, "sleep"):
            onboarding._close_skill_window()
        press.assert_called_once_with("KeyK",
                                      kind="onboarding-close-skills")
        states = {item["key"]: item["state"]
                  for item in onboarding.status()["steps"]}
        self.assertEqual(states["skill_close"], "success")

    def test_full_task2_flow_accepts_uses_apple_and_adds_skill(self):
        icon, _ = _frame_with_template(onboarding.STEP_ICON_FILE,
                                       420, 240)
        accept_counts = {"next": 3, "accept": 1, "confirm": 0}

        def fake_use_apple():
            onboarding._set_step("t2_inventory", "success", "道具栏已打开")
            onboarding._set_step("t2_apple", "success", "已使用 1 个苹果")
            return 1

        def fake_finish():
            onboarding._set_step("t2_return", "success", "书本已点击")
            onboarding._set_step("t2_dialog", "success", "对话已关闭")
            onboarding._set_step("t2_finish", "success", "任务完成")

        def fake_skill():
            onboarding._set_step("skill_window", "success", "技能窗口已识别")
            onboarding._set_step("skill_add", "success", "蜗牛投掷术 +1")
            onboarding._set_step("skill_done", "success", "技能加点完成")
            onboarding._set_step("skill_close", "success", "技能窗口已关闭")
            return 1

        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_click_icon",
                          return_value="hid") as click_icon, \
             patch.object(onboarding, "_click_dialog_until_gone",
                          return_value=accept_counts), \
             patch.object(onboarding, "_use_task2_apple",
                          side_effect=fake_use_apple), \
             patch.object(onboarding, "_finish_task2",
                          side_effect=fake_finish), \
             patch.object(onboarding, "_learn_snail_throw",
                          side_effect=fake_skill) as learn_skill, \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000020000") as advance, \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=icon), \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task2")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "task2")
        self.assertEqual(result["step"],
                         "任务 2、技能加点已完成，已到 000020000")
        click_icon.assert_called_once()
        learn_skill.assert_called_once()
        advance.assert_called_once()
        tasks = {item["key"]: item["state"] for item in result["tasks"]}
        self.assertEqual(tasks["task2"], "success")
        self.assertEqual(tasks["skill"], "success")

    def test_forward_portal_selects_out_portal_and_target_map(self):
        with tempfile.TemporaryDirectory(prefix="msfarm-nav-") as root:
            target_dir = Path(root) / "000010000"
            target_dir.mkdir(parents=True)
            (target_dir / "annotations.json").write_text(
                '{"portals":[{"name":"in00","target_map":0, '
                '"world":[-195,278]}, {"name":"out00", '
                '"target_map":20000,"world":[706,216]}]}',
                encoding="utf-8",
            )
            with patch.object(onboarding.apppaths, "navdata_dir",
                              return_value=Path(root)):
                portal = onboarding._forward_portal("000010000")
        self.assertIsNotNone(portal)
        self.assertEqual(portal["name"], "out00")
        self.assertEqual(portal["target"], "000020000")
        self.assertEqual(portal["world"], (706.0, 216.0))

    def test_travel_walks_to_portal_enters_and_switches_map(self):
        from types import SimpleNamespace
        from navui import debugger as navdbg

        class FakeDbg:
            def __init__(self):
                self.lock = __import__("threading").RLock()
                self.cfg = {"map_id": "000010000",
                            "hud_box_manual": [12, 72, 108, 121]}
                self.map_id = "000010000"
                self.auto_run = False
                self.mode = "idle"
                self.err = ""
                self.info = {"last_halt": ""}
                self.nav = SimpleNamespace(md=SimpleNamespace(
                    ground_at=lambda *_a, **_k: (None, 215.0)))

            def ensure(self):
                return True

            def touch(self):
                pass

            def _halt(self, _message):
                pass

            def start_auto(self, refresh=True):
                self.auto_run = False
                self.mode = "idle"
                return True, ""

            def set_map(self, map_id):
                self.map_id = map_id
                self.cfg["map_id"] = map_id
                return True, ""

            def refresh_localization(self, timeout=0.0):
                return True, ""

        fake = FakeDbg()
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="msfarm-nav-") as root:
            target_dir = Path(root) / "000010000"
            target_dir.mkdir(parents=True)
            (target_dir / "annotations.json").write_text(
                '{"portals":[{"name":"out00","target_map":20000,'
                '"world":[706,216]}]}', encoding="utf-8")
            with patch.object(onboarding, "_current_map_id",
                              return_value="000010000"), \
                 patch.object(onboarding.apppaths, "navdata_dir",
                              return_value=Path(root)), \
                 patch.object(navdbg, "dbg", fake), \
                 patch.object(onboarding,
                              "_refresh_minimap_after_map_switch") as refresh, \
                 patch.object(onboarding, "_wait_for_map_title_change",
                              return_value=True), \
                 patch.object(onboarding.screen.grabber, "snapshot",
                              return_value=frame), \
                 patch.object(onboarding, "press_key") as press, \
                 patch.object(onboarding.time, "sleep"):
                got = onboarding._advance_to_next_map()
        self.assertEqual(got, "000020000")
        self.assertEqual(fake.cfg["map_id"], "000020000")
        refresh.assert_called_once_with("000020000")
        press.assert_called_once()
        self.assertEqual(press.call_args.args[0], "up")
        states = {item["key"]: item["state"]
                  for item in onboarding.status()["steps"]}
        self.assertEqual(states["map_walk"], "success")
        self.assertEqual(states["map_enter"], "success")
        self.assertEqual(states["map_switch"], "success")

    def test_task_selection_uses_current_map_with_explicit_override(self):
        with patch.object(onboarding, "_current_map_id",
                          return_value="000010000"):
            self.assertEqual(onboarding._select_task(), "task2")
            self.assertEqual(onboarding._select_task("task1"), "task1")
            self.assertEqual(onboarding._select_task("task3"), "task3")
        with patch.object(onboarding, "_current_map_id",
                          return_value="000020001"):
            self.assertEqual(onboarding._select_task(), "task3")
        with patch.object(onboarding, "_current_map_id",
                          return_value="000000000"):
            self.assertEqual(onboarding._select_task(), "task1")
        with patch.object(onboarding, "_current_map_id",
                          return_value="000020000"):
            self.assertEqual(onboarding._select_task(), "task3")

    def test_current_map_falls_back_to_live_nav_info_after_refresh(self):
        from navui import debugger as navdbg

        class Lock:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        class FakeDbg:
            lock = Lock()
            cfg = {"map_id": ""}
            map_id = ""
            info = {"map_id": "000040000"}

        with patch.object(navdbg, "dbg", FakeDbg()):
            self.assertEqual(onboarding._current_map_id(), "000040000")
            self.assertEqual(onboarding._select_task(), "task5")

    def test_later_map_selects_matching_task_and_marks_prior_tasks_done(self):
        with patch.object(onboarding, "_current_map_id",
                          return_value="000040001"):
            self.assertEqual(onboarding._select_task(), "task6")
        onboarding._mark_prior_tasks_done("task6")
        states = {item["key"]: item["state"]
                  for item in onboarding.status()["steps"]}
        for key in ("task1", "task2", "task3", "task4", "task5"):
            for step_key in onboarding.TASK_STEPS[key]:
                self.assertEqual(states[step_key], "skipped", step_key)
        for step_key, _label in onboarding.SKILL_STEP_DEFS:
            self.assertEqual(states[step_key], "skipped", step_key)
        self.assertEqual(onboarding._map_stage_rank("000050000"),
                         len(onboarding.TASK_STAGE_ORDER))
        self.assertEqual(onboarding._map_stage_rank("102000000"), -1)

    def test_minimap_task_icon_detection_and_completed_task_check(self):
        from web.routes import minimap as r_minimap

        cfg = {"hud_box_manual": [10, 20, 150, 120],
               "hud_box_frame": [300, 200]}
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        frame[20:120, 10:150] = (40, 40, 40)
        frame[60:67, 40:44] = (30, 220, 30)
        with patch.object(r_minimap, "_load_cfg", return_value=cfg):
            self.assertIsNotNone(onboarding._minimap_task_icon(frame))
            frame[60:67, 40:44] = (40, 40, 40)
            self.assertIsNone(onboarding._minimap_task_icon(frame))
        with patch.object(onboarding, "_minimap_task_icon_missing",
                          return_value=True), \
             patch.object(onboarding, "match_accept_buttons",
                          return_value=None), \
             patch.object(onboarding, "match_next_button",
                          return_value=None), \
             patch.object(onboarding, "match_quest_confirm",
                          return_value=None), \
             patch.object(onboarding, "match_book_icon",
                          return_value=None), \
             patch.object(onboarding, "match_step_icon",
                          return_value=None), \
             patch.object(onboarding, "match_task2_marker",
                          return_value=None), \
             patch.object(onboarding, "match_task3_scroll",
                          return_value=None), \
             patch.object(onboarding, "match_task5_icon",
                          return_value=None), \
             patch.object(onboarding, "match_task6_icon",
                          return_value=None), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame):
            self.assertTrue(onboarding._current_task_done_from_minimap(
                "task6", "000040001"))
            self.assertFalse(onboarding._current_task_done_from_minimap(
                "task6", "000040000"))

    def test_focus_game_uses_hid_alt_tab_when_window_cannot_be_restored(self):
        from runtime import botrun

        class FakeSender:
            _started = True

            def __init__(self):
                self.calls = []

            def begin_exclusive(self, _owner):
                return True

            def end_exclusive(self, _owner):
                return True

            def release_all(self):
                self.calls.append(((), False))

            def set_keys(self, names, down, force=False):
                self.calls.append((tuple(names), down))

        sender = FakeSender()
        with patch.object(onboarding.screen.grabber, "window_found", False), \
             patch.object(onboarding.window, "find_game_window",
                          return_value=12345), \
             patch.object(onboarding.window, "bring_to_front",
                          side_effect=[(False, "minimized"),
                                       (False, "minimized"),
                                       (True, "restored")]), \
             patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), \
             patch.object(botrun.game_bot, "sender", sender), \
             patch.object(onboarding.screen.grabber, "stamp", return_value=0), \
             patch.object(onboarding.time, "sleep"):
            self.assertTrue(onboarding._has_game_window())
            onboarding._focus_game()
        self.assertIn((("AltLeft", "Tab"), True), sender.calls)
        self.assertIn((("Tab",), False), sender.calls)

    def test_task3_completes_nina_and_san_flow(self):
        frame, _ = _frame_with_template(onboarding.STEP_ICON_FILE)
        bubble = (0.9, 100, 100, 56, 56, 1.0)
        dialogs = [
            {"next": 2, "accept": 1, "confirm": 0, "task3_toast": False},
            {"next": 1, "accept": 1, "confirm": 1, "task3_toast": True},
            {"next": 1, "accept": 0, "confirm": 1, "task3_toast": True},
        ]
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_current_map_id",
                          return_value="000020000"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding, "_click_icon",
                          return_value="hid") as click_icon, \
             patch.object(onboarding, "_click_task_bubble",
                          return_value="hid") as click_bubble, \
             patch.object(onboarding, "_wait_for_task_bubble",
                          side_effect=[("book", frame, bubble),
                                       ("", frame, None)]), \
             patch.object(onboarding, "_find_task_bubble",
                          return_value=("", None)), \
             patch.object(onboarding, "_click_dialog_until_gone",
                          side_effect=dialogs) as dialog, \
             patch.object(onboarding, "_advance_to_next_map",
                          side_effect=["000020001", "000020000",
                                       "000030000"]) as travel, \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task3")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "task3")
        self.assertEqual(result["step"],
                         "任务 3 已完成，已自动进入下一地图 000030000")
        task3 = next(item for item in result["tasks"]
                     if item["key"] == "task3")
        self.assertEqual(task3["state"], "success")
        click_icon.assert_called_once()
        click_bubble.assert_called_once()
        self.assertEqual(dialog.call_count, 2)
        self.assertEqual(travel.call_count, 3)
        states = {item["key"]: item["state"]
                  for item in result["steps"]}
        self.assertEqual(states["t3_focus"], "success")
        self.assertEqual(states["t3_accept"], "success")
        self.assertEqual(states["t3_enter_house"], "success")
        self.assertEqual(states["t3_talk_san"], "success")
        self.assertEqual(states["t3_return"], "success")
        self.assertEqual(states["t3_finish"], "success")

    def test_task3_without_marker_is_idempotently_complete(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding, "_current_map_id",
                          return_value="000020000"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(frame, None)), \
             patch.object(onboarding, "_find_task_bubble",
                          return_value=("", None)), \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000030000"), \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task3")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["clicks"], 0)
        self.assertEqual(result["step"],
                         "任务 3 已完成，已自动进入下一地图 000030000")

    def test_explicit_travel_dispatches_next_map(self):
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000030000") as advance:
            result = onboarding.run_once("travel")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "travel")
        self.assertEqual(result["step"], "已自动进入下一地图 000030000")
        advance.assert_called_once_with()

    def test_task4_clicks_bubble_and_runs_dialog(self):
        frame, _ = _frame_with_template(onboarding.STEP_ICON_FILE)
        counts = {"next": 2, "accept": 1, "confirm": 0,
                  "task3_toast": False}
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding, "_click_task_bubble",
                          return_value="hid") as click_bubble, \
             patch.object(onboarding, "_wait_for_task_bubble",
                          side_effect=[("icon", frame, (0.9, 1, 1, 56, 56, 1.0)),
                                       ("", frame, None)]), \
             patch.object(onboarding, "_task4_hunt_one_kill",
                          return_value=True), \
             patch.object(onboarding, "_task4_turn_in_at_exit",
                          return_value=True) as turn_in, \
             patch.object(onboarding, "_click_dialog_until_gone",
                          return_value=counts) as dialog, \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task4")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "task4")
        self.assertEqual(result["step"], "任务 4 已自动完成")
        click_bubble.assert_called_once()
        dialog.assert_called_once()
        turn_in.assert_called_once()

    def test_task5_walks_to_robin_and_accepts_quest(self):
        frame, _ = _frame_with_template(onboarding.STEP_ICON_FILE)
        counts = {"next": 2, "accept": 1, "confirm": 0}
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_current_map_id",
                          return_value="000040000"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding, "_task4_walk_to_world") as walk, \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(frame,
                                        (0.95, 300, 350, 56, 56, 1.0))), \
             patch.object(onboarding, "_click_icon",
                          return_value="hid") as click_icon, \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding, "match_next_button",
                          side_effect=[None, (0.98, 1, 1, 20, 20, 1.0)]), \
             patch.object(onboarding, "match_task5_icon", return_value=None), \
             patch.object(onboarding, "_click_dialog_until_gone",
                          return_value=counts) as dialog, \
             patch.object(onboarding, "_run_task5_complete",
                          side_effect=lambda: onboarding._set_step(
                              "t5_finish", "success", "交付对话已完成")) as complete, \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000050000") as advance, \
             patch.object(onboarding, "_scan_new_quest_markers",
                          return_value=[("灯泡", "(200,300)", 0.93)]) as scan, \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task5")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "task5")
        self.assertIn("任务 5 已完成", result["step"])
        self.assertIn("000050000", result["step"])
        self.assertIn("灯泡 (200,300)", result["step"])
        walk.assert_called_once_with(*onboarding.TASK5_NPC_WORLD)
        click_icon.assert_called_once()
        dialog.assert_called_once()
        complete.assert_called_once()
        advance.assert_called_once()
        scan.assert_called_once()

    def test_task6_walks_to_right_npc_and_accepts_quest(self):
        frame, _ = _frame_with_template(onboarding.STEP_ICON_FILE)
        counts = {"next": 1, "accept": 1, "confirm": 0}
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_current_map_id",
                          return_value="000040000"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding, "_task4_walk_to_world") as walk, \
             patch.object(onboarding, "_wait_for_dynamic_match",
                          return_value=(frame,
                                        (0.95, 900, 350, 56, 56, 1.0))), \
             patch.object(onboarding, "_click_icon",
                          return_value="hid") as click_icon, \
             patch.object(onboarding.screen.grabber, "snapshot",
                          return_value=frame), \
             patch.object(onboarding, "match_next_button",
                          side_effect=[None, (0.98, 1, 1, 20, 20, 1.0)]), \
             patch.object(onboarding, "match_task6_icon", return_value=None), \
             patch.object(onboarding, "_click_dialog_until_gone",
                          return_value=counts) as dialog, \
             patch.object(onboarding, "_run_task6_finish",
                          side_effect=lambda: (onboarding._set_step(
                              "t6_finish", "success", "任务 6 完成"),
                              onboarding._state.update({
                                  "done": True,
                                  "step": "任务 6 已完成",
                                  "error": ""}))) as finish, \
             patch.object(onboarding.time, "sleep"):
            result = onboarding.run_once("task6")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["task"], "task6")
        self.assertEqual(result["step"], "任务 6 已完成")
        walk.assert_called_once_with(*onboarding.TASK6_NPC_WORLD)
        click_icon.assert_called_once()
        dialog.assert_called_once()
        finish.assert_called_once()

    def test_task6_hunts_ten_snails_and_returns_to_npc(self):
        with patch.object(onboarding.screen.grabber, "window_found", True), \
             patch.object(onboarding, "_current_map_id",
                          return_value="000040001"), \
             patch.object(onboarding, "_lie_running", return_value=False), \
             patch.object(onboarding, "_focus_game"), \
             patch.object(onboarding.partyinvite,
                          "_uipi_would_block_click", return_value=False), \
             patch.object(onboarding, "_task6_hunt_snails",
                          return_value=10) as hunt, \
             patch.object(onboarding, "_advance_to_next_map",
                          return_value="000040000") as advance, \
             patch.object(onboarding, "_task6_turn_in",
                          return_value={"next": 1, "accept": 0,
                                        "confirm": 1}) as turn_in:
            result = onboarding.run_once("task6")
        self.assertTrue(result["ok"])
        self.assertTrue(result["done"])
        self.assertEqual(result["step"], "任务 6 已完成")
        hunt.assert_called_once_with(10)
        advance.assert_called_once_with(target_map="000040000",
                                        portal_name="west00")
        turn_in.assert_called_once()

    def test_task3_complete_toast_matches_bright_header_only(self):
        raw = cv2.imread(str(onboarding.TASK3_TOAST_FILE),
                         cv2.IMREAD_UNCHANGED)
        template = raw[:, :, :3]
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[663:663 + template.shape[0],
              1013:1013 + template.shape[1]] = template
        match = onboarding.match_task3_complete_toast(frame)
        self.assertIsNotNone(match)
        self.assertGreater(match[0], 0.95)
        self.assertIsNone(onboarding.match_task3_complete_toast(
            np.zeros((768, 1366, 3), dtype=np.uint8)))

    def test_forward_portal_can_select_target_house_map(self):
        with tempfile.TemporaryDirectory(prefix="msfarm-nav-") as root:
            target_dir = Path(root) / "000020000"
            target_dir.mkdir(parents=True)
            (target_dir / "annotations.json").write_text(
                '{"portals":[{"name":"in01","target_map":20001,'
                '"world":[557,94]}, {"name":"out00",'
                '"target_map":30000,"world":[1046,94]}]}',
                encoding="utf-8")
            with patch.object(onboarding.apppaths, "navdata_dir",
                              return_value=Path(root)):
                portal = onboarding._forward_portal(
                    "000020000", target_map="000020001")
        self.assertIsNotNone(portal)
        self.assertEqual(portal["name"], "in01")
        self.assertEqual(portal["target"], "000020001")
        self.assertEqual(portal["world"], (557.0, 94.0))

    def test_routes_and_frontend_are_wired(self):
        app = FastAPI()
        app.include_router(route.router)
        with patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), TestClient(app) as client:
            status = client.get("/api/onboarding/status")
            reset = client.post("/api/onboarding/reset")
            with patch.object(onboarding, "run_once",
                              return_value={"ok": True}) as run:
                ran = client.post("/api/onboarding/run",
                                  json={"task": "task2"})
            self.assertEqual(status.status_code, 200)
            self.assertEqual(reset.status_code, 200)
            self.assertTrue(reset.json()["ok"])
            self.assertEqual(ran.status_code, 200)
            run.assert_called_once_with("task2")

        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        server = (ROOT / "webui" / "server.py").read_text(encoding="utf-8")
        for token in ('id="onboardingBtn"', 'id="onboardingSteps"',
                      'id="onboardingTrace"', '/api/onboarding/run',
                      '/api/onboarding/status', '蜗牛投掷术'):
            self.assertIn(token, html)
        self.assertIn('r_onboarding', server)


class OnboardingDisabledTest(unittest.TestCase):
    def test_disabled_by_default_and_run_is_blocked(self):
        self.assertFalse(onboarding.ENABLED)
        app = FastAPI()
        app.include_router(route.router)
        with patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), TestClient(app) as client:
            self.assertFalse(client.get("/api/onboarding/status").json()["enabled"])
            result = client.post("/api/onboarding/run", json={})
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.json()["ok"])
        self.assertIn("屏蔽", result.json()["msg"])


if __name__ == "__main__":
    unittest.main()
