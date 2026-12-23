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
os.environ.setdefault("MAPLE_DATA_DIR", TEST_DATA.name)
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
        self.assertEqual(states, {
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
        states = {step["key"]: step["state"] for step in result["steps"]}
        self.assertEqual(states, {
            "focus": "success",
            "base": "skipped",
            "icon": "success",
            "next": "success",
            "accept": "success",
            "confirm": "success",
            "book_icon": "skipped",
            "book_next": "skipped",
            "book_finish": "success",
            "finish": "success",
        })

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
        self.assertEqual(states, {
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
        self.assertEqual(set(tasks), {"task1"})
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
        self.assertEqual(states, {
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

    def test_routes_and_frontend_are_wired(self):
        app = FastAPI()
        app.include_router(route.router)
        with patch.object(onboarding.partyinvite, "input_route",
                          return_value="hid"), TestClient(app) as client:
            status = client.get("/api/onboarding/status")
            reset = client.post("/api/onboarding/reset")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(reset.status_code, 200)
            self.assertTrue(reset.json()["ok"])

        html = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        server = (ROOT / "webui" / "server.py").read_text(encoding="utf-8")
        for token in ('id="onboardingBtn"', 'id="onboardingSteps"',
                      'id="onboardingTrace"', '/api/onboarding/run',
                      '/api/onboarding/status'):
            self.assertIn(token, html)
        self.assertIn('r_onboarding', server)


if __name__ == "__main__":
    unittest.main()
