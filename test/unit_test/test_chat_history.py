"""聊天历史去重与游戏内发送顺序的离线测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TIMESAVER_DATA_DIR",
    tempfile.mkdtemp(prefix="timesaver-chat-runtime-"),
)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))

from runtime import chat  # noqa: E402


def _chat_frame(marker, cursor=False, text_color=(245, 245, 245)):
    frame = np.full((768, 1366, 3), 40, dtype=np.uint8)
    frame[695:718, 0:680] = (127, 127, 127)
    left = 20 + marker * 70
    for offset in range(0, 48, 8):
        frame[705:714, left + offset:left + offset + 2] = text_color
    if cursor:
        frame[696:717, 0:4] = 20
    return frame


class ChatHistoryTest(unittest.TestCase):
    def test_gray_banner_accepts_only_white_text(self):
        cases = (
            ((245, 245, 245), True),
            ((40, 225, 250), False),   # 黄色
            ((230, 170, 210), False),  # 粉色
            ((250, 200, 40), False),   # 蓝色
        )
        for color, expected in cases:
            with self.subTest(color=color):
                image = np.full((10, 672, 3), (127, 127, 127), np.uint8)
                for offset in range(24, 144, 8):
                    image[1:9, offset:offset + 2] = color
                self.assertEqual(
                    chat.is_target_chat_image(image), expected)

    def test_stable_text_changes_are_cached_and_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)

            self.assertIsNone(service.process_frame(_chat_frame(0), 1))
            first = service.process_frame(_chat_frame(0), 2)
            self.assertIsNotNone(first)
            self.assertIsNone(service.process_frame(_chat_frame(0), 3))

            # 左侧光标变化不属于文字前景，不能再新增历史。
            self.assertIsNone(service.process_frame(_chat_frame(0, cursor=True), 4))

            self.assertIsNone(service.process_frame(_chat_frame(1), 5))
            second = service.process_frame(_chat_frame(1), 6)
            self.assertIsNotNone(second)
            self.assertEqual(service.total_count(), 2)
            self.assertTrue(service.entry_path(first["id"]).is_file())
            self.assertTrue(service.entry_path(second["id"]).is_file())

            reopened = chat.ChatHistoryService(history_dir=tmp)
            self.assertEqual(reopened.total_count(), 2)
            self.assertEqual(
                [item["id"] for item in reopened.list_entries()],
                [second["id"], first["id"]],
            )

    def test_solid_color_chat_banners_are_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)
            frame = _chat_frame(0)
            frame[695:718, 0:680] = (17, 189, 237)

            self.assertIsNone(service.process_frame(frame, 1))
            self.assertIsNone(service.process_frame(frame, 2))
            self.assertEqual(service.total_count(), 0)

    def test_pink_regular_chat_is_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)
            frame = _chat_frame(0)
            frame[695:718, 0:680] = (201, 178, 230)

            self.assertIsNone(service.process_frame(frame, 1))
            self.assertIsNone(service.process_frame(frame, 2))
            self.assertEqual(service.total_count(), 0)

    def test_push_runs_only_for_new_deduplicated_chat_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)
            with patch.object(chat.push_service, "notify_chat") as notify_chat:
                service.process_frame(_chat_frame(0), 1)
                service.process_frame(_chat_frame(0), 2)
                service.process_frame(_chat_frame(0), 3)
                service.process_frame(_chat_frame(1), 4)
                service.process_frame(_chat_frame(1), 5)

            self.assertEqual(notify_chat.call_count, 2)

    def test_colored_system_messages_are_not_saved_or_pushed(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)
            with patch.object(chat.push_service, "notify_chat") as notify_chat:
                for marker, color in enumerate((
                    (40, 225, 250),   # 黄色
                    (230, 170, 210),  # 粉色
                    (250, 200, 40),   # 蓝色
                ), start=1):
                    frame = _chat_frame(marker, text_color=color)
                    self.assertIsNone(service.process_frame(frame, marker * 2))
                    self.assertIsNone(service.process_frame(frame, marker * 2 + 1))

            self.assertEqual(service.total_count(), 0)
            notify_chat.assert_not_called()

    def test_dark_transparent_chat_is_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = chat.ChatHistoryService(history_dir=tmp)
            frame = _chat_frame(0)
            phase = np.linspace(0.0, 6.0 * np.pi, 680)
            level = (70.0 + 70.0 * np.sin(phase)).astype(np.uint8)
            frame[695:718, 0:680] = np.stack(
                (level * 0.75, level * 0.85, level), axis=1).astype(np.uint8)

            self.assertIsNone(service.process_frame(frame, 1))
            self.assertIsNone(service.process_frame(frame, 2))
            self.assertEqual(service.total_count(), 0)

    def test_legacy_history_images_are_tightened_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_id = "1700000000000000000"
            filename = f"{entry_id}.png"
            legacy = np.full((46, 1360, 3), (127, 127, 127), dtype=np.uint8)
            legacy[18:40, 30:300] = (245, 245, 245)
            cv2.imwrite(str(root / filename), legacy)
            (root / "history.json").write_text(json.dumps({
                "version": 1,
                "entries": [{
                    "id": entry_id,
                    "file": filename,
                    "timestamp": 1700000000.0,
                    "fingerprint": "00" * 16,
                }],
            }), encoding="utf-8")

            service = chat.ChatHistoryService(history_dir=tmp)

            normalized = cv2.imread(str(root / filename))
            self.assertEqual(normalized.shape, (10, 672, 3))
            self.assertEqual(service.total_count(), 1)
            saved = json.loads((root / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["version"], chat.HISTORY_VERSION)

    def test_previous_17_pixel_history_is_cropped_to_10(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_id = "1700000000000000001"
            filename = f"{entry_id}.png"
            previous = np.full((17, 672, 3), (127, 127, 127), dtype=np.uint8)
            previous[5:14, 40:120] = (245, 245, 245)
            cv2.imwrite(str(root / filename), previous)
            (root / "history.json").write_text(json.dumps({
                "version": 3,
                "entries": [{
                    "id": entry_id,
                    "file": filename,
                    "timestamp": 1700000000.0,
                    "fingerprint": "00" * 16,
                }],
            }), encoding="utf-8")

            chat.ChatHistoryService(history_dir=tmp)

            tightened = cv2.imread(str(root / filename))
            self.assertEqual(tightened.shape, (10, 672, 3))

    def test_previous_12_pixel_history_loses_bottom_two_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_id = "1700000000000000002"
            filename = f"{entry_id}.png"
            previous = np.full((12, 672, 3), (127, 127, 127), dtype=np.uint8)
            previous[:9, 40:120] = (245, 245, 245)
            previous[10:, 40:120] = (10, 10, 10)
            cv2.imwrite(str(root / filename), previous)
            (root / "history.json").write_text(json.dumps({
                "version": 5,
                "entries": [{
                    "id": entry_id,
                    "file": filename,
                    "timestamp": 1700000000.0,
                    "fingerprint": "00" * 16,
                }],
            }), encoding="utf-8")

            chat.ChatHistoryService(history_dir=tmp)

            trimmed = cv2.imread(str(root / filename))
            self.assertEqual(trimmed.shape, (10, 672, 3))
            np.testing.assert_array_equal(trimmed, previous[:10])

    def test_old_colored_history_is_removed_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_id = "1700000000000000003"
            filename = f"{entry_id}.png"
            previous = np.full((10, 672, 3), (127, 127, 127), dtype=np.uint8)
            previous[1:9, 40:120] = (40, 225, 250)
            cv2.imwrite(str(root / filename), previous)
            (root / "history.json").write_text(json.dumps({
                "version": 6,
                "entries": [{
                    "id": entry_id,
                    "file": filename,
                    "timestamp": 1700000000.0,
                    "fingerprint": "00" * 16,
                }],
            }), encoding="utf-8")

            service = chat.ChatHistoryService(history_dir=tmp)

            self.assertEqual(service.total_count(), 0)
            self.assertFalse((root / filename).exists())

    def test_send_uses_shortcut_paste_and_enter_in_order(self):
        events = []

        class FakeSender:
            err = ""

            def begin_exclusive(self, owner):
                events.append(("sender-begin", owner))
                return True

            def end_exclusive(self, owner):
                events.append(("sender-end", owner))
                return True

            def pulse(self, key, ms, force=False):
                events.append(("pulse", key, ms, bool(force)))
                return True, "hid"

            def set_keys(self, names, down, force=False):
                events.append(("keys", tuple(names), bool(down), bool(force)))
                return True, "hid"

        sender = FakeSender()
        fake_bot = SimpleNamespace(
            snapshot=lambda: ({
                "on": True,
                "auto_supplies": True,
                "all_chat_key": "KeyT",
            }, {}),
            sender=sender,
            begin_input_pause=lambda owner: events.append(
                ("bot-pause", owner)) or True,
            end_input_pause=lambda owner: events.append(
                ("bot-resume", owner)) or True,
        )
        with (
            patch.object(chat.botrun, "game_bot", fake_bot),
            patch.object(chat.botrun, "game_foreground", return_value=True),
            patch.object(chat.window, "bring_to_front", return_value=(True, "")),
            patch.object(chat.priority, "paused", return_value=False),
            patch.object(chat, "_read_clipboard_text", return_value="old text"),
            patch.object(
                chat, "_set_clipboard_text",
                side_effect=lambda text: events.append(("clipboard", text))),
            patch.object(chat.time, "sleep"),
        ):
            result = chat.send_message("hello")

        self.assertTrue(result["ok"])
        self.assertEqual(events, [
            ("bot-pause", "chat"),
            ("sender-begin", "chat"),
            ("clipboard", "hello"),
            ("pulse", "KeyT", 80, True),
            ("keys", ("ControlLeft", "KeyV"), True, True),
            ("keys", ("ControlLeft", "KeyV"), False, True),
            ("pulse", "Enter", 80, True),
            ("sender-end", "chat"),
            ("bot-resume", "chat"),
            ("clipboard", "old text"),
        ])

    def test_pause_failure_leaves_bot_and_sender_released(self):
        released = []

        class FakeSender:
            err = ""

            def begin_exclusive(self, owner):
                return False

            def end_exclusive(self, owner):
                released.append(("sender", owner))

        fake_bot = SimpleNamespace(
            snapshot=lambda: ({"on": True, "all_chat_key": "KeyT"}, {}),
            sender=FakeSender(),
            begin_input_pause=lambda owner: True,
            end_input_pause=lambda owner: released.append(("bot", owner)),
        )
        with (
            patch.object(chat.botrun, "game_bot", fake_bot),
            patch.object(chat.priority, "paused", return_value=False),
        ):
            with self.assertRaises(chat.ChatSendError):
                chat.send_message("hello")
        self.assertEqual(released, [("bot", "chat")])


if __name__ == "__main__":
    unittest.main()
