# -*- coding: utf-8 -*-
"""聊天栏历史采集、去重缓存和在游戏内粘贴发送。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from capture import screen, window
from infra import jsonstore, paths
from inputs import keymap
from runtime import botrun, priority, push_service
from vision.chat import crop_chat_text


HISTORY_LIMIT = 300
HISTORY_VERSION = 7
CACHE_TTL_SECONDS = 60.0
CACHE_MAX_ENTRIES = 256
STABLE_FRAMES = 2
WHITE_TEXT_MIN_CHANNEL = 165
WHITE_TEXT_MAX_CHROMA = 38
WHITE_TEXT_MIN_PIXELS = 24
CHAT_MAX_CHARS = 200
CHAT_KEY_HOLD_MS = 80
CHAT_PASTE_HOLD_SECONDS = 0.08
CHAT_ACTION_GAP_SECONDS = 0.05
_CHAT_INPUT_OWNER = "chat"
_ENTRY_ID = re.compile(r"^[0-9]{16,24}$")
_send_lock = threading.Lock()

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_clipboard_user32 = ctypes.WinDLL("user32", use_last_error=True)
_clipboard_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_clipboard_user32.OpenClipboard.argtypes = [wintypes.HWND]
_clipboard_user32.OpenClipboard.restype = wintypes.BOOL
_clipboard_user32.CloseClipboard.restype = wintypes.BOOL
_clipboard_user32.EmptyClipboard.restype = wintypes.BOOL
_clipboard_user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
_clipboard_user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
_clipboard_user32.GetClipboardData.argtypes = [wintypes.UINT]
_clipboard_user32.GetClipboardData.restype = ctypes.c_void_p
_clipboard_user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
_clipboard_user32.SetClipboardData.restype = ctypes.c_void_p
_clipboard_kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_clipboard_kernel32.GlobalAlloc.restype = ctypes.c_void_p
_clipboard_kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
_clipboard_kernel32.GlobalLock.restype = ctypes.c_void_p
_clipboard_kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
_clipboard_kernel32.GlobalUnlock.restype = wintypes.BOOL
_clipboard_kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
_clipboard_kernel32.GlobalFree.restype = ctypes.c_void_p


class ChatSendError(RuntimeError):
    """聊天发送被前台、挂机或输入出口安全条件阻止。"""

    def __init__(self, message, status_code=409):
        super().__init__(message)
        self.status_code = int(status_code)


def is_target_chat_image(image):
    """只保留灰色消息条上的白色文字，排除彩色系统消息和场景横幅。"""
    if image is None or getattr(image, "ndim", 0) != 3:
        return False
    b, g, r = (int(round(value)) for value in np.median(
        image.reshape(-1, 3), axis=0))
    # 目标样式是约 BGR(127,127,127) 的灰色消息条。粉红普通聊天、
    # 红色/橙黄色横幅和高亮白色横幅都不满足这个窄范围。
    gray_banner = (
        105 <= b <= 150
        and 105 <= g <= 150
        and 105 <= r <= 150
        and max(b, g, r) - min(b, g, r) <= 12
    )
    if not gray_banner:
        return False
    white_pixels = int(np.count_nonzero(_white_text_mask(image)))
    return white_pixels >= WHITE_TEXT_MIN_PIXELS


def _white_text_mask(image):
    pixels = image.astype(np.int16, copy=False)
    minimum = pixels.min(axis=2)
    chroma = pixels.max(axis=2) - minimum
    return (minimum >= WHITE_TEXT_MIN_CHANNEL) & (chroma <= WHITE_TEXT_MAX_CHROMA)


def _text_mask(image):
    """用局部顶帽提取白字，避免半透明背景里的场景运动影响去重。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return ((bright > 45) & _white_text_mask(image)).astype(np.uint8)


def _fingerprint(mask):
    return hashlib.blake2b(memoryview(mask), digest_size=16).digest()


class ChatHistoryService:
    """单后台线程订阅抓屏帧，只把稳定且不重复的聊天截图写入历史。"""

    def __init__(self, history_dir=None, wait_for_frame=None):
        self.history_dir = Path(
            history_dir or (paths.DATA_ROOT / "chat_history"))
        self.index_file = self.history_dir / "history.json"
        self._wait_for_frame = wait_for_frame or screen.grabber.wait_for_frame
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.RLock()
        self._entries = []
        self._fingerprints = OrderedDict()
        self._last_mask = None
        self._last_fp = None
        self._candidate_image = None
        self._candidate_fp = None
        self._stable_frames = 0
        self._last_error = ""
        self._load()

    @property
    def running(self):
        return bool(self._thread and self._thread.is_alive())

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="chat-history", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("chat history thread did not stop")
        self._thread = None

    def _load(self):
        self.history_dir.mkdir(parents=True, exist_ok=True)
        raw = jsonstore.read_json(self.index_file, {})
        try:
            version = int(raw.get("version") or 1) if isinstance(raw, dict) else 1
        except (TypeError, ValueError):
            version = 1
        items = raw.get("entries") if isinstance(raw, dict) else None
        entries = []
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                entry_id = str(item.get("id") or "")
                filename = str(item.get("file") or "")
                if (not _ENTRY_ID.fullmatch(entry_id)
                        or Path(filename).name != filename
                        or not (self.history_dir / filename).is_file()):
                    continue
                try:
                    timestamp = float(item.get("timestamp"))
                except (TypeError, ValueError):
                    continue
                entries.append({
                    "id": entry_id,
                    "file": filename,
                    "timestamp": timestamp,
                    "fingerprint": str(item.get("fingerprint") or ""),
                })
        self._entries = entries[:HISTORY_LIMIT]
        changed = False
        if version < HISTORY_VERSION and self._entries:
            for item in self._entries:
                if version < 2:
                    changed = (
                        self._normalize_legacy_image(item["file"]) or changed)
        if version < HISTORY_VERSION:
            kept = []
            for item in self._entries:
                path = self.history_dir / item["file"]
                image = cv2.imread(str(path))
                if is_target_chat_image(image):
                    kept.append(item)
                    continue
                changed = True
                try:
                    path.unlink()
                except OSError:
                    pass
            self._entries = kept
        if version < 4 and self._entries:
            for item in self._entries:
                changed = (
                    self._tighten_twelve_pixel_image(item["file"]) or changed)
        if version < 6 and self._entries:
            for item in self._entries:
                changed = (
                    self._trim_bottom_two_pixels(item["file"]) or changed)
        if changed or version < HISTORY_VERSION:
            jsonstore.write_json(
                self.index_file,
                {"version": HISTORY_VERSION, "entries": self._entries},
                indent=None,
            )
        now = time.time()
        for item in reversed(self._entries):
            if now - item["timestamp"] > CACHE_TTL_SECONDS:
                continue
            try:
                fp = bytes.fromhex(item["fingerprint"])
            except ValueError:
                continue
            if fp:
                self._fingerprints[fp] = item["timestamp"]
        while len(self._fingerprints) > CACHE_MAX_ENTRIES:
            self._fingerprints.popitem(last=False)

    def _normalize_legacy_image(self, filename):
        """把旧版 1360x46 聊天截图直接收紧为 672x12 文字行。"""
        target = self.history_dir / filename
        image = cv2.imread(str(target))
        if image is None or image.shape[:2] != (46, 1360):
            return False
        # 旧裁剪为 2 倍图：去掉左侧 8px 光标和文字行上下多余背景。
        tightened = image[18:42, 16:1360]
        normalized = cv2.resize(
            tightened, (672, 12), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", normalized)
        if not ok:
            return False
        temporary = target.with_suffix(".png.tmp")
        temporary.write_bytes(encoded.tobytes())
        os.replace(temporary, target)
        return True

    def _tighten_twelve_pixel_image(self, filename):
        """把上一版 672x17 历史图裁成所需的 672x12。"""
        target = self.history_dir / filename
        image = cv2.imread(str(target))
        if image is None or image.shape[:2] != (17, 672):
            return False
        normalized = image[4:16]
        ok, encoded = cv2.imencode(".png", normalized)
        if not ok:
            return False
        temporary = target.with_suffix(".png.tmp")
        temporary.write_bytes(encoded.tobytes())
        os.replace(temporary, target)
        return True

    def _trim_bottom_two_pixels(self, filename):
        """把旧版 672x12 历史图裁掉底部 2px，收紧为 672x10。"""
        target = self.history_dir / filename
        image = cv2.imread(str(target))
        if image is None or image.shape[:2] != (12, 672):
            return False
        trimmed = image[:10]
        ok, encoded = cv2.imencode(".png", trimmed)
        if not ok:
            return False
        temporary = target.with_suffix(".png.tmp")
        temporary.write_bytes(encoded.tobytes())
        os.replace(temporary, target)
        return True

    def _run(self):
        last_seq = 0
        while not self._stop.is_set():
            try:
                item = self._wait_for_frame(last_seq, 0.25)
                if item is None:
                    continue
                seq, frame = item
                last_seq = max(last_seq, int(seq))
                if priority.paused():
                    continue
                self.process_frame(frame, last_seq)
            except Exception as exc:  # noqa: BLE001 后台服务要保留错误并继续监听
                self._last_error = f"{type(exc).__name__}: {exc}"
                print(f"[chat-history] {self._last_error}", flush=True)
                self._stop.wait(0.5)

    def process_frame(self, frame, seq=0):
        """处理一张原始画面；公开给测试和后续识别队列复用。"""
        image = crop_chat_text(frame, scale=1.0)
        if not is_target_chat_image(image):
            self._reset_candidate()
            return None
        mask = _text_mask(image)
        if int(np.count_nonzero(mask)) < 24:
            self._reset_candidate()
            return None
        if self._last_mask is not None and np.array_equal(mask, self._last_mask):
            fp = self._last_fp
        else:
            fp = _fingerprint(mask)
            self._last_mask = mask
            self._last_fp = fp
        if fp == self._candidate_fp:
            self._stable_frames += 1
        else:
            self._candidate_fp = fp
            self._candidate_image = image.copy()
            self._stable_frames = 1
        if self._stable_frames < STABLE_FRAMES:
            return None

        with self._lock:
            self._prune_cache(time.time())
            if fp in self._fingerprints:
                self._reset_candidate()
                return None
            entry = self._accept(self._candidate_image, fp)
            self._reset_candidate()
            return entry

    def _reset_candidate(self):
        self._candidate_fp = None
        self._candidate_image = None
        self._stable_frames = 0

    def _prune_cache(self, now):
        cutoff = now - CACHE_TTL_SECONDS
        while self._fingerprints:
            fp, stamp = next(iter(self._fingerprints.items()))
            if stamp >= cutoff and len(self._fingerprints) <= CACHE_MAX_ENTRIES:
                break
            self._fingerprints.pop(fp)

    def _accept(self, image, fp):
        stamp = time.time()
        entry_id = str(time.time_ns())
        while (self.history_dir / f"{entry_id}.png").exists():
            entry_id = str(int(entry_id) + 1)
        filename = f"{entry_id}.png"
        target = self.history_dir / filename
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("聊天截图编码失败")
        temporary = target.with_suffix(".png.tmp")
        temporary.write_bytes(encoded.tobytes())
        os.replace(temporary, target)
        entry = {
            "id": entry_id,
            "file": filename,
            "timestamp": stamp,
            "fingerprint": fp.hex(),
        }
        entries = [entry] + list(self._entries)
        removed = entries[HISTORY_LIMIT:]
        entries = entries[:HISTORY_LIMIT]
        try:
            jsonstore.write_json(
                self.index_file,
                {"version": HISTORY_VERSION, "entries": entries},
                indent=None,
            )
        except Exception:
            try:
                target.unlink()
            except OSError:
                pass
            raise
        self._entries = entries
        self._fingerprints[fp] = stamp
        self._fingerprints.move_to_end(fp)
        while len(self._fingerprints) > CACHE_MAX_ENTRIES:
            self._fingerprints.popitem(last=False)
        for old in removed:
            try:
                (self.history_dir / old["file"]).unlink()
            except OSError:
                pass
        try:
            push_service.notify_chat()
        except Exception as exc:  # noqa: BLE001 推送失败不能影响聊天历史采集
            print(f"[chat-history] 聊天推送入队失败: {type(exc).__name__}: {exc}",
                  flush=True)
        return entry

    def list_entries(self, limit=80):
        limit = max(1, min(int(limit), HISTORY_LIMIT))
        with self._lock:
            return [
                {
                    "id": item["id"],
                    "timestamp": item["timestamp"],
                }
                for item in self._entries[:limit]
            ]

    def total_count(self):
        with self._lock:
            return len(self._entries)

    def entry_path(self, entry_id):
        entry_id = str(entry_id or "")
        if not _ENTRY_ID.fullmatch(entry_id):
            return None
        with self._lock:
            for item in self._entries:
                if item["id"] == entry_id:
                    path = self.history_dir / item["file"]
                    return path if path.is_file() else None
        return None


def _open_clipboard():
    for _ in range(12):
        if _clipboard_user32.OpenClipboard(None):
            return
        time.sleep(0.01)
    raise OSError("系统剪贴板正在被其他程序占用")


def _read_clipboard_text():
    _open_clipboard()
    try:
        if not _clipboard_user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
            return None
        handle = _clipboard_user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        pointer = _clipboard_kernel32.GlobalLock(handle)
        if not pointer:
            return None
        try:
            return ctypes.wstring_at(pointer)
        finally:
            _clipboard_kernel32.GlobalUnlock(handle)
    finally:
        _clipboard_user32.CloseClipboard()


def _set_clipboard_text(text):
    payload = (str(text) + "\0").encode("utf-16-le")
    _open_clipboard()
    handle = None
    try:
        if not _clipboard_user32.EmptyClipboard():
            raise OSError("清空系统剪贴板失败")
        handle = _clipboard_kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(payload))
        if not handle:
            raise OSError("申请剪贴板内存失败")
        pointer = _clipboard_kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError("锁定剪贴板内存失败")
        try:
            ctypes.memmove(pointer, payload, len(payload))
        finally:
            _clipboard_kernel32.GlobalUnlock(handle)
        if not _clipboard_user32.SetClipboardData(_CF_UNICODETEXT, handle):
            raise OSError("写入系统剪贴板失败")
        handle = None  # 所有权交给系统，不能再 GlobalFree。
    finally:
        if handle:
            _clipboard_kernel32.GlobalFree(handle)
        _clipboard_user32.CloseClipboard()


def _pulse(sender, key, duration_ms, force=False):
    ok, route = sender.pulse(key, duration_ms, force=force)
    if not ok:
        raise ChatSendError(
            getattr(sender, "err", "") or f"发送按键 {key} 失败", 502)
    return route


def _chord(sender, names, hold_seconds=CHAT_PASTE_HOLD_SECONDS):
    ok, route = sender.set_keys(names, True, force=True)
    if not ok:
        raise ChatSendError(
            getattr(sender, "err", "") or "发送组合键失败", 502)
    released = False
    try:
        time.sleep(hold_seconds)
    finally:
        try:
            released, released_route = sender.set_keys(
                names, False, force=True)
            if released:
                route = released_route
        except Exception:
            released = False
    if not released:
        raise ChatSendError(
            getattr(sender, "err", "") or "组合键抬起失败", 502)
    return route


def send_message(text):
    """在游戏中打开对所有人说话，粘贴文本并按回车。"""
    message = str(text if text is not None else "").strip()
    if not message:
        raise ValueError("请输入要发送的文字")
    if len(message) > CHAT_MAX_CHARS:
        raise ValueError(f"单条聊天最多 {CHAT_MAX_CHARS} 个字符")
    if "\r" in message or "\n" in message or "\x00" in message:
        raise ValueError("聊天内容只能有一行")
    if not _send_lock.acquire(blocking=False):
        raise ChatSendError("另一条聊天正在发送，请稍后再试", 409)
    try:
        cfg, _state = botrun.game_bot.snapshot()
        chat_key = str(cfg.get("all_chat_key") or "KeyT")
        if chat_key not in keymap.CODE_VK:
            raise ChatSendError("对所有人说话快捷键无效，请重新设置", 409)
        if priority.paused():
            raise ChatSendError("测谎正在进行，聊天输入已暂停", 409)
        bot = botrun.game_bot
        sender = bot.sender
        paused = False
        exclusive = False
        previous = None
        route = ""

        def release_input_control():
            nonlocal paused, exclusive
            if exclusive:
                sender.end_exclusive(_CHAT_INPUT_OWNER)
                exclusive = False
            if paused:
                bot.end_input_pause(_CHAT_INPUT_OWNER)
                paused = False

        try:
            begin_pause = getattr(bot, "begin_input_pause", None)
            if callable(begin_pause):
                if not begin_pause(_CHAT_INPUT_OWNER):
                    raise ChatSendError("其他操作正在占用输入，请稍后再试", 409)
                paused = True
            begin_exclusive = getattr(sender, "begin_exclusive", None)
            if callable(begin_exclusive):
                if not begin_exclusive(_CHAT_INPUT_OWNER):
                    raise ChatSendError("其他操作正在占用输入，请稍后再试", 409)
                exclusive = True

            ok, focus_message = window.bring_to_front()
            if not ok:
                raise ChatSendError(f"前置游戏窗口失败：{focus_message}", 409)
            if not botrun.game_foreground():
                raise ChatSendError("游戏不在前台，已阻止发送聊天", 409)

            try:
                previous = _read_clipboard_text()
            except OSError:
                previous = None
            _set_clipboard_text(message)

            route = _pulse(sender, chat_key, CHAT_KEY_HOLD_MS, force=True)
            time.sleep(CHAT_ACTION_GAP_SECONDS)
            if not botrun.game_foreground():
                raise ChatSendError("游戏失去前台焦点，已中止聊天", 409)
            route = _chord(sender, ("ControlLeft", "KeyV"))
            time.sleep(CHAT_ACTION_GAP_SECONDS)
            if not botrun.game_foreground():
                raise ChatSendError("游戏失去前台焦点，已中止聊天", 409)
            route = _pulse(sender, "Enter", CHAT_KEY_HOLD_MS, force=True)
            # 回车抬起后立即交还输入，挂机和自动补给从下一决策帧继续。
            release_input_control()
        finally:
            release_input_control()
            if previous is not None:
                try:
                    _set_clipboard_text(previous)
                except OSError:
                    pass
        return {"ok": True, "route": route, "chars": len(message)}
    finally:
        _send_lock.release()


_service = ChatHistoryService()


def start():
    _service.start()


def stop():
    _service.stop()


def history_entries(limit=80):
    return _service.list_entries(limit)


def history_image(entry_id):
    return _service.entry_path(entry_id)


def history_status(limit=80):
    entries = history_entries(limit)
    return {
        "ok": True,
        "running": _service.running,
        "count": _service.total_count(),
        "entries": [
            {
                **item,
                "image": f"/api/chat/history/{item['id']}/image",
            }
            for item in entries
        ],
    }


__all__ = [
    "ChatHistoryService",
    "ChatSendError",
    "history_entries",
    "history_image",
    "history_status",
    "send_message",
    "start",
    "stop",
]
