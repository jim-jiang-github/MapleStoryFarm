# -*- coding: utf-8 -*-
"""Bark 推送：测谎开始和新的目标聊天消息分别由开关控制。"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request
from pathlib import Path

from infra import jsonstore, paths


BARK_ENDPOINT = "https://api.day.app/push"
QUEUE_LIMIT = 64
REQUEST_TIMEOUT_SECONDS = 4.0


def _post_json(url, payload, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(getattr(response, "status", 200) or 200)


class BarkPushService:
    def __init__(self, conf_file=None, transport=None, endpoint=None):
        self.conf_file = Path(conf_file or (paths.DATA_ROOT / "pushconf.json"))
        self.endpoint = str(endpoint or BARK_ENDPOINT)
        self._transport = transport or _post_json
        self._lock = threading.RLock()
        self._queue = queue.Queue(maxsize=QUEUE_LIMIT)
        self._stop = threading.Event()
        self._thread = None
        self._cfg = self._load()
        self._runtime = {
            "last_event": "",
            "last_ok": None,
            "last_error": "",
            "last_time": 0.0,
        }

    def _load(self):
        raw = jsonstore.read_json(self.conf_file, {}) or {}
        if not isinstance(raw, dict):
            raw = {}
        key = str(raw.get("bark_key") or "").strip()
        return {
            "bark_key": key,
            "push_lie": bool(raw.get("push_lie", False)),
            "push_chat": bool(raw.get("push_chat", False)),
        }

    def snapshot(self):
        with self._lock:
            cfg = dict(self._cfg)
            runtime = dict(self._runtime)
        return {
            "ok": True,
            "cfg": cfg,
            "status": {
                **runtime,
                "running": bool(self._thread and self._thread.is_alive()),
                "queue_size": self._queue.qsize(),
            },
        }

    def configure(self, patch):
        patch = dict(patch or {})
        with self._lock:
            updated = dict(self._cfg)
            if "bark_key" in patch:
                key = str(patch.get("bark_key") or "").strip()
                if len(key) > 128 or any(char.isspace() for char in key):
                    raise ValueError("Bark Device Key 格式无效")
                updated["bark_key"] = key
            if "push_lie" in patch:
                updated["push_lie"] = bool(patch.get("push_lie"))
            if "push_chat" in patch:
                updated["push_chat"] = bool(patch.get("push_chat"))
            jsonstore.write_json(self.conf_file, updated, indent=None)
            self._cfg = updated
        return self.snapshot()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="bark-push", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=REQUEST_TIMEOUT_SECONDS + 3.0)
            if thread.is_alive():
                raise RuntimeError("bark push thread did not stop")
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            self._deliver(item)

    def _deliver(self, item):
        payload = {
            "device_key": item["device_key"],
            "title": item["title"],
            "body": item["body"],
            "group": "TimeSaver",
        }
        ok = False
        error = ""
        try:
            status = int(self._transport(
                self.endpoint, payload, REQUEST_TIMEOUT_SECONDS))
            ok = 200 <= status < 300
            if not ok:
                error = f"Bark 返回 HTTP {status}"
        except Exception as exc:  # noqa: BLE001 网络错误只记录在推送状态里
            error = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._runtime.update({
                "last_event": item["event"],
                "last_ok": ok,
                "last_error": error,
                "last_time": time.time(),
            })

    def notify(self, event, title, body):
        with self._lock:
            cfg = dict(self._cfg)
        toggle = {"lie": "push_lie", "chat": "push_chat"}.get(event)
        if not toggle or not cfg.get("bark_key") or not cfg.get(toggle):
            return False
        item = {
            "event": event,
            "device_key": cfg["bark_key"],
            "title": str(title),
            "body": str(body),
        }
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(item)
        return True

    def notify_lie(self, reason="测谎开始"):
        return self.notify(
            "lie", "测谎提醒", f"测谎开始：{str(reason or '').strip()}")

    def notify_chat(self):
        return self.notify("chat", "游戏聊天", "收到一条新的聊天消息")


_service = BarkPushService()


def start():
    _service.start()


def stop():
    _service.stop()


def status():
    return _service.snapshot()


def configure(patch):
    return _service.configure(patch)


def notify_lie(reason="测谎开始"):
    return _service.notify_lie(reason)


def notify_chat():
    return _service.notify_chat()


__all__ = [
    "BarkPushService",
    "configure",
    "notify_chat",
    "notify_lie",
    "start",
    "status",
    "stop",
]
