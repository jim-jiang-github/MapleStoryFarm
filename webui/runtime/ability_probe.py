# -*- coding: utf-8 -*-
"""Startup state machine for reading the character-ability panel.

The panel must be opened by us, its two movement values must be read, and the
same shortcut must then close it.  Success is reported only after the closed
state has been seen on fresh frames.  An already-open panel is closed first so
the start sequence still performs its own open -> read -> close cycle.
"""
from __future__ import annotations

import time

from vision import ability_panel


FRAME_WAIT_S = 0.15
OPEN_RETRY_S = 1.0
OPEN_TIMEOUT_S = 4.0
VALUE_TIMEOUT_S = 2.5
CLOSE_RETRY_S = 1.0
CLOSE_TIMEOUT_S = 5.0
CLOSED_CONFIRM_FRAMES = 2


def _running(message, **extra):
    return {"state": "running", "message": message, **extra}


def _error(message):
    return {"state": "error", "message": message}


def _done(metrics):
    return {"state": "done", "message": "能力面板已读取并关闭",
            "metrics": dict(metrics)}


class AbilityPanelProbe:
    """Consume fresh frames and drive the ability-panel shortcut sequence."""

    def __init__(self, frame_waiter, foreground,
                 reader=ability_panel.read_ability_panel,
                 clock=time.monotonic):
        self._wait_frame = frame_waiter
        self._foreground = foreground
        self._reader = reader
        self._clock = clock
        self._clear("idle")

    def _clear(self, phase):
        self._phase = phase
        self._last_seq = 0
        self._next_action_at = 0.0
        self._open_deadline = None
        self._value_deadline = None
        self._close_deadline = None
        self._closed_streak = 0
        self._close_sent = False
        self._metrics = None
        self._error_after_close = ""
        self._abort_sent = False

    def begin(self):
        self._clear("ensure_closed")

    def active(self):
        return self._phase not in ("idle", "done", "error")

    def _fresh_observation(self):
        try:
            item = self._wait_frame(self._last_seq, FRAME_WAIT_S)
        except Exception:  # noqa: BLE001
            return None
        if not item:
            return None
        try:
            seq, frame = item
        except (TypeError, ValueError):
            return None
        self._last_seq = int(seq)
        try:
            return self._reader(frame)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _tap(tap, key):
        try:
            return bool(tap(key))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _metrics_ready(observed):
        return bool(
            observed
            and observed.get("move_speed") is not None
            and observed.get("jump_power") is not None
            and observed.get("move_speed_percent")
            and observed.get("jump_power_percent"))

    @staticmethod
    def _normalise_metrics(observed):
        return {
            "move_speed": int(observed["move_speed"]),
            "move_speed_percent": True,
            "jump_power": int(observed["jump_power"]),
            "jump_power_percent": True,
            "confidence": float(observed.get("confidence") or 0.0),
            "panel_box": list(observed.get("box") or []),
        }

    def _start_close(self, now, tap, key):
        self._phase = "closing"
        self._closed_streak = 0
        self._close_sent = False
        self._close_deadline = now + CLOSE_TIMEOUT_S
        if self._tap(tap, key):
            self._close_sent = True
            self._next_action_at = now + CLOSE_RETRY_S

    def step(self, tap, key):
        if self._phase in ("idle", "done", "error"):
            if self._phase == "done":
                return _done(self._metrics or {})
            if self._phase == "error":
                return _error(self._error_after_close)
            return _running("能力面板读取尚未启动")
        key = str(key or "").strip()
        if not key:
            self._phase = "error"
            self._error_after_close = "能力面板快捷键未配置"
            return _error(self._error_after_close)
        if not self._foreground():
            return _running("等待游戏窗口回到前台")

        observed = self._fresh_observation()
        if observed is None:
            return _running("等待能力面板画面更新")
        now = self._clock()
        found = bool(observed.get("found"))

        if self._phase == "ensure_closed":
            if not found:
                self._closed_streak += 1
                if self._closed_streak >= CLOSED_CONFIRM_FRAMES:
                    self._phase = "opening"
                    self._closed_streak = 0
                    self._next_action_at = now
                return _running("已确认能力面板关闭，准备打开")
            self._closed_streak = 0
            if now >= self._next_action_at:
                if self._tap(tap, key):
                    self._next_action_at = now + CLOSE_RETRY_S
            return _running("先关闭启动前已经打开的能力面板")

        if self._phase == "opening":
            if found:
                self._open_deadline = None
                if self._metrics_ready(observed):
                    self._metrics = self._normalise_metrics(observed)
                    self._start_close(now, tap, key)
                    return _running(
                        f"已读取移动速度 {self._metrics['move_speed']}% / "
                        f"跳跃力 {self._metrics['jump_power']}%，正在关闭面板",
                        metrics=dict(self._metrics))
                if self._value_deadline is None:
                    self._value_deadline = now + VALUE_TIMEOUT_S
                if now >= self._value_deadline:
                    self._error_after_close = (
                        "能力面板已打开，但未识别到移动速度和跳跃力")
                    self._start_close(now, tap, key)
                    return _running("读取失败，正在关闭能力面板")
                return _running("已打开能力面板，正在读取数值")

            self._value_deadline = None
            if self._open_deadline is None:
                self._open_deadline = now + OPEN_TIMEOUT_S
            if now >= self._next_action_at:
                if self._tap(tap, key):
                    self._next_action_at = now + OPEN_RETRY_S
            if now >= self._open_deadline:
                self._phase = "error"
                self._error_after_close = "未能确认能力面板已经打开"
                return _error(self._error_after_close)
            return _running("正在按快捷键打开能力面板")

        if self._phase == "closing":
            if not found:
                if not self._close_sent:
                    # The panel disappeared before our close press took effect.
                    # Re-open and read it again so success still means this run
                    # completed its own open -> read -> close cycle.
                    last_seq = self._last_seq
                    self._clear("opening")
                    self._last_seq = last_seq
                    return _running("能力面板提前关闭，重新打开读取")
                self._closed_streak += 1
                if self._closed_streak < CLOSED_CONFIRM_FRAMES:
                    return _running("正在确认能力面板关闭")
                if self._error_after_close:
                    self._phase = "error"
                    return _error(self._error_after_close)
                self._phase = "done"
                return _done(self._metrics or {})

            self._closed_streak = 0
            if not self._close_sent or now >= self._next_action_at:
                if self._tap(tap, key):
                    self._close_sent = True
                    self._next_action_at = now + CLOSE_RETRY_S
            if now >= self._close_deadline:
                self._phase = "error"
                self._error_after_close = "能力面板无法确认关闭"
                return _error(self._error_after_close)
            return _running("能力面板仍打开，正在重试关闭")

        self._phase = "error"
        self._error_after_close = "能力面板读取状态异常"
        return _error(self._error_after_close)

    def abort_step(self, tap, key):
        """Close a panel left open when the user stops the bot mid-sequence."""
        if self._phase in ("idle", "done", "error"):
            if self._phase == "done":
                self._clear("idle")
            return {"state": "idle"}
        if not self._foreground():
            return _running("停止挂机，等待游戏窗口回到前台关闭能力面板")
        observed = self._fresh_observation()
        if observed is None:
            return _running("停止挂机，等待画面确认能力面板关闭")
        now = self._clock()
        if observed.get("found"):
            self._closed_streak = 0
            if not self._abort_sent or now >= self._next_action_at:
                if self._tap(tap, str(key or "").strip()):
                    self._abort_sent = True
                    self._next_action_at = now + CLOSE_RETRY_S
            return _running("停止挂机，正在关闭能力面板")
        if self._abort_sent:
            self._closed_streak += 1
            if self._closed_streak < CLOSED_CONFIRM_FRAMES:
                return _running("停止挂机，正在确认能力面板关闭")
        self._clear("idle")
        return {"state": "idle"}


__all__ = ["AbilityPanelProbe"]
