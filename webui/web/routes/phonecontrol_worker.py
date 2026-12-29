# -*- coding: utf-8 -*-
"""手机鼠标输入的工作队列，供 WebSocket 和 WebRTC 共用。"""
import asyncio
from collections import deque
from contextlib import suppress

from runtime import phonecontrol


CURSOR_SYNC_DELAY_S = 0.06


def _merge_relative_move(pending, dx, dy):
    """HID 发送期间积压的滑动要累计，不能只保留最后一小段位移。"""
    if pending is None:
        return dx, dy
    try:
        return float(pending[0]) + float(dx), float(pending[1]) + float(dy)
    except (TypeError, ValueError):
        return dx, dy


def _event_seq(data):
    try:
        return int(data.get("seq")) if data.get("seq") is not None else None
    except (TypeError, ValueError):
        return None


class PhoneControlWorker:
    """串行执行手机输入；新位移覆盖旧位移，不堆积陈旧事件。

    事件带客户端递增序号。WebRTC 的不可靠移动通道可能乱序或迟到，
    旧序号直接丢弃，避免松手后又被旧移动拉走。
    """

    def __init__(self, send_json):
        self._send_json = send_json
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._latest_move = None
        self._latest_move_rel = None
        self._keyboard_queue = deque()
        self._type_queue = deque()
        self._button_queue = deque()
        self._taps = deque()
        self._closed = False
        self._keyboard_owned = False
        self._button_owned = False
        self._last_seq = None
        self._cursor_sync_task = None
        self._last_move_error = ""
        self._last_move_error_at = 0.0
        self._task = asyncio.create_task(self._run())

    @property
    def closed(self):
        return self._closed

    def submit(self, data):
        if self._closed or not isinstance(data, dict):
            return
        seq = _event_seq(data)
        if seq is not None:
            if self._last_seq is not None and seq <= self._last_seq:
                return
            self._last_seq = seq
        kind = data.get("type")
        if kind == "move":
            self._latest_move = (data.get("x"), data.get("y"))
            self._latest_move_rel = None
            self._wake.set()
        elif kind == "move_rel":
            self._latest_move = None
            self._latest_move_rel = _merge_relative_move(
                self._latest_move_rel, data.get("dx"), data.get("dy"))
            self._wake.set()
        elif kind == "tap":
            # 点击本身会占用输入锁，尚未执行的移动可以直接丢弃。
            self._latest_move = None
            self._latest_move_rel = None
            point = None
            if data.get("x") is not None and data.get("y") is not None:
                point = (data.get("x"), data.get("y"))
            self._taps.append((point, data.get("button", "left")))
            self._wake.set()
        elif kind == "button":
            down = bool(data.get("down"))
            point = None
            if data.get("x") is not None and data.get("y") is not None:
                point = (data.get("x"), data.get("y"))
            # 按下前丢弃旧位移，避免长按开始后被之前的滑动带偏；
            # 松手前保留排队中的最终位置，让释放发生在手指抬起处。
            if down:
                self._latest_move = None
                self._latest_move_rel = None
            self._button_queue.append((down, data.get("button", "left"), point))
            self._wake.set()
        elif kind == "keyboard":
            raw = data.get("keys")
            if not isinstance(raw, list):
                raw = []
            self._keyboard_queue.append(tuple(str(name) for name in raw[:8]))
            self._wake.set()
        elif kind == "type":
            self._type_queue.append(str(data.get("text") or "")[:128])
            self._wake.set()
        elif kind == "cursor_sync":
            self._schedule_cursor_sync(data)

    def submit_move_abs(self, seq, x, y):
        """WebRTC 不可靠通道发来的归一化绝对位置。"""
        self.submit({"type": "move", "x": x, "y": y, "seq": seq})

    async def _emit(self, payload):
        try:
            await self._send_json(payload)
        except Exception:  # noqa: BLE001 连接断开不能影响输入队列清理
            pass

    async def _publish_cursor(self, delay, request_id=None):
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            point = await asyncio.to_thread(phonecontrol.cursor_position)
            if point and not self._closed:
                payload = {
                    "type": "cursor",
                    "x": point["x"],
                    "y": point["y"],
                    "target": point.get("target", ""),
                    "controllable": bool(point.get("controllable", True)),
                }
                if request_id is not None:
                    payload["id"] = request_id
                await self._emit(payload)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 光标校正失败不影响鼠标控制
            pass

    def _schedule_cursor_sync(self, data):
        if self._closed:
            return
        delay = CURSOR_SYNC_DELAY_S
        raw_delay = data.get("delay_ms")
        try:
            if raw_delay is not None:
                delay = max(0.0, min(0.5, float(raw_delay) / 1000.0))
        except (TypeError, ValueError):
            pass
        if self._cursor_sync_task is not None and not self._cursor_sync_task.done():
            self._cursor_sync_task.cancel()
        self._cursor_sync_task = asyncio.create_task(
            self._publish_cursor(delay, data.get("id")))

    async def _run(self):
        async def report_error(result):
            if result.get("ok") is not False:
                self._last_move_error = ""
                return
            # 滑动失败时前端会按帧持续发送位移；相同错误只提示一次，
            # 否则接口虽快，手机端仍会被连续弹窗拖慢。
            message = str(result.get("msg") or "")
            now = self._loop.time()
            if (message != self._last_move_error
                    or now - self._last_move_error_at >= 2.0):
                self._last_move_error = message
                self._last_move_error_at = now
                await self._emit(result)

        async def run_button_event():
            down, button, point = self._button_queue.popleft()
            if down:
                self._button_owned = True
            try:
                result = await asyncio.to_thread(
                    phonecontrol.set_mouse_button, down, button,
                    point[0] if point else None, point[1] if point else None)
            except ValueError as e:
                result = {"ok": False, "msg": str(e)}
            if not down and result.get("ok") is not False:
                self._button_owned = False
            if result.get("ok") is False:
                await report_error({"scope": "mouse", **result})
            if self._button_queue:
                self._wake.set()

        while not self._closed:
            await self._wake.wait()
            self._wake.clear()
            if self._closed:
                return

            if self._keyboard_queue:
                keys = self._keyboard_queue.popleft()
                try:
                    result = await asyncio.to_thread(phonecontrol.set_keys, keys)
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                self._keyboard_owned = True
                if result.get("ok") is False:
                    await report_error({"scope": "keyboard", **result})
                if self._keyboard_queue:
                    self._wake.set()
                continue

            if self._type_queue:
                text = self._type_queue.popleft()
                try:
                    result = await asyncio.to_thread(
                        phonecontrol.type_text, text)
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                if result.get("ok") is False:
                    await report_error({"scope": "keyboard", **result})
                if self._type_queue:
                    self._wake.set()
                continue

            # 按下必须早于后续移动；松手则排在最后一个移动之后。
            if self._button_queue and self._button_queue[0][0]:
                await run_button_event()
                continue

            if self._taps:
                point, button = self._taps.popleft()
                try:
                    if point is None:
                        result = await asyncio.to_thread(
                            phonecontrol.click, button)
                    else:
                        result = await asyncio.to_thread(
                            phonecontrol.tap, point[0], point[1], button)
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                await self._emit(result)
                continue

            delta, self._latest_move_rel = self._latest_move_rel, None
            if delta is not None:
                try:
                    result = await asyncio.to_thread(
                        phonecontrol.move_relative, delta[0], delta[1])
                except ValueError as e:
                    result = {"ok": False, "msg": str(e)}
                await report_error(result)
                continue

            point, self._latest_move = self._latest_move, None
            if point is None:
                if self._button_queue:
                    await run_button_event()
                continue
            try:
                result = await asyncio.to_thread(
                    phonecontrol.move, point[0], point[1])
            except ValueError as e:
                result = {"ok": False, "msg": str(e)}
            await report_error(result)
            if self._button_queue:
                await run_button_event()

    async def close(self):
        if self._closed:
            return
        self._closed = True
        self._wake.set()
        if self._cursor_sync_task is not None and not self._cursor_sync_task.done():
            self._cursor_sync_task.cancel()
        self._task.cancel()
        if self._cursor_sync_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await self._cursor_sync_task
        with suppress(asyncio.CancelledError, Exception):
            await self._task
        if self._button_owned or self._button_queue:
            self._button_owned = False
            self._button_queue.clear()
            with suppress(Exception):
                await asyncio.to_thread(
                    phonecontrol.set_mouse_button, False)
        if self._keyboard_owned:
            self._keyboard_owned = False
            with suppress(Exception):
                await asyncio.to_thread(phonecontrol.set_keys, ())
