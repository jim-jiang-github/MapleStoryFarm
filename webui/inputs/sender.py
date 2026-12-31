# -*- coding: utf-8 -*-
"""全局键鼠出口：挂机、测谎、组队、升级共用同一份选择。"""
from __future__ import annotations

import threading
import time

from inputs import sendinput
from inputs.screen_geometry import (
    hid_mouse_coords,
    hid_mouse_delta,
    point_in_rect,
    primary_monitor_rect,
)


class Sender:
    """把键盘和鼠标事件发出去。

    hid  = CH9329F（串口转 USB HID），严格使用硬件，不会偷偷降级。
    soft = 软件输入，要求服务以管理员权限运行才能稳定写入提权游戏。
    auto = 有 CH9329 时用硬件，没有或运行中掉线时回落到软件。

    界面选中的出口会统一控制挂机、测谎、组队、升级等自动化操作。自动解锁
    期间可用 begin_exclusive 独占出口，其他来源的按下和鼠标操作会被拦住，
    松开操作和 release_all 仍放行，解锁结束后自动恢复。
    """

    RETRY_SEC = 5.0
    RETRY_MAX_SEC = 60.0

    def __init__(self, mode="auto", port="", defer_start=False):
        self._lock = threading.Lock()
        self.mode = mode
        self.req_port = port or ""
        self.hid = None
        self.err = ""
        self._next_try = 0.0
        self._wait = self.RETRY_SEC
        self._retry_thread = None
        self._retry_stop = threading.Event()
        self._started = False
        self._exclusive_lock = threading.RLock()
        self._exclusive_owner = ""
        if not defer_start:
            self.start()

    def start(self):
        if self._started:
            return
        self._retry_stop.clear()
        self._apply(self.mode, self.req_port)
        self._started = True
        self._start_retry()

    def close(self):
        self._retry_stop.set()
        if self._retry_thread is not None:
            self._retry_thread.join(timeout=10)
            if self._retry_thread.is_alive():
                raise RuntimeError("input retry thread did not stop")
            self._retry_thread = None
        with self._lock:
            if self.hid is not None:
                self.hid.close()
                self.hid = None
            self._started = False

    # ---- 硬件 ----
    def _open_hid(self):
        from inputs import hid as hidinput
        p = self.req_port or hidinput.find_port()
        if not p:
            raise hidinput.HidUnavailable("没有串口应答 CH9329（小板没插？驱动没装？）")
        k = hidinput.HidKeyboard(p)
        try:
            k.info()
        except Exception:
            k.close()
            raise
        return k

    def _apply(self, mode, port):
        with self._lock:
            if self.hid is not None:
                try:
                    self.hid.close()
                except Exception:  # noqa: BLE001
                    pass
                self.hid = None
            self.mode, self.req_port = mode, port or ""
            self.err = ""
            self._wait = self.RETRY_SEC
            self._next_try = time.time() + self.RETRY_SEC
            if mode == "soft":
                return
            try:
                self.hid = self._open_hid()
                self.err = ""
            except Exception as e:  # noqa: BLE001
                self.err = str(e)

    def _start_retry(self):
        if self._retry_thread is not None and self._retry_thread.is_alive():
            return
        self._retry_thread = threading.Thread(
            target=self._retry_loop, daemon=True, name="hid-retry")
        self._retry_thread.start()

    def _backoff(self):
        self._next_try = time.time() + self._wait
        self._wait = min(self.RETRY_MAX_SEC, self._wait * 1.7)

    def _retry_loop(self):
        """在后台补连硬件，不阻塞按键和鼠标路径。"""
        while not self._retry_stop.wait(0.5):
            if self.mode not in ("auto", "hid"):
                continue
            if self.hid is not None:
                if not self._hid_alive(self.hid):
                    self._drop_hid(self.err or "CH9329 已断开")
                else:
                    continue
            if time.time() < self._next_try:
                continue
            try:
                k = self._open_hid()
            except Exception as e:  # noqa: BLE001
                self.err = str(e)
                self._backoff()
                continue
            with self._lock:
                if self.mode not in ("auto", "hid"):
                    keep = False
                elif self.hid is None:
                    self.hid, self.err = k, ""
                    self._wait = self.RETRY_SEC
                    keep = True
                else:
                    keep = False
                if not keep:
                    try:
                        k.close()
                    except Exception:  # noqa: BLE001
                        pass

    def begin_exclusive(self, owner):
        """暂停其他自动输入；同一所有者可重入，其他所有者会失败。"""
        owner = str(owner or "").strip()
        if not owner:
            raise ValueError("输入独占必须有所有者")
        with self._exclusive_lock:
            if self._exclusive_owner and self._exclusive_owner != owner:
                return False
            self._exclusive_owner = owner
            return True

    def end_exclusive(self, owner):
        """释放自动输入独占；只允许释放自己持有的独占。"""
        with self._exclusive_lock:
            if self._exclusive_owner == str(owner or ""):
                self._exclusive_owner = ""
                return True
            return False

    def _exclusive_block_message(self, *, mouse=False):
        noun = "自动鼠标" if mouse else "自动输入"
        owner = self._exclusive_owner
        if owner == "autounlock":
            return f"{noun}已暂停：正在解锁屏幕"
        if owner == "chat":
            return f"{noun}已暂停：正在发送聊天"
        return f"{noun}已暂停：{owner or '其他操作'}正在使用输入"

    def configure(self, mode, port):
        """切换出口；配置没变时不重连串口。"""
        port = port or ""
        if not self._started:
            self.mode, self.req_port = mode, port
            return True
        if mode == self.mode and port == self.req_port:
            return False
        self._apply(mode, port)
        return True

    @staticmethod
    def _hid_alive(k):
        value = getattr(k, "alive", True)
        try:
            return bool(value() if callable(value) else value)
        except Exception:  # noqa: BLE001
            return False

    def active_route(self):
        """当前实际出口。严格模式不会因硬件在线状态改变用户选择。"""
        if self.mode == "soft":
            return "soft"
        if self.hid is not None and self._hid_alive(self.hid):
            return "hid"
        if self.mode == "hid":
            return "hid"
        return "soft"

    def hardware_ready(self):
        """CH9329 串口当前确实可用（不是仅配置成 hid 模式）。"""
        return self.hid is not None and self._hid_alive(self.hid)

    def _drop_hid(self, error):
        k = self.hid
        with self._lock:
            self.hid = None
            self.err = str(error)
            self._wait = self.RETRY_SEC
            self._next_try = time.time() + self.RETRY_SEC
        if k is not None:
            try:
                k.close()
            except Exception:  # noqa: BLE001
                pass

    def _hid_keys(self, names, down, force=False):
        k = self.hid
        if k is None or not self._hid_alive(k):
            message = self.err or "CH9329 不可用，请检查串口和硬件连接"
            if k is not None:
                self._drop_hid(message)
            self.err = message
            return False, "hid"
        try:
            if hasattr(k, "set_keys"):
                try:
                    k.set_keys(names, down, force=(force or not down))
                except TypeError:
                    k.set_keys(names, down)
            else:
                for name in names:
                    k(name, down)
            self.err = ""
            return True, "hid"
        except Exception as e:  # noqa: BLE001
            self._drop_hid(f"CH9329 输入失败: {e}")
            if self.mode == "auto":
                if len(names) == 1:
                    good, via = self._soft_key(names[0], down)
                else:
                    good, via = self._soft_keys(names, down)
                if good:
                    self.err = f"CH9329 已断开，已回落软件输入: {e}"
                else:
                    self.err = f"CH9329 已断开，软件回落也失败: {e}; {self.err}"
                return good, via
            return False, "hid"

    def _hid_key(self, name, down, force=False):
        return self._hid_keys((name,), down, force=force)

    def _soft_keys(self, names, down):
        n = sendinput.send_keys(names, down)
        if n < 1:
            self.err = "软件输入被系统拦下：请改用 CH9329F 硬件输入，或以管理员身份启动并选择「软件模拟键鼠」"
            return False, "soft"
        self.err = ""
        return True, "soft"

    def _soft_key(self, name, down):
        n = sendinput.send_key(name, down)
        if n < 1:
            self.err = "软件输入被系统拦下：请改用 CH9329F 硬件输入，或以管理员身份启动并选择「软件模拟键鼠」"
            return False, "soft"
        self.err = ""
        return True, "soft"

    def set_keys(self, names, down, force=False):
        """同一输入出口批量按下/松开多个键；CH9329 与 SendInput 都只发一帧。"""
        with self._exclusive_lock:
            if down and self._exclusive_owner and not force:
                self.err = self._exclusive_block_message()
                return False, self.active_route()
            keys = []
            for name in names:
                if name and name not in keys:
                    keys.append(name)
            if not keys:
                return True, self.active_route()
            route = self.active_route()
            if route == "hid":
                return self._hid_keys(keys, down, force=force)
            return self._soft_keys(keys, down)

    def set_hardware_keys(self, names, down, force=False):
        """只通过 CH9329 批量按下/松开键盘，失败也不回退软件注入。"""
        with self._exclusive_lock:
            if down and self._exclusive_owner and not force:
                self.err = self._exclusive_block_message()
                return False, "hid"
            k = self.hid
            if k is None or not self._hid_alive(k):
                message = self.err or "CH9329 不可用，请检查串口和硬件连接"
                if k is not None:
                    self._drop_hid(message)
                self.err = message
                return False, "hid"
            keys = []
            for name in names:
                if name and name not in keys:
                    keys.append(name)
            if not keys:
                return True, "hid"
            try:
                try:
                    k.set_keys(keys, down, force=force)
                except TypeError:
                    k.set_keys(keys, down)
                self.err = ""
                return True, "hid"
            except Exception as e:  # noqa: BLE001
                self._drop_hid(f"CH9329 键盘输入失败: {e}")
                return False, "hid"

    def pulse(self, name, ms=20, force=False):
        """精确短按一个键：在同一个出口内完成按下→等待→强制抬起。

        控制循环的帧周期通常 40~70ms，靠上下两帧做“微调”会让角色滑出
        几十像素。串口/系统层直接做 20ms 级脉冲，抬键放在 finally 里，
        即使等待或发送异常也不会卡键。
        """
        name = str(name or "")
        if not name:
            return False, self.active_route()
        wait = max(0.005, min(0.12, float(ms) / 1000.0))
        with self._exclusive_lock:
            if self._exclusive_owner and not force:
                self.err = self._exclusive_block_message()
                return False, self.active_route()
            route = self.active_route()
            if route == "hid":
                k = self.hid
                if k is None or not self._hid_alive(k):
                    message = self.err or "CH9329 不可用，请检查串口和硬件连接"
                    if k is not None:
                        self._drop_hid(message)
                    self.err = message
                    return False, "hid"
                try:
                    if hasattr(k, "hold"):
                        k.hold(name, max(1, int(round(wait * 1000))))
                    else:
                        k(name, True)
                        try:
                            time.sleep(wait)
                        finally:
                            k(name, False)
                    self.err = ""
                    return True, "hid"
                except Exception as e:  # noqa: BLE001
                    self._drop_hid(f"CH9329 输入失败: {e}")
                    return False, "hid"
            ok_down = sendinput.send_key(name, True)
            if ok_down < 1:
                self.err = "软件输入被系统拦下：请改用 CH9329F 硬件输入"
                return False, "soft"
            try:
                time.sleep(wait)
            finally:
                ok_up = sendinput.send_key(name, False)
            self.err = "" if ok_up >= 1 else "软件抬键失败"
            return ok_up >= 1, "soft"

    def __call__(self, name, down, force=False):
        with self._exclusive_lock:
            if down and self._exclusive_owner and not force:
                self.err = self._exclusive_block_message()
                return False, self.active_route()
            route = self.active_route()
            if route == "hid":
                return self._hid_key(name, down, force=force)
            return self._soft_key(name, down)

    def mouse_move_abs(self, x, y, width, height, force=False, strict_hid=False):
        """把光标移到屏幕绝对坐标。"""
        with self._exclusive_lock:
            if self._exclusive_owner and not force:
                raise RuntimeError(self._exclusive_block_message(mouse=True))
            route = self.active_route()
            if route == "hid":
                k = self.hid
                if k is None or not self._hid_alive(k):
                    message = self.err or "CH9329 鼠标不可用，请检查串口和硬件连接"
                    if k is not None:
                        self._drop_hid(message)
                    if self.mode == "hid" or strict_hid:
                        raise RuntimeError(message)
                else:
                    try:
                        primary = primary_monitor_rect()
                        if primary is not None and not point_in_rect(x, y, primary):
                            # CH9329 的绝对帧只映射到主显示器。第二屏必须用相对帧
                            # 从当前光标推过去，否则坐标会被折回主屏。
                            delta = hid_mouse_delta(x, y)
                            if delta is None:
                                raise RuntimeError("无法读取当前光标位置")
                            k.move_mouse_rel(delta[0], delta[1])
                        else:
                            mx, my, mw, mh = hid_mouse_coords(x, y)
                            k.move_mouse_abs(mx, my, mw, mh)
                        self.err = ""
                        return "hid"
                    except Exception as e:  # noqa: BLE001
                        self._drop_hid(f"CH9329 鼠标移动失败: {e}")
                        if self.mode == "hid" or strict_hid:
                            raise RuntimeError(self.err) from e
            if strict_hid:
                raise RuntimeError(self.err or "CH9329 鼠标不可用")
            if sendinput.move_mouse_abs(int(x), int(y)) < 1:
                self.err = "软件鼠标移动被系统拦下：请改用 CH9329F 硬件输入，或选择「软件模拟键鼠」并确认 UAC"
                raise RuntimeError(self.err)
            self.err = ""
            return "soft"

    def mouse_move_rel(self, dx, dy, force=False, strict_hid=False):
        """按相对位移移动光标，可跨越显示器边界。"""
        dx, dy = int(dx), int(dy)
        with self._exclusive_lock:
            if self._exclusive_owner and not force:
                raise RuntimeError(self._exclusive_block_message(mouse=True))
            route = self.active_route()
            if route == "hid":
                k = self.hid
                if k is None or not self._hid_alive(k):
                    message = self.err or "CH9329 鼠标不可用，请检查串口和硬件连接"
                    if k is not None:
                        self._drop_hid(message)
                    if self.mode == "hid" or strict_hid:
                        raise RuntimeError(message)
                else:
                    try:
                        k.move_mouse_rel(dx, dy)
                        self.err = ""
                        return "hid"
                    except Exception as e:  # noqa: BLE001
                        self._drop_hid(f"CH9329 鼠标移动失败: {e}")
                        if self.mode == "hid" or strict_hid:
                            raise RuntimeError(self.err) from e
            if strict_hid:
                raise RuntimeError(self.err or "CH9329 鼠标不可用")
            if sendinput.move_mouse_rel(dx, dy) < 1:
                self.err = "软件鼠标移动被系统拦下：请改用 CH9329F 硬件输入，或选择「软件模拟键鼠」并确认 UAC"
                raise RuntimeError(self.err)
            self.err = ""
            return "soft"

    def mouse_button(self, down, force=False, button="left", strict_hid=False):
        """按下或抬起鼠标键；硬件路径支持 left / right，软件路径仅支持 left。"""
        if button not in ("left", "right"):
            raise ValueError("鼠标按键只支持 left / right")
        with self._exclusive_lock:
            if down and self._exclusive_owner and not force:
                raise RuntimeError(self._exclusive_block_message(mouse=True))
            route = self.active_route()
            if route == "hid":
                k = self.hid
                if k is None or not self._hid_alive(k):
                    message = self.err or "CH9329 鼠标不可用，请检查串口和硬件连接"
                    if k is not None:
                        self._drop_hid(message)
                    if self.mode == "hid" or strict_hid:
                        raise RuntimeError(message)
                else:
                    try:
                        k.send_mouse_button(bool(down), button)
                        self.err = ""
                        return "hid"
                    except Exception as e:  # noqa: BLE001
                        self._drop_hid(f"CH9329 鼠标按键失败: {e}")
                        if self.mode == "hid" or strict_hid:
                            raise RuntimeError(self.err) from e
            if strict_hid:
                raise RuntimeError(self.err or "CH9329 鼠标不可用")
            if button == "right":
                raise RuntimeError("软件鼠标右键不可用，请改用 CH9329F 硬件输入")
            if sendinput.send_mouse_button(bool(down)) < 1:
                action = "按下" if down else "抬起"
                self.err = f"软件鼠标左键{action}失败：请改用 CH9329F 硬件输入，或选择「软件模拟键鼠」并确认 UAC"
                raise RuntimeError(self.err)
            self.err = ""
            return "soft"

    def release_all(self):
        with self._exclusive_lock:
            k = self.hid
            if k is not None:
                try:
                    try:
                        k.release_all(force=True)
                    except TypeError:
                        k.release_all()
                except Exception:  # noqa: BLE001
                    pass

    def describe(self):
        route = self.active_route()
        if route == "hid" and self.hid is not None:
            return f"CH9329F {self.hid.port}"
        if route == "hid":
            return "CH9329F（不可用）"
        if self.mode == "soft":
            return "软件注入"
        return "软件注入（未检测到 CH9329）"
