# -*- coding: utf-8 -*-
"""全局键鼠出口：挂机、测谎、组队、升级共用同一份选择。"""
from __future__ import annotations

import threading
import time

from inputs import sendinput


class Sender:
    """把键盘和鼠标事件发出去。

    hid  = CH9329F（串口转 USB HID），严格使用硬件，不会偷偷降级。
    soft = 软件输入，要求服务以管理员权限运行才能稳定写入提权游戏。
    vm   = 发给虚拟机里的输入代理（兼容原有入口）。
    auto = 有 CH9329 时用硬件，没有或运行中掉线时回落到软件。

    界面选中的出口会统一控制挂机、测谎、组队、升级等自动化操作。
    """

    RETRY_SEC = 5.0
    RETRY_MAX_SEC = 60.0

    def __init__(self, mode="auto", port="", vm_host="", defer_start=False):
        self._lock = threading.Lock()
        self.mode = mode
        self.req_port = port or ""
        self.vm_host = vm_host or ""
        self.hid = None
        self.vm = None
        self.err = ""
        self._next_try = 0.0
        self._wait = self.RETRY_SEC
        self._retry_thread = None
        self._retry_stop = threading.Event()
        self._started = False
        if not defer_start:
            self.start()

    def start(self):
        if self._started:
            return
        self._retry_stop.clear()
        self._apply(self.mode, self.req_port, self.vm_host)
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
            self.vm = None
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

    def _apply(self, mode, port, vm_host=None):
        with self._lock:
            if self.hid is not None:
                try:
                    self.hid.close()
                except Exception:  # noqa: BLE001
                    pass
                self.hid = None
            self.vm = None
            self.mode, self.req_port = mode, port or ""
            self.vm_host = vm_host if vm_host is not None else self.vm_host
            self.err = ""
            self._wait = self.RETRY_SEC
            self._next_try = time.time() + self.RETRY_SEC
            if mode == "soft":
                return
            if mode == "vm":
                from inputs import vmagent
                try:
                    self.vm = vmagent.VmAgent(self.vm_host)
                    self.err = self.vm.err
                except Exception as e:  # noqa: BLE001
                    self.err = str(e)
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

    def configure(self, mode, port, vm_host=None):
        """切换出口；配置没变时不重连串口。"""
        port = port or ""
        if not self._started:
            self.mode, self.req_port = mode, port
            self.vm_host = vm_host if vm_host is not None else self.vm_host
            return True
        if (mode == self.mode and port == self.req_port
                and (vm_host is None or vm_host == self.vm_host)):
            return False
        self._apply(mode, port, vm_host)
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
        if self.mode == "vm":
            return "vm"
        if self.mode == "soft":
            return "soft"
        if self.hid is not None and self._hid_alive(self.hid):
            return "hid"
        if self.mode == "hid":
            return "hid"
        return "soft"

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

    def _hid_key(self, name, down):
        k = self.hid
        if k is None or not self._hid_alive(k):
            message = self.err or "CH9329 不可用，请检查串口和硬件连接"
            if k is not None:
                self._drop_hid(message)
            self.err = message
            return False, "hid"
        try:
            k(name, down)
            self.err = ""
            return True, "hid"
        except Exception as e:  # noqa: BLE001
            self._drop_hid(f"CH9329 输入失败: {e}")
            if self.mode == "auto":
                good, via = self._soft_key(name, down)
                if good:
                    self.err = f"CH9329 已断开，已回落软件输入: {e}"
                else:
                    self.err = f"CH9329 已断开，软件回落也失败: {e}; {self.err}"
                return good, via
            return False, "hid"

    def _soft_key(self, name, down):
        n = sendinput.send_key(name, down)
        if n < 1:
            self.err = "软件输入被系统拦下：请用管理员权限启动服务"
            return False, "soft"
        self.err = ""
        return True, "soft"

    def __call__(self, name, down):
        route = self.active_route()
        if route == "vm":
            if self.vm is None:
                self.err = "VM 输入代理不可用"
                return False, "vm"
            try:
                if self.vm(name, down):
                    return True, "vm"
            except Exception as e:  # noqa: BLE001
                self.err = f"VM 代理不可用: {e}"
                return False, "vm"
            self.err = "VM 输入代理没有接受按键"
            return False, "vm"
        if route == "hid":
            return self._hid_key(name, down)
        return self._soft_key(name, down)

    @staticmethod
    def _frame_args(frame_point, frame_size):
        if frame_point is None or frame_size is None:
            return None
        return (int(round(frame_point[0])), int(round(frame_point[1])),
                max(1, int(round(frame_size[0]))),
                max(1, int(round(frame_size[1]))))

    def _vm_mouse(self, frame_point, frame_size, down=None):
        if self.vm is None:
            raise RuntimeError("VM 输入代理不可用")
        args = self._frame_args(frame_point, frame_size)
        if args is None:
            raise RuntimeError("VM 鼠标操作缺少游戏画面坐标")
        if down is None:
            self.vm.mouse(*args)
        else:
            self.vm.mouse(*args, btn="left", down=bool(down))

    def mouse_move_abs(self, x, y, width, height,
                       frame_point=None, frame_size=None):
        """移动鼠标；frame_point/frame_size 供 VM 代理换算画面坐标。"""
        route = self.active_route()
        if route == "vm":
            self._vm_mouse(frame_point, frame_size)
            return "vm"
        if route == "hid":
            k = self.hid
            if k is None or not self._hid_alive(k):
                message = self.err or "CH9329 鼠标不可用，请检查串口和硬件连接"
                if k is not None:
                    self._drop_hid(message)
                if self.mode == "hid":
                    raise RuntimeError(message)
            else:
                try:
                    k.move_mouse_abs(int(x), int(y), int(width), int(height))
                    self.err = ""
                    return "hid"
                except Exception as e:  # noqa: BLE001
                    self._drop_hid(f"CH9329 鼠标移动失败: {e}")
                    if self.mode == "hid":
                        raise RuntimeError(self.err) from e
        if sendinput.move_mouse_abs(int(x), int(y)) < 1:
            self.err = "软件鼠标移动被系统拦下：请用管理员权限启动服务"
            raise RuntimeError(self.err)
        self.err = ""
        return "soft"

    def mouse_button(self, down, frame_point=None, frame_size=None):
        """按下或抬起鼠标左键。"""
        route = self.active_route()
        if route == "vm":
            self._vm_mouse(frame_point, frame_size, down=down)
            return "vm"
        if route == "hid":
            k = self.hid
            if k is None or not self._hid_alive(k):
                message = self.err or "CH9329 鼠标不可用，请检查串口和硬件连接"
                if k is not None:
                    self._drop_hid(message)
                if self.mode == "hid":
                    raise RuntimeError(message)
            else:
                try:
                    k.send_mouse_button(bool(down))
                    self.err = ""
                    return "hid"
                except Exception as e:  # noqa: BLE001
                    self._drop_hid(f"CH9329 鼠标按键失败: {e}")
                    if self.mode == "hid":
                        raise RuntimeError(self.err) from e
        if sendinput.send_mouse_button(bool(down)) < 1:
            action = "按下" if down else "抬起"
            self.err = f"软件鼠标左键{action}失败：请用管理员权限启动服务"
            raise RuntimeError(self.err)
        self.err = ""
        return "soft"

    def release_all(self):
        if self.vm is not None:
            try:
                self.vm.release_all()
            except Exception:  # noqa: BLE001
                pass
        k = self.hid
        if k is not None:
            try:
                k.release_all()
            except Exception:  # noqa: BLE001
                pass

    def describe(self):
        route = self.active_route()
        if route == "vm" and self.vm is not None:
            return self.vm.describe()
        if route == "vm":
            return "VM 代理（不可用）"
        if route == "hid" and self.hid is not None:
            return f"CH9329F {self.hid.port}"
        if route == "hid":
            return "CH9329F（不可用）"
        if self.mode == "soft":
            return "软件注入"
        return "软件注入（未检测到 CH9329）"
