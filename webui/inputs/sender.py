# -*- coding: utf-8 -*-
"""按键出口选择：硬件 CH9329（hid）优先，掉线 / 没有就回落到软件注入（soft）。"""
from __future__ import annotations

import threading
import time

from inputs import sendinput


# ---------------- 按键出口 ----------------
class Sender:
    """把按键发出去，优先走硬件。

    hid  = CH9329F（串口转 USB HID）：对目标机就是一个普通 USB 键盘，
           没有注入标记，DirectInput / 反外挂都当真人操作。
    soft = SendInput：不用额外硬件，但按键带 LLKHF_INJECTED，可能被游戏无视或识别。
    auto = 有硬件用硬件；找不到硬件、或者运行中掉线，就回落到软件注入并记下原因。

    掉线回落是刻意的：宁可降级继续跑，也不要整个脚本哑掉。面板会显示当前实际在用哪个。
    """

    RETRY_SEC = 5.0      # 硬件掉线后多久再试着连一次
    RETRY_MAX_SEC = 60.0  # 一直连不上就退避到这个间隔，别每 5 秒扫一遍串口

    def __init__(self, mode="auto", port="", vm_host=""):
        self._lock = threading.Lock()
        self.mode = mode
        self.req_port = port or ""      # 配置里要求的串口（可能为空＝自动找）
        self.vm_host = vm_host or ""    # VM 输入代理地址（空＝从 UDP 抓屏自动发现）
        self.hid = None                 # 真的连上了才有，端口号从 self.hid.port 读
        self.vm = None                  # mode="vm" 时才有
        self.err = ""
        self._next_try = 0.0
        self._wait = self.RETRY_SEC
        self._retry_thread = None
        self._apply(mode, self.req_port, self.vm_host)
        self._start_retry()

    # ---- 硬件 ----
    def _open_hid(self):
        from inputs import hid as hidinput   # 延迟导入：没有 pyserial 也能跑软件注入
        p = self.req_port or hidinput.find_port()
        if not p:
            raise hidinput.HidUnavailable("没有串口应答 CH9329（小板没插？驱动没装？）")
        k = hidinput.HidKeyboard(p)
        try:
            k.info()                         # 确认对面真的是 CH9329，而不是碰巧占用的串口
        except Exception:
            k.close()
            raise
        return k

    def _apply(self, mode, port, vm_host=None):
        with self._lock:
            if self.hid is not None:
                try:
                    self.hid.close()         # 关之前会补一帧全零，别把键留在按下状态
                except Exception:  # noqa: BLE001
                    pass
                self.hid = None
            self.vm = None
            self.mode, self.req_port = mode, port or ""
            self.vm_host = vm_host if vm_host is not None else self.vm_host
            self.err = ""
            self._wait = self.RETRY_SEC
            if mode == "soft":
                return
            if mode == "vm":
                from inputs import vmagent
                try:
                    self.vm = vmagent.VmAgent(self.vm_host)
                    self.err = self.vm.err
                except Exception as e:  # noqa: BLE001
                    # 起不来也别让 Sender 构造炸掉：按键路径会回落软件注入
                    self.err = str(e)
                return
            try:
                self.hid = self._open_hid()
            except Exception as e:  # noqa: BLE001
                self.err = str(e)
                self._next_try = time.time() + self.RETRY_SEC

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
        """在后台补连硬件，绝不放进按键路径。

        没有小板时 `find_port()` 要挨个串口 probe（每个 0.25s 超时），以前是在
        `__call__` 里同步做的——按键一次卡几百毫秒，走位就变成一顿一顿，
        看着就像「软件注入没生效」。现在按键直接走软件，连不连得上以后台为准。
        """
        while True:
            time.sleep(0.5)
            if self.hid is not None or self.mode == "soft":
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
                if self.hid is None:          # 这期间没被别人抢先连上才装进去
                    self.hid, self.err = k, ""
                    self._wait = self.RETRY_SEC
                else:
                    try:
                        k.close()
                    except Exception:  # noqa: BLE001
                        pass

    def configure(self, mode, port, vm_host=None):
        """切换出口。配置没变就什么都不做——不能因为改了个血线就重连串口。"""
        port = port or ""
        if (mode == self.mode and port == self.req_port
                and (vm_host is None or vm_host == self.vm_host)):
            return False
        self._apply(mode, port, vm_host)
        return True

    # ---- 对外 ----
    def __call__(self, name, down):
        if self.vm is not None:
            try:
                if self.vm(name, down):
                    return True, "vm"
            except Exception as e:  # noqa: BLE001
                # 代理没了（进程退出/VM 地址未知）。不能像硬件那样回落软件注入——
                # 那会把按键打进宿主机而不是虚拟机。记下原因，下一帧自动重试。
                self.err = f"VM 代理不可用: {e}"
                return False, "vm"
        k = self.hid
        if k is not None:
            try:
                k(name, down)
                self.err = ""       # 硬件恢复正常，清掉之前软件注入被拦的旧报错
                return True, "hid"
            except Exception as e:  # noqa: BLE001
                # 硬件没了（拔线/串口被抢）。回落软件注入，并记下来让面板看得见。
                with self._lock:
                    self.err = f"硬件断开，已回落软件注入: {e}"
                    try:
                        k.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self.hid = None
                    self._wait = self.RETRY_SEC
                    self._next_try = time.time() + self.RETRY_SEC
        n = sendinput.send_key(name, down)
        if n < 1:
            # SendInput 被系统拒了。最常见的原因是游戏跑在管理员权限下，
            # UIPI 不允许低权限进程往它的窗口注入输入——这时候按键一点效果都没有，
            # 必须报出来，不然面板还显示「软件注入」像在正常工作。
            self.err = "软件注入被系统拦下：游戏以管理员身份运行，请用管理员身份启动服务"
            return False, "soft"
        self.err = ""
        return True, "soft"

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
        """面板上显示「现在到底在用哪个出口」。"""
        if self.vm is not None:
            return self.vm.describe()
        if self.hid is not None:
            return f"CH9329F {self.hid.port}"
        if self.mode == "soft":
            return "软件注入"
        return "软件注入（未检测到 CH9329）"
