# -*- coding: utf-8 -*-
"""虚拟机输入代理的宿主机端：把按键事件 UDP 转发给 VM 里的输入代理。

和 CH9329 硬件同一个思路——注入发生在目标机（VM）里，按键只带 VM 侧的
LLKHF_INJECTED 标记。VM 地址默认自动发现：画面 UDP 推流（tools/udp_game_stream.py
的 sender）到达宿主机时，capture.screen 会记下 VM 的源地址，这里直接复用。
"""
from __future__ import annotations

import json
import socket

PORT = 9998


class VmAgent:
    """跟 Sender 一个用法：__call__(name, down)，另有 release_all / describe。"""

    def __init__(self, host=""):
        self.host = host or ""
        self.err = ""
        self.admin = None
        self.backend = ""
        self.game_window = None
        self._probe()

    # ---- 地址 ----
    def _peer(self):
        if self.host:
            return self.host
        from capture import screen        # 延迟导入：避免无谓的模块依赖
        return getattr(screen.grabber, "udp_peer", "") or ""

    def _send(self, obj, expect_reply=False, timeout=1.0):
        peer = self._peer()
        if not peer:
            raise RuntimeError(
                "不知道 VM 的地址：画面 UDP 推流没在跑（先开 UDP 抓屏），"
                "或在挂机配置里填 vm_host")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout if expect_reply else 0)
            s.sendto(json.dumps(obj).encode("utf-8"), (peer, PORT))
            if not expect_reply:
                return {}
            data, _ = s.recvfrom(4096)
            return json.loads(data.decode("utf-8"))

    def _probe(self):
        """起手 ping 一次：确认代理在跑，顺便记下它有没有管理员权限。"""
        try:
            reply = self._send({"t": "ping"}, expect_reply=True, timeout=1.5)
            self.admin = bool(reply.get("admin"))
            self.backend = reply.get("backend") or ""
            gw = reply.get("game_window")
            self.game_window = None if gw is None else bool(gw)
            self.err = reply.get("err") or ""
        except (OSError, ValueError, RuntimeError) as e:
            self.admin = None
            self.err = f"VM 输入代理没应答: {e}"

    # ---- 对外 ----
    def __call__(self, name, down):
        try:
            self._send({"t": "k", "n": name, "d": 1 if down else 0})
        except OSError as e:
            self.err = f"发送失败: {e}"
            return False
        return True

    def release_all(self):
        try:
            self._send({"t": "r"}, expect_reply=True, timeout=1.0)
        except (OSError, ValueError):
            pass                  # 掉线时尽力而为；宿主机侧松键照常继续

    def mouse(self, x, y, w, h, btn="", down=True):
        """转发一次鼠标事件。x/y 是游戏画面内的像素坐标，w/h = 画面尺寸。"""
        self._send({"t": "m", "x": int(x), "y": int(y),
                    "w": int(w), "h": int(h),
                    "btn": btn, "d": 1 if down else 0})

    def describe(self):
        peer = self._peer() or "?"
        tag = {True: "（管理员）", False: "（非管理员，可能被 UIPI 拦）",
               None: "（没应答）"}[self.admin]
        back = {"interception": "内核级注入",
                "sendinput": "SendInput（带注入标记，可能被检测）"}.get(
                    self.backend, self.backend or "未知后端")
        if self.game_window is False:
            back += "｜没找到游戏窗口（鼠标不可用）"
        return f"VM 代理 {peer} {back}{tag}"
