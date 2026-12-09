"""A white input monitor for verifying MapleStoryFarm keyboard and mouse data."""
import json
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk
import urllib.error
import urllib.request


TITLE = "MapleStoryFarm Debug Client"
ACTION_KEYS = {
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "jump": "Alt_L",
    "attack": "Control_L",
    "pick": "z",
    "pot8": "8",
    "pot9": "9",
    "pot0": "0",
}
LABELS = {
    "left": "左",
    "right": "右",
    "up": "上",
    "down": "下",
    "jump": "跳跃",
    "attack": "攻击",
    "pick": "拾取",
    "pot8": "药水 8",
    "pot9": "药水 9",
    "pot0": "药水 0",
}
KEYSYM_ACTIONS = {
    "Left": "left",
    "Right": "right",
    "Up": "up",
    "Down": "down",
    "Alt_L": "jump",
    "Alt_R": "jump",
    "Control_L": "attack",
    "Control_R": "attack",
    "z": "pick",
    "Z": "pick",
    "8": "pot8",
    "9": "pot9",
    "0": "pot0",
}


class InputSimulator:
    def __init__(self, root, base_url=None):
        self.root = root
        self.root.title(TITLE)
        self.root.minsize(760, 560)
        self.root.configure(background="#ffffff")
        self.connected = False
        self.pending = False
        self.can_send = False
        self.event_cursor = 0
        self.base_url = tk.StringVar(
            value=base_url or "http://127.0.0.1:8765"
        )
        self.status = tk.StringVar(
            value="请先启动调试模式服务，再点击“连接服务”"
        )
        self.input_info = tk.StringVar(value="尚未连接")
        self._build_ui()
        self.root.bind_all("<KeyPress>", self._key_down)
        self.root.bind_all("<KeyRelease>", self._key_up)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self):
        style = ttk.Style(self.root)
        style.configure("TFrame", background="#ffffff")
        style.configure("TLabel", background="#ffffff", foreground="#202124")
        style.configure(
            "Treeview",
            background="#ffffff",
            fieldbackground="#ffffff",
            foreground="#202124",
            rowheight=25,
        )
        style.configure(
            "Treeview.Heading", background="#f3f4f6", foreground="#202124"
        )

        header = ttk.Frame(self.root, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(header, text="服务地址").pack(side="left")
        ttk.Entry(header, textvariable=self.base_url, width=30).pack(
            side="left", padx=(6, 8)
        )
        self.connect_button = ttk.Button(
            header, text="连接服务", command=self._register
        )
        self.connect_button.pack(side="left")
        ttk.Label(header, textvariable=self.input_info).pack(
            side="left", padx=12
        )

        events = ttk.LabelFrame(
            self.root, text="收到的鼠标脚本数据", padding=8
        )
        events.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        columns = ("time", "source", "x", "y", "button", "state", "data")
        self.event_table = ttk.Treeview(
            events, columns=columns, show="headings", height=12,
        )
        headings = {
            "time": ("时间", 90),
            "source": ("类型", 75),
            "x": ("X", 65),
            "y": ("Y", 65),
            "button": ("按钮/按键", 100),
            "state": ("状态", 70),
            "data": ("接收数据", 420),
        }
        for column, (label, width) in headings.items():
            self.event_table.heading(column, text=label)
            self.event_table.column(
                column, width=width, minwidth=50, stretch=column == "data"
            )
        self.event_table.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(
            events, orient="vertical", command=self.event_table.yview
        )
        scrollbar.pack(side="right", fill="y")
        self.event_table.configure(yscrollcommand=scrollbar.set)
        ttk.Button(events, text="清空显示", command=self._clear_events).pack(
            anchor="e", pady=(6, 0)
        )

        controls = ttk.LabelFrame(
            self.root, text="通过当前按键出口测试", padding=10
        )
        controls.pack(fill="x", padx=12, pady=(8, 4))
        self.action_buttons = {}
        for action in ACTION_KEYS:
            button = ttk.Button(
                controls,
                text=f"{LABELS[action]}键",
                command=lambda selected=action: self._send_action(selected),
                state="disabled",
            )
            button.pack(side="left", padx=3, pady=3)
            self.action_buttons[action] = button

        footer = ttk.Frame(self.root, padding=(12, 4, 12, 10))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status).pack(anchor="w")
        ttk.Label(
            footer,
            text="鼠标数据来自服务收到的 VM 鼠标脚本请求；测试按键前请保持本窗口在前台。",
            foreground="#555",
        ).pack(anchor="w", pady=(3, 0))

    def _url(self):
        value = self.base_url.get().strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("服务地址须以 http:// 或 https:// 开头")
        return value

    def _request(self, path, payload, base_url=None):
        base_url = base_url or self._url()
        request = urllib.request.Request(
            base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            try:
                data = json.loads(error.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = {}
            raise RuntimeError(data.get("error") or f"服务返回 HTTP {error.code}")
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"连接服务失败：{error}")
        if not isinstance(data, dict):
            raise RuntimeError("服务返回了无效响应")
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "服务未确认操作")
        return data

    def _run_async(self, work, done):
        def run():
            try:
                result = work()
            except Exception as error:
                self.root.after(0, lambda err=error: done(None, err))
            else:
                self.root.after(0, lambda: done(result, None))

        threading.Thread(target=run, daemon=True).start()

    def _register(self):
        self.connect_button.configure(state="disabled")
        try:
            base_url = self._url()
        except ValueError as error:
            self.connect_button.configure(state="normal")
            self.status.set(str(error))
            return
        payload = {
            "hwnd": int(self.root.winfo_id()),
            "pid": os.getpid(),
        }

        def complete(result, error):
            if error:
                self.connect_button.configure(state="normal")
                self.status.set(str(error))
                return
            self.connected = True
            self.can_send = bool(result.get("can_send", True))
            self.connect_button.configure(
                text="已连接", state="disabled"
            )
            self.input_info.set(result.get("input", {}).get("now", "已连接"))
            self.event_cursor = result.get("mouse_cursor", 0)
            self.status.set(
                "已连接；可通过事件表查看鼠标数据"
                if not self.can_send
                else "已连接；测试按钮会通过服务当前配置的输入方式发送按键"
            )
            for button in self.action_buttons.values():
                button.configure(state="normal" if self.can_send else "disabled")
            self._heartbeat()
            self._poll_events()

        self._run_async(
            lambda: self._request(
                "/api/input-test/register", payload, base_url
            ),
            complete,
        )

    def _heartbeat(self):
        if not self.connected:
            return
        payload = {"hwnd": int(self.root.winfo_id()), "pid": os.getpid()}
        try:
            base_url = self._url()
        except ValueError as error:
            self._disconnect(str(error))
            return

        def complete(result, error):
            if error:
                self._disconnect(str(error))
            else:
                self.root.after(2500, self._heartbeat)

        self._run_async(
            lambda: self._request(
                "/api/input-test/heartbeat", payload, base_url
            ),
            complete,
        )

    def _poll_events(self):
        if not self.connected:
            return
        try:
            base_url = self._url()
        except ValueError as error:
            self._disconnect(str(error))
            return

        def work():
            request = urllib.request.Request(
                f"{base_url}/api/input-test/events?after={self.event_cursor}",
                headers={"Accept": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=3) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                try:
                    data = json.loads(error.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    data = {}
                raise RuntimeError(
                    data.get("error") or f"服务返回 HTTP {error.code}"
                )
            except (urllib.error.URLError, TimeoutError) as error:
                raise RuntimeError(f"连接服务失败：{error}")
            if not isinstance(data, dict) or not data.get("ok"):
                raise RuntimeError("读取鼠标脚本数据失败")
            return data

        def complete(result, error):
            if error:
                self._disconnect(str(error))
                return
            for event in result.get("events", []):
                self._add_event(
                    event.get("time", ""),
                    "鼠标脚本",
                    event.get("x", ""),
                    event.get("y", ""),
                    event.get("button", ""),
                    "按下" if event.get("down") else "抬起",
                    json.dumps(event.get("data", {}), ensure_ascii=False),
                )
            self.event_cursor = result.get("cursor", self.event_cursor)
            self.root.after(250, self._poll_events)

        self._run_async(work, complete)

    def _send_action(self, action):
        if not self.connected or not self.can_send or self.pending:
            return
        self.pending = True
        for button in self.action_buttons.values():
            button.configure(state="disabled")
        self.status.set(f"正在发送“{LABELS[action]}”按键…")
        payload = {"key": action, "duration_ms": 180}
        try:
            base_url = self._url()
        except ValueError as error:
            self.pending = False
            for button in self.action_buttons.values():
                button.configure(state="normal")
            self.status.set(str(error))
            return

        def complete(result, error):
            self.pending = False
            for button in self.action_buttons.values():
                button.configure(state="normal" if self.connected else "disabled")
            if error:
                self.status.set(str(error))
            else:
                self.status.set(
                    f"已发送“{LABELS[action]}”；请观察角色是否按预期响应"
                )

        self._run_async(
            lambda: self._request("/api/input-test/send", payload, base_url),
            complete,
        )

    def _disconnect(self, message):
        self.connected = False
        self.can_send = False
        self.input_info.set("未连接")
        self.connect_button.configure(text="连接服务", state="normal")
        self.status.set(message)
        for button in self.action_buttons.values():
            button.configure(state="disabled")

    def _key_down(self, event):
        action = KEYSYM_ACTIONS.get(event.keysym)
        if action:
            self._add_event(
                time.strftime("%H:%M:%S"),
                "键盘",
                "",
                "",
                LABELS[action],
                "按下",
                json.dumps({"keysym": event.keysym}, ensure_ascii=False),
            )

    def _key_up(self, event):
        action = KEYSYM_ACTIONS.get(event.keysym)
        if action:
            self._add_event(
                time.strftime("%H:%M:%S"),
                "键盘",
                "",
                "",
                LABELS[action],
                "抬起",
                json.dumps({"keysym": event.keysym}, ensure_ascii=False),
            )

    def _add_event(self, timestamp, source, x, y, button, state, data):
        self.event_table.insert(
            "", "end",
            values=(timestamp, source, x, y, button, state, data),
        )
        children = self.event_table.get_children()
        if len(children) > 200:
            self.event_table.delete(children[0])
        self.event_table.yview_moveto(1)

    def _clear_events(self):
        self.event_table.delete(*self.event_table.get_children())

    def _close(self):
        if self.connected:
            try:
                self._request(
                    "/api/input-test/unregister",
                    {"hwnd": int(self.root.winfo_id()), "pid": os.getpid()},
                )
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    InputSimulator(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == "__main__":
    main()
