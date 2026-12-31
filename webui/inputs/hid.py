# -*- coding: utf-8 -*-
"""CH9329F 硬件键盘：发真正的 USB HID 事件，不是软件注入。

为什么需要它
------------
`SendInput` 注进去的按键在系统里带 `LLKHF_INJECTED` 标记：
- 走 DirectInput / Raw Input 的游戏可能直接无视；
- 带反外挂的游戏能一眼看出"这不是人手按的"。

CH9329F 是"串口 → USB HID"的小板：串口端插控制机（一个 COM 口），
键鼠端插目标机（系统里就是一个标准 USB 键盘）。目标机收到的是真实的
USB 报文，没有任何注入痕迹。同一条线上还有一块 CH343 负责串口。

协议（CH9329 键盘帧）
--------------------
    57 AB | 地址 00 | 命令 02 | 长度 08 | 数据 8 字节 | 校验和

    数据 = [控制键位图, 00, 键码1..键码6]
    控制键位图：01 左Ctrl 02 左Shift 04 左Alt 08 左Win 10 右Ctrl ...
    校验和 = 前面所有字节求和取低 8 位

**关键：键盘帧是全量状态，不是增量。** 每次发出去的都是"键盘现在的样子"，
不是"刚按了哪个键"。所以：
- 同时按住右方向 + 喝药，必须把两个键塞进同一帧；
- 松开就是发一帧不包含那个键的；
- 少发一次就会卡键（角色一直跑）。

这块板子默认 9600 8N1，一帧 14 字节约 15ms；支持到 115200 的板子可把
一帧降到约 1.2ms。程序优先使用 115200，并兼容回退到未配置的 9600 板。
"""
from __future__ import annotations

import threading
import time

FRAME_HEAD = b"\x57\xab"
DEFAULT_BAUD = 115200
FALLBACK_BAUD = 9600
ADDR = 0x00
CMD_INFO = 0x01
CMD_KEYBOARD = 0x02
CMD_MOUSE_ABS = 0x04
CMD_MOUSE_REL = 0x05
MOUSE_BTN_LEFT = 0x01
MOUSE_BTN_RIGHT = 0x02

# 键名与 bot.py 的 VK 表一一对应，这样后端可以直接当 sender 用
MOD = {"attack": 0x01, "jump": 0x04}                    # Ctrl / Alt
CODE = {
    "left": 0x50, "right": 0x4F, "up": 0x52, "down": 0x51,
    "pick": 0x1D,                                          # Z
    "pot8": 0x25, "pot9": 0x26, "pot0": 0x27,              # 8 / 9 / 0
}
MOD_EXT = {                                             # 可配置键名里的修饰键
    "ControlLeft": 0x01, "ControlRight": 0x10,
    "AltLeft": 0x04, "AltRight": 0x40,
    "ShiftLeft": 0x02, "ShiftRight": 0x20,
}
# USB HID Usage ID（Keyboard/Keypad 页）：键位可自由配置，不能只认旧表。
# 数字主键盘区 1..9,0；字母 A..Z 在 Digit/Key 名里都可能出现。
_HID_DIGITS = {"Digit1": 0x1E, "Digit2": 0x1F, "Digit3": 0x20,
               "Digit4": 0x21, "Digit5": 0x22, "Digit6": 0x23,
               "Digit7": 0x24, "Digit8": 0x25, "Digit9": 0x26,
               "Digit0": 0x27}
_HID_LETTERS = {f"Key{chr(65 + i)}": 0x04 + i for i in range(26)}   # KeyA=0x04
_HID_FKEYS = {f"F{i}": 0x39 + i for i in range(1, 13)}             # F1=0x3A, F4=0x3D
_HID_OTHER = {   # Insert=0x49, Delete=0x4A, Home=0x4B, End=0x4C, PgUp=0x4D, PgDn=0x4E
    "Space": 0x2C, "Enter": 0x28, "Backspace": 0x2A, "Tab": 0x2B,
    "Minus": 0x2D, "Equal": 0x2E, "BracketLeft": 0x2F, "BracketRight": 0x30,
    "Backslash": 0x31, "Semicolon": 0x33, "Quote": 0x34, "Backquote": 0x35,
    "Comma": 0x36, "Period": 0x37, "Slash": 0x38,
    "Insert": 0x49, "Delete": 0x4A, "Home": 0x4B, "End": 0x4C,
    "PageUp": 0x4D, "PageDown": 0x4E,
    "Escape": 0x29, "CapsLock": 0x39, "ScrollLock": 0x47,
    "Pause": 0x48, "PrintScreen": 0x46, "NumLock": 0x53, "ContextMenu": 0x65,
    "IntlBackslash": 0x64, "IntlRo": 0x87, "IntlYen": 0x89,
    "Lang1": 0x90, "Lang2": 0x91,
}
# 小键盘：NumLock=0x53，/=0x54，*=0x55，-=0x56，+=0x57，Enter=0x58，
# 1..9=0x59..0x61，0=0x62，.=0x63。
_HID_NUMPAD = {f"Numpad{i}": 0x58 + i for i in range(1, 10)}
_HID_NUMPAD.update({"Numpad0": 0x62, "NumpadAdd": 0x57,
                    "NumpadSubtract": 0x56, "NumpadMultiply": 0x55,
                    "NumpadDivide": 0x54, "NumpadDecimal": 0x63,
                    "NumpadEnter": 0x58, "NumLock": 0x53})
HID_CODE = {**_HID_DIGITS, **_HID_LETTERS, **_HID_FKEYS, **_HID_OTHER,
            **_HID_NUMPAD,
            # 游戏默认快捷槽 1~8：Shift / Ctrl / Ins / Home / PgUp / End / Del / PgDn
            "slot3": 0x49, "slot4": 0x4B, "slot5": 0x4D,
            "slot6": 0x4C, "slot7": 0x4A, "slot8": 0x4E}
MOD_EXT.update({"slot1": 0x02, "slot2": 0x01})   # Shift / Ctrl
NAMES = tuple(MOD) + tuple(CODE) + tuple(MOD_EXT) + tuple(HID_CODE)


def hid_code(name):
    """键名 → USB HID 键码；查不到返回 None。旧名 / 可配置键名都能查。"""
    return CODE.get(name) or HID_CODE.get(name)
NAMES = tuple(MOD) + tuple(CODE)

# 常见串口芯片的 VID:PID。CH343 是这块小板的串口端，优先试它。
CH34X_HINTS = ("1A86", "CH343", "CH340", "CH341", "USB-Enhanced-SERIAL")
# 虚拟串口/蓝牙串口不用试，试了只是浪费时间
SKIP_HINTS = ("ELTIMA", "Virtual", "Bluetooth", "蓝牙")


def _frame(cmd, data=b""):
    body = bytes([ADDR, cmd, len(data)]) + data
    return FRAME_HEAD + body + bytes([sum(FRAME_HEAD + body) & 0xFF])


def keyboard_frame(ctrl, codes):
    """拼一帧键盘状态。codes 里最多 6 个键码（USB HID 的限制）。"""
    data = bytes([ctrl & 0xFF, 0x00]) + bytes(list(codes)[:6]).ljust(6, b"\x00")
    return _frame(CMD_KEYBOARD, data)


def absolute_mouse_frame(x, y, width, height, buttons=0):
    """CH9329 绝对鼠标帧；芯片把坐标映射到 0..4095。"""
    width, height = max(1, int(width)), max(1, int(height))
    mx = max(0, min(4095, int(int(x) * 4096 / width)))
    my = max(0, min(4095, int(int(y) * 4096 / height)))
    data = (bytes([0x02, int(buttons) & 0x1F])
            + mx.to_bytes(2, "little")
            + my.to_bytes(2, "little")
            + b"\x00")
    return _frame(CMD_MOUSE_ABS, data)


def relative_mouse_frame(dx=0, dy=0, buttons=0):
    """CH9329 相对鼠标帧；dx/dy 为有符号字节。"""
    dx = max(-127, min(127, int(dx)))
    dy = max(-127, min(127, int(dy)))
    data = (bytes([0x01, int(buttons) & 0x1F])
            + dx.to_bytes(1, "little", signed=True)
            + dy.to_bytes(1, "little", signed=True)
            + b"\x00")
    return _frame(CMD_MOUSE_REL, data)


class HidUnavailable(RuntimeError):
    """串口打不开 / 芯片没应答。"""


class HidKeyboard:
    """持有串口，维护"当前按住的键"，每次变化发一帧全量状态。

    用法上它就是一个 `sender(name, down)`，可以直接塞给 bot.Bot。
    """

    def __init__(self, port, baud=None, timeout=0.05):
        self.port = str(port).upper()
        self._baud_candidates = ((int(baud),) if baud is not None
                                 else (DEFAULT_BAUD, FALLBACK_BAUD))
        self.baud = self._baud_candidates[0]
        self._down = set()
        self._mouse_buttons = 0
        self._lock = threading.Lock()
        self._ser = None
        self._write_count = 0
        self._open(timeout)

    # ---- 串口 ----
    def _open(self, timeout):
        try:
            import serial  # 延迟导入：没装 pyserial 时软件注入还能照常跑
        except ImportError as e:  # pragma: no cover
            raise HidUnavailable("没装 pyserial") from e
        last_error = None
        for baud in self._baud_candidates:
            ser = None
            try:
                # write_timeout=0 才会立即返回；非零会让 pyserial 调用
                # GetOverlappedResult 等整帧真正发完，鼠标每帧都会多等 10~16ms。
                ser = serial.Serial(self.port, int(baud), timeout=timeout,
                                    write_timeout=0)
                ser.reset_input_buffer()
                # 用 INFO 命令确认这个波特率真的能通，不能只看串口有没有打开。
                ser.write(_frame(CMD_INFO))
                t0 = time.monotonic()
                buf = b""
                deadline = t0 + max(0.05, float(timeout))
                while time.monotonic() < deadline:
                    buf += ser.read(32)
                    if len(buf) >= 6 and buf[:2] == FRAME_HEAD:
                        break
                if buf[:2] != FRAME_HEAD:
                    raise HidUnavailable(f"{self.port} 在 {int(baud)} 波特率无应答")
                ser.reset_input_buffer()
                self._ser = ser
                self.baud = int(baud)
                return
            except Exception as e:  # noqa: BLE001
                last_error = e
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:  # noqa: BLE001
                        pass
        raise HidUnavailable(f"{self.port} 打不开: {last_error}") from last_error

    @property
    def alive(self):
        return self._ser is not None and self._ser.is_open

    def close(self):
        with self._lock:
            try:
                if self.alive:
                    self._write(keyboard_frame(0, ()))   # 先松开一切再关，别让键卡住
                    self._write(relative_mouse_frame(buttons=0))
                    try:
                        self._ser.flush()
                    except Exception:  # noqa: BLE001
                        pass
                    self._ser.close()
            except Exception:  # noqa: BLE001
                pass
            self._ser = None
            self._down.clear()
            self._mouse_buttons = 0

    # ---- 发送 ----
    def _write(self, data):
        if not self.alive:
            raise HidUnavailable("串口已关闭")
        # 芯片每帧都会回 6 字节 ACK。逐帧 PurgeComm 会增加串口延迟，
        # 批量清一次即可，默认 4KB 输入缓冲足够容纳。
        count = getattr(self, "_write_count", 0) + 1
        self._write_count = count
        if count % 32 == 0:
            try:
                if self._ser.in_waiting:
                    self._ser.reset_input_buffer()
            except Exception:  # noqa: BLE001
                pass
        n = self._ser.write(data)
        if n != len(data):
            raise HidUnavailable(f"只写进去 {n}/{len(data)} 字节")

    def _flush_state(self):
        ctrl, codes = 0, []
        # 按名字排序：set 的遍历顺序不固定，不排的话同样一组键会发出不同字节序的帧，
        # 测试就没法断言了（对芯片来说两者等价，但可复现更重要）。
        for name in sorted(self._down):
            ctrl |= MOD.get(name, 0) | MOD_EXT.get(name, 0)
            c = hid_code(name)
            if c is not None and c not in codes:
                codes.append(c)
        if len(codes) > 6:
            raise HidUnavailable(f"同时按了 {len(codes)} 个键，超过 HID 上限 6")
        self._write(keyboard_frame(ctrl, codes))

    def set_keys(self, names, down, force=False):
        """一次更新多个键并只发一帧；组合键可同时按下或同时松开。

        force=True 会强制重发全量状态：抬起用于清掉机端残留，按下用于覆盖
        偶发丢失的状态帧。默认 False 仍只在状态变化时发送。
        """
        changes = set(names)
        with self._lock:
            if down:
                changes.difference_update(self._down)
                if not changes:
                    if not force:
                        return
                else:
                    self._down.update(changes)
            else:
                changes.intersection_update(self._down)
                if not changes and not force:
                    return
                self._down.difference_update(changes)
            self._flush_state()

    def __call__(self, name, down, force=False):
        """sender 接口：name 见 NAMES（含可配置键名），down=True 按下。"""
        self.set_keys((name,), down, force=force)

    def release_all(self, force=False):
        with self._lock:
            mouse_held = int(getattr(self, "_mouse_buttons", 0) or 0)
            if not self._down and not mouse_held and not force:
                return
            self._down.clear()
            self._mouse_buttons = 0
            self._flush_state()
            if mouse_held or force:
                # 键盘全零帧不会清鼠标按键；CH9329 的鼠标状态是独立的。
                self._write(relative_mouse_frame(buttons=0))

    def hold(self, name, ms=60):
        self(name, True)
        time.sleep(max(1, int(ms)) / 1000.0)
        self(name, False)

    def move_mouse_abs(self, x, y, width, height):
        """用硬件鼠标把光标移到目标机屏幕坐标。"""
        with self._lock:
            self._write(absolute_mouse_frame(x, y, width, height))

    def move_mouse_rel(self, dx=0, dy=0):
        """按相对帧移动硬件鼠标；相对帧可以跨到第二个显示器。"""
        dx, dy = int(dx), int(dy)
        with self._lock:
            while dx or dy:
                step_x = max(-127, min(127, dx))
                step_y = max(-127, min(127, dy))
                self._write(relative_mouse_frame(step_x, step_y))
                dx -= step_x
                dy -= step_y

    def send_mouse_button(self, down=True, button="left"):
        """按下或松开硬件鼠标键，不改变坐标；button 支持 left / right。"""
        mask = MOUSE_BTN_RIGHT if button == "right" else MOUSE_BTN_LEFT
        with self._lock:
            buttons = int(getattr(self, "_mouse_buttons", 0) or 0)
            buttons = ((buttons | mask) if down else (buttons & ~mask)) & 0x1F
            self._mouse_buttons = buttons
            self._write(relative_mouse_frame(buttons=buttons))

    def info(self):
        """读芯片应答，确认对面真的是 CH9329。"""
        with self._lock:
            if not self.alive:
                raise HidUnavailable("串口已关闭")
            self._ser.reset_input_buffer()
            self._ser.write(_frame(CMD_INFO))
            t0 = time.time()
            buf = b""
            while time.time() - t0 < 0.4:
                buf += self._ser.read(32)
                if len(buf) >= 6:
                    break
        if buf[:2] != FRAME_HEAD:
            raise HidUnavailable("芯片没有应答（不是 CH9329，或者波特率不对）")
        return buf.hex(" ").upper()


def probe(port, baud=None, timeout=0.25, retries=3):
    """试一下这个口是不是 CH9329。只读不写键盘，安全。

    启动页与软件回退前会探测硬件。CH9329 在 USB/串口刚打开时偶尔来不及
    返回 INFO，单次 250ms 超时会造成错误提权；这里默认做三次短重试。
    """
    try:
        import serial
    except ImportError:  # pragma: no cover
        return False
    candidates = ((int(baud),) if baud is not None
                  else (DEFAULT_BAUD, FALLBACK_BAUD))
    for rate in candidates:
        for attempt in range(max(1, int(retries))):
            try:
                with serial.Serial(port, int(rate), timeout=timeout) as s:
                    s.reset_input_buffer()
                    s.write(_frame(CMD_INFO))
                    t0 = time.time()
                    buf = b""
                    while time.time() - t0 < timeout:
                        buf += s.read(32)
                        if len(buf) >= 6:
                            break
                    if buf[:2] == FRAME_HEAD:
                        return True
            except Exception:  # noqa: BLE001
                pass
            if attempt + 1 < retries:
                time.sleep(0.06)
    return False


def list_ports():
    """返回 [(port, desc)]，按"像 CH343"的程度排前面。"""
    try:
        from serial.tools import list_ports as lp
    except ImportError:  # pragma: no cover
        return []
    out = []
    for p in lp.comports():
        desc = f"{p.description or ''} {p.hwid or ''}".strip()
        if any(h.lower() in desc.lower() for h in SKIP_HINTS):
            continue
        rank = 0 if any(h.lower() in desc.lower() for h in CH34X_HINTS) else 1
        out.append((rank, p.device, desc))
    out.sort()
    return [(dev, desc) for _, dev, desc in out]


def find_port(timeout=0.25):
    """扫一遍串口，找到能应答 CH9329 的那个。找不到返回 None。"""
    for dev, _desc in list_ports():
        if probe(dev, timeout=timeout):
            return dev
    return None
