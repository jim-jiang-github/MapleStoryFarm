# -*- coding: utf-8 -*-
"""键位表：动作名 / KeyboardEvent.code → 虚拟键码，以及给人看的键名。"""
from __future__ import annotations




# ---------------- 键位 ----------------
# 用户的设置：Ctrl 攻击、Alt 跳、方向键（只会用到左右）、8/9/0 喝药、Z 拾取。
# 这里存虚拟键码（VK），扫描码运行时用 MapVirtualKeyW 换，免得手抄扫描码抄错。
# 冒险岛默认快捷槽 1~8：Shift / Ctrl / Ins / Home / PgUp / End / Del / PgDn。
SLOT_VK = {
    "slot1": 0xA0, "slot2": 0xA2, "slot3": 0x2D, "slot4": 0x24,
    "slot5": 0x21, "slot6": 0x23, "slot7": 0x2E, "slot8": 0x22,
}
SLOT_LABEL = {f"slot{i}": f"快捷{i}" for i in range(1, 9)}

VK = {
    "attack": 0x11,   # Ctrl
    "jump": 0x12,     # Alt
    "left": 0x25,
    "right": 0x27,
    "up": 0x26,       # ← 自动寻路爬绳/梯子要用（挂机打怪用不到）
    "down": 0x28,     # ← 自动寻路下绳/下跳要用
    "pick": 0x5A,     # Z
    "pot8": 0x38,
    "pot9": 0x39,
    "pot0": 0x30,
    **SLOT_VK,
}
# 方向键是「扩展键」，不加 KEYEVENTF_EXTENDEDKEY 的话游戏收到的是小键盘那一套
EXTENDED = {"left", "right", "up", "down"}
POT_KEYS = ("pot8", "pot9", "pot0")
POT_LABEL = {"pot8": "8", "pot9": "9", "pot0": "0"}

# 备用药水键（前端抓的是 KeyboardEvent.code）只认这一批——游戏里真能绑键用的。
CODE_VK = {
    **{f"Key{chr(65 + i)}": 0x41 + i for i in range(26)},        # A..Z
    **{f"Digit{i}": 0x30 + i for i in range(10)},                # 主键盘 0..9
    **{f"Numpad{i}": 0x60 + i for i in range(10)},               # 小键盘 0..9
    **{f"F{i}": 0x70 + i - 1 for i in range(1, 13)},             # F1..F12
    "ShiftLeft": 0xA0, "ShiftRight": 0xA1,
    "ControlLeft": 0xA2, "ControlRight": 0xA3,
    "AltLeft": 0xA4, "AltRight": 0xA5,
    "Space": 0x20, "Enter": 0x0D,
    "Insert": 0x2D, "Delete": 0x2E, "Home": 0x24, "End": 0x23,
    "PageUp": 0x21, "PageDown": 0x22,
    "Semicolon": 0xBA, "Quote": 0xDE, "Comma": 0xBC, "Period": 0xBE,
    "Slash": 0xBF, "Backslash": 0xDC, "BracketLeft": 0xDB, "BracketRight": 0xDD,
    "Minus": 0xBD, "Equal": 0xBB,
    "Escape": 0x1B, "Backspace": 0x08, "Tab": 0x09, "CapsLock": 0x14,
    "NumLock": 0x90, "ScrollLock": 0x91, "PrintScreen": 0x2C,
    "Pause": 0x13, "ContextMenu": 0x5D, "Backquote": 0xC0,
    "IntlBackslash": 0xE2,
    **SLOT_VK,
}
# 这些键的扫描码不带扩展标志会被游戏当成小键盘那套
CODE_EXTENDED = ({"Insert", "Delete", "Home", "End", "PageUp", "PageDown"}
                 | {f"slot{i}" for i in range(3, 9)})


def _key_label(name):
    """状态栏里给人看的键名。"""
    if name in SLOT_LABEL:
        return SLOT_LABEL[name]
    if name in POT_LABEL:
        return POT_LABEL[name]
    if name.startswith("Key"):
        return name[3:]
    if name.startswith("Digit"):
        return name[5:]
    if name.startswith("Numpad"):
        return "小" + name[6:]
    return {"Insert": "Ins", "Delete": "Del", "PageUp": "PgUp",
            "PageDown": "PgDn", "ShiftLeft": "LShift", "ShiftRight": "RShift",
            "ControlLeft": "LCtrl", "ControlRight": "RCtrl",
            "Space": "空格", "Enter": "回车", "Escape": "Esc",
            "Backspace": "退格", "Tab": "Tab", "CapsLock": "CapsLock",
            "NumLock": "NumLock", "ScrollLock": "ScrollLock",
            "PrintScreen": "PrtSc", "Pause": "Pause",
            "IntlBackslash": "\\",
            }.get(name, name)
