# -*- coding: utf-8 -*-
"""软件注入出口：SendInput + 扫描码（KEYEVENTF_SCANCODE）。

游戏多半走 DirectInput / Raw Input，读的是扫描码——PostMessage 那种窗口消息它不看。
系统里这些按键带 LLKHF_INJECTED 标记，带反外挂的游戏能认出来，所以有硬件时优先走硬件
（见 inputs/hid.py）。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

from inputs import keymap


KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

_u32 = ctypes.WinDLL("user32", use_last_error=True)


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _scan_of(name):
    vk = keymap.VK[name]
    sc = _u32.MapVirtualKeyW(vk, 0)      # MAPVK_VK_TO_VSC
    return int(vk), int(sc)


_SCAN = {name: _scan_of(name) for name in keymap.VK}


def _scan_for(name):
    """主键位查表；备用快捷键（KeyboardEvent.code）运行时换算并缓存。"""
    s = _SCAN.get(name)
    if s is None:
        vk = keymap.CODE_VK.get(name)
        if vk is None:
            raise KeyError(name)
        s = _SCAN[name] = (int(vk), int(_u32.MapVirtualKeyW(vk, 0)))
    return s


def send_key(name, down):
    """发一次按键（down=True 按下，False 抬起）。名字见 VK 和 CODE_VK。

    返回 SendInput 的返回值：<1 表示系统没接受这次注入（比如被 UIPI 拦了）。
    """
    _, sc = _scan_for(name)
    flags = KEYEVENTF_SCANCODE | (0 if down else KEYEVENTF_KEYUP)
    if name in keymap.EXTENDED or name in keymap.CODE_EXTENDED:
        flags |= KEYEVENTF_EXTENDEDKEY
    inp = _INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(0, sc, flags, 0, 0)))
    return _u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
