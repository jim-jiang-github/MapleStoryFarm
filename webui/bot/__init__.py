# -*- coding: utf-8 -*-
"""自动打怪（挂机）：读检测结果，决定按哪个键。

为什么单独一个包：这段代码全是「什么时候按什么」。跟抓屏、推理混在一起，
出问题时分不清是识别错了还是按键节奏错了。这里只负责：拿一份当前状态快照 →
按优先级决定动作 → 发按键。识别、跟踪、血条都在 vision/ 里，由 runtime/botrun.py
拼成状态快照、通过 get_state 回调喂进来。

优先级（每 20ms 一轮）：
  1) 血低于门限 → 喝药（有独立冷却，默认 3 秒）
  2) 全程按拾取键（默认 130ms 一次，无脑一直按）
  3) 技能选择：按列表顺序（= 严格优先级）逐个算判定框（skill_rects，画面上画的
     就是它们，与怪物框有交集才算罩到）。从第一个罩到怪且自身 CD 已转好的技能
     开始触发；前面技能没转好就顺延到下一个，全部没转好则等第一个。
     地面框罩到 → 转向 + 按技能键（150ms 防抖底线，节奏由各技能 CD 管）；只在跳放框里 →
     跳（Alt）→ 100ms → 技能键。范围只盖一边的技能每刀前重新点一次方向键
     对正——朝向读不到，宁可按一下也不空放
  4) 有目标但所有技能都罩不到 → 朝它走（只按左右，这个场景没有纵向移动）
  5) 视野内没目标 → 圈了小地图范围就从左扫到右找怪（到边才掉头）；
     没圈范围就站在原地等（旧的定时换向巡逻已删）

安全前提，必须遵守：
  **只有游戏窗口在前台时才发按键。** 否则等于往当前获得焦点的窗口里打字/点鼠标。
  一旦失焦立刻松开所有按住的键，避免方向键卡在按下状态导致角色一直跑。

按键出口有两个（见 inputs/sender.py 的 Sender）：
  hid  = CH9329F 硬件（串口转 USB HID），目标机收到的是真实 USB 键盘报文；
  soft = SendInput + 扫描码（KEYEVENTF_SCANCODE），系统里带 LLKHF_INJECTED 标记。
游戏多半走 DirectInput/Raw Input，读的是扫描码 —— PostMessage 那种窗口消息它不看；
而带反外挂的游戏还会把带注入标记的按键认出来。所以优先硬件。

包内分工：
  config.py    默认值、取值范围清洗、读写 botconf.json
  geometry.py  身体框 / 技能判定框 / 走位边界（纯函数，画面叠加也用同一份）
  tuning.py    出手节奏的手感常量
  brain.py     Bot：决策线程
按键出口在 inputs/（keymap / sendinput / hid / sender）。
"""
from bot.brain import Bot
from bot.config import (CONF_FILE, DEFAULTS, clamp_cfg, load_cfg,
                        norm_skill_rect, save_cfg)
from bot.geometry import (MM_DOT_STALE, WALK_CHASE_MARGIN, WALK_HUD_SIDE,
                          char_body_box, skill_rects, skill_scale,
                          walk_x_limits)
from bot.tuning import MOVE_FACE_PX
from inputs.sender import Sender

__all__ = ["Bot", "Sender", "CONF_FILE", "DEFAULTS", "clamp_cfg", "load_cfg",
           "save_cfg", "MM_DOT_STALE", "WALK_CHASE_MARGIN", "WALK_HUD_SIDE",
           "char_body_box", "norm_skill_rect", "skill_rects", "skill_scale",
           "walk_x_limits", "MOVE_FACE_PX"]
