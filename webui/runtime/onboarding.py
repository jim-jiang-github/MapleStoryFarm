# -*- coding: utf-8 -*-
"""新手任务执行器。

任务 1：灯泡接取任务 → 对话接受 → 书本交付 → 对话确认。
任务 2（罗杰和苹果）：接取对话 → 打开道具栏 → 使用罗杰的苹果 →
点击书本交付 → 完成对话。

入口只由 WebUI 按钮触发，不在后台自行操作。当前资源包覆盖进入游戏后的
操作说明弹窗、任务提示气泡和对话“下一页”按钮。点击始终
走当前选中的全局键鼠出口，并复用组队模块的坐标映射、落点校验和 UIPI 检查。
"""
from __future__ import annotations

import json
import math
import threading
import time

import cv2
import numpy as np

from capture import screen, window
from infra import paths as apppaths
from runtime import partyinvite


ROOT = apppaths.RES_DIR.parent
# 新手任务暂时屏蔽：保留内部实现便于恢复，入口和状态都标记为不可用。
ENABLED = False
BASE_OPERATION_FILE = ROOT / "assets" / "onboarding" / "baseoperation.png"
STEP_ICON_FILE = ROOT / "assets" / "onboarding" / "step2_icon.png"
NEXT_BUTTON_FILE = ROOT / "assets" / "onboarding" / "next_button.png"
ACCEPT_BUTTONS_FILE = ROOT / "assets" / "onboarding" / "accept_buttons.png"
QUEST_CONFIRM_FILE = ROOT / "assets" / "onboarding" / "quest_confirm.png"
QUEST_COMPLETE_TOAST_FILE = ROOT / "assets" / "onboarding" / "quest_complete_toast.png"
TASK3_TOAST_FILE = ROOT / "assets" / "onboarding" / "task3_complete_toast.png"
TASK4_CTRL_FILE = ROOT / "assets" / "onboarding" / "task4_ctrl_prompt.png"
BOOK_ICON_FILE = ROOT / "assets" / "onboarding" / "book_icon.png"
QUEST2_MARKER_FILE = ROOT / "assets" / "onboarding" / "quest2_marker.png"
QUEST2_INVENTORY_FILE = ROOT / "assets" / "onboarding" / "quest2_inventory.png"
QUEST2_APPLE_FILE = ROOT / "assets" / "onboarding" / "quest2_apple.png"
TASK3_SCROLL_FILE = ROOT / "assets" / "onboarding" / "task3_scroll.png"
SKILL_SNAIL_ROW_FILE = ROOT / "assets" / "onboarding" / "skill_snail_row.png"
SKILL_PLUS_FILE = ROOT / "assets" / "onboarding" / "skill_plus.png"
QUIZ_MAGICIAN_FILE = ROOT / "assets" / "onboarding" / "quiz_magician.png"
QUIZ_FLY_NORTH_FILE = ROOT / "assets" / "onboarding" / "quiz_fly_north.png"

# 模板来自 1366x768 画面。常见分辨率按模板宽度比例缩放，同时保留常用
# 缩放档位，防止客户端 DPI / 截图缩放造成 1~2px 误差。
REFERENCE_WIDTH = 1366.0
SCALES = (0.50, 2.0 / 3.0, 0.75, 0.80, 0.90, 0.95, 1.00,
          1.05, 1.10, 1.25, 1.50)
MATCH_THRESH = 0.82
ICON_MATCH_THRESH = 0.80
# 实测真实“下一页”按钮为 0.97~1.00；技能/教程窗口里的相似装饰会落到
# 0.84~0.86，阈值必须高于误匹配区间。
NEXT_MATCH_THRESH = 0.90
ACCEPT_MATCH_THRESH = 0.90
QUEST_CONFIRM_MATCH_THRESH = 0.90
QUEST_TOAST_MATCH_THRESH = 0.88
TASK3_TOAST_MATCH_THRESH = 0.65
TASK4_CTRL_MATCH_THRESH = 0.70
BOOK_MATCH_THRESH = 0.80
QUEST2_MARKER_MATCH_THRESH = 0.80
QUEST2_INVENTORY_MATCH_THRESH = 0.85
QUEST2_APPLE_MATCH_THRESH = 0.82
TASK3_SCROLL_MATCH_THRESH = 0.85
SKILL_ROW_MATCH_THRESH = 0.80
SKILL_PLUS_MATCH_THRESH = 0.88
QUIZ_OPTION_MATCH_THRESH = 0.88
MATCH_ROI = (0.12, 0.08, 0.88, 0.88)
MARKER_ROI = (0.02, 0.08, 0.98, 0.88)
NEXT_ROI = (0.05, 0.05, 0.98, 0.95)
TOAST_ROI = (0.65, 0.75, 0.96, 0.98)
TASK4_CTRL_ROI = (0.15, 0.30, 0.98, 0.72)
TASK2_ROI = (0.55, 0.10, 0.98, 0.85)
SKILL_ROI = (0.45, 0.05, 0.98, 0.75)

# 模板左上角到“确定”按钮中心的偏移（在 517x263 模板内测得）。
CONFIRM_REL = (494.0, 251.0)
STEP_DELAY_S = 0.35
WAIT_TIMEOUT_S = 5.0
ICON_WAIT_S = 8.0
CLOSED_TIMEOUT_S = 3.0
CONFIRM_ATTEMPTS = 2
ICON_CLICK_REL = (35.0, 25.0)
NEXT_CLICK_REL = (24.5, 10.5)
ACCEPT_CLICK_REL = (30.0, 8.5)
QUEST_CONFIRM_CLICK_REL = (26.0, 8.0)
NEXT_CLICK_LIMIT = 30
FINAL_NEXT_LIMIT = 20
NEXT_STABLE_MISS = 3
NEXT_WAIT_S = 3.0
ACCEPT_WAIT_S = 3.0
TOAST_WAIT_S = 2.0
BOOK_WAIT_S = 6.0
BOOK_QUICK_WAIT_S = 1.5
BOOK_DIALOG_LIMIT = 3
NEXT_CLICK_DELAY_S = 0.25
TRACE_LIMIT = 40
TASK2_DIALOG_LIMIT = 30
TASK2_DIALOG_CLOSED_MISS = 6
TASK2_INVENTORY_WAIT_S = 3.0
TASK2_APPLE_WAIT_S = 3.0
TASK2_APPLE_ATTEMPTS = 8
QUEST2_APPLE_CLICK_REL = (14.0, 22.0)
SKILL_WAIT_S = 5.0
SKILL_CLOSE_WAIT_S = 3.0
SKILL_POINT_ATTEMPTS = 10
SKILL_PLUS_CLICK_REL = (10.0, 7.5)
QUEST3_MARKER_CLICK_REL = (24.0, 22.0)
QUEST2_MARKER_CLICK_REL = (32.0, 25.0)
SKILL_PLUS_MIN_ORANGE = 0.08
MAP_WALK_WAIT_S = 90.0
MAP_SWITCH_WAIT_S = 12.0
PORTAL_UP_ATTEMPTS = 3

TASK1_STEP_DEFS = (
    ("focus", "前置游戏窗口"),
    ("base", "确认基础操作说明"),
    ("icon", "点击任务图标"),
    ("next", "连续点击下一页"),
    ("accept", "接受任务"),
    ("confirm", "点击确定"),
    ("finish", "领取完成"),
    ("book_icon", "点击书本图标"),
    ("book_next", "完成书本对话"),
    ("book_finish", "任务 1 完成"),
)

TASK2_STEP_DEFS = (
    ("t2_focus", "前置游戏窗口"),
    ("t2_accept", "接取罗杰和苹果"),
    ("t2_inventory", "打开道具栏"),
    ("t2_apple", "使用罗杰的苹果"),
    ("t2_return", "点击罗杰书本交付"),
    ("t2_dialog", "完成任务对话"),
    ("t2_finish", "任务 2 完成"),
)

SKILL_STEP_DEFS = (
    ("skill_window", "识别技能窗口"),
    ("skill_add", "给蜗牛投掷术加点"),
    ("skill_done", "技能加点完成"),
    ("skill_close", "关闭技能窗口"),
)

MAP_STEP_DEFS = (
    ("map_walk", "寻路到下一地图传送门"),
    ("map_enter", "进入传送门"),
    ("map_switch", "切换下一地图"),
)

TASK3_STEP_DEFS = (
    ("t3_focus", "前置游戏窗口"),
    ("t3_accept", "接取任务 3"),
    ("t3_progress", "推进任务 3 对话"),
    ("t3_enter_house", "进入右侧房屋"),
    ("t3_talk_san", "与珊对话"),
    ("t3_return", "返回妮娜"),
    ("t3_finish", "任务 3 完成"),
)

TASK4_STEP_DEFS = (
    ("t4_focus", "前置游戏窗口"),
    ("t4_accept", "接取任务 4"),
    ("t4_progress", "执行任务 4"),
    ("t4_finish", "任务 4 完成"),
)

TASK5_STEP_DEFS = (
    ("t5_focus", "前置游戏窗口"),
    ("t5_walk", "前往任务 5 NPC"),
    ("t5_accept", "点击任务 5 气泡"),
    ("t5_dialog", "接取任务 5 对话"),
    ("t5_finish", "任务 5 完成"),
    ("t5_next_map", "前往下一路口"),
    ("t5_newquest", "检查沿途新任务"),
)

TASK6_STEP_DEFS = (
    ("t6_focus", "前置游戏窗口"),
    ("t6_walk", "前往任务 6 NPC"),
    ("t6_accept", "点击任务 6 气泡"),
    ("t6_dialog", "接取任务 6 对话"),
    ("t6_hunt", "打猎 10 只蜗牛"),
    ("t6_return", "返回 NPC 交付任务"),
    ("t6_finish", "任务 6 完成"),
)

STEP_DEFS = (TASK1_STEP_DEFS + TASK2_STEP_DEFS + SKILL_STEP_DEFS
             + MAP_STEP_DEFS + TASK3_STEP_DEFS + TASK4_STEP_DEFS
             + TASK5_STEP_DEFS + TASK6_STEP_DEFS)

TASK_GROUPS = (
    ("task1", "任务 1",
     "灯泡接取 → 对话接受 → 书本交付 → 对话确认",
     ("focus", "base", "icon", "next", "accept", "confirm", "finish",
      "book_icon", "book_next", "book_finish")),
    ("task2", "任务 2 · 罗杰和苹果",
     "接取任务 → 打开道具栏 → 使用苹果 → 书本交付 → 完成对话",
     ("t2_focus", "t2_accept", "t2_inventory", "t2_apple",
      "t2_return", "t2_dialog", "t2_finish")),
    ("skill", "技能 · 蜗牛投掷术",
     "识别技能窗口 → 使用当前技能点加蜗牛投掷术 → 验证加点完成 → 关闭窗口",
     ("skill_window", "skill_add", "skill_done", "skill_close")),
    ("travel", "地图 · 下一张",
     "模板定位传送门 → 自动寻路 → 上键进入 → 重新匹配下一地图",
     ("map_walk", "map_enter", "map_switch")),
    ("task3", "任务 3 · 妮娜",
     "接取任务 → 对话 → 进入右侧房屋 → 与珊对话 → 返回交付",
     ("t3_focus", "t3_accept", "t3_progress", "t3_enter_house",
      "t3_talk_san", "t3_return", "t3_finish")),
    ("task4", "任务 4 · 迈德",
     "蘑菇村东入口任务接取与自动执行",
     ("t4_focus", "t4_accept", "t4_progress", "t4_finish")),
    ("task5", "任务 5 · 罗宾",
     "自动寻路到罗宾 → 接取与交付 → 前往下一路口 → 检查新任务",
     ("t5_focus", "t5_walk", "t5_accept", "t5_dialog",
      "t5_finish", "t5_next_map", "t5_newquest")),
    ("task6", "任务 6 · 右侧 NPC",
     "接取打猎蜗牛 → 前往下一地图击杀 10 只 → 返回 NPC 交付",
     ("t6_focus", "t6_walk", "t6_accept", "t6_dialog",
      "t6_hunt", "t6_return", "t6_finish")),
)

TASK_STEPS = {
    "task1": tuple(item[0] for item in TASK1_STEP_DEFS),
    "task2": tuple(item[0] for item in TASK2_STEP_DEFS),
    "skill": tuple(item[0] for item in SKILL_STEP_DEFS),
    "travel": tuple(item[0] for item in MAP_STEP_DEFS),
    "task3": tuple(item[0] for item in TASK3_STEP_DEFS),
    "task4": tuple(item[0] for item in TASK4_STEP_DEFS),
    "task5": tuple(item[0] for item in TASK5_STEP_DEFS),
    "task6": tuple(item[0] for item in TASK6_STEP_DEFS),
}
TASK_BY_MAP_ID = {
    0: "task1",
    10000: "task2",
    20000: "task3",
    20001: "task3",
    30000: "task4",
    40000: "task5",
    40001: "task6",
}
# 任务与地图挂钩。玩家可能从流程中间开始，当前地图已经越过某任务所在
# 地图时，前面的任务按已完成处理。
TASK_STAGE_ORDER = ("task1", "task2", "task3", "task4", "task5", "task6")
TASK_STAGE_RANK = {key: index for index, key in enumerate(TASK_STAGE_ORDER)}
TASK_STAGE_MAPS = {
    "task1": ("000000000", "000010000"),
    "task2": ("000010000",),
    "task3": ("000020000", "000020001"),
    "task4": ("000030000",),
    "task5": ("000040000",),
    "task6": ("000040000", "000040001"),
}
TASK_FINAL_MAPS = {
    "task1": "000010000",
    "task2": "000010000",
    "task3": "000020001",
    "task4": "000030000",
    "task5": "000040000",
    "task6": "000040001",
}


def _fresh_steps():
    return [
        {"key": key, "label": label, "state": "pending", "detail": ""}
        for key, label in STEP_DEFS
    ]

_lock = threading.RLock()
_state = {
    "running": False,
    "done": False,
    "task": "",
    "step": "待机",
    "last_score": 0.0,
    "last_box": None,
    "clicks": 0,
    "last_click": None,
    "error": "",
    "toast_seen": False,
    "toast_score": 0.0,
    "steps": _fresh_steps(),
    "trace": [],
}
_templates = {}


def _set_step(key, state, detail=""):
    """更新单个步骤状态；所有 UI 状态都来自这份同一个列表。"""
    with _lock:
        for item in _state["steps"]:
            if item["key"] != key:
                continue
            item["state"] = state
            item["detail"] = str(detail or "")
            if state == "running":
                _state["step"] = item["label"]
            return item
    return None


def _fail_running_step(message):
    with _lock:
        for item in _state["steps"]:
            if item["state"] == "running":
                item["state"] = "failed"
                item["detail"] = str(message or "")
                break


def _load_template(name, path):
    if name not in _templates:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            raise RuntimeError(f"模板不可用: {path}")
        bgr = raw[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if raw.shape[2] >= 4:
            mask = raw[:, :, 3]
        else:
            mask = np.full(gray.shape, 255, dtype=np.uint8)
        _templates[name] = (gray, mask)
    return _templates[name]


def _record(stage, message, level="info"):
    item = {
        "time": time.strftime("%H:%M:%S"),
        "stage": stage,
        "level": level,
        "message": str(message),
    }
    with _lock:
        trace = _state["trace"]
        trace.append(item)
        if len(trace) > TRACE_LIMIT:
            del trace[:-TRACE_LIMIT]
    print(f"[onboarding] {item['message']}", flush=True)


def _gray_frame(frame, min_side=64):
    if not isinstance(frame, np.ndarray) or min(frame.shape[:2]) < min_side:
        return None
    image = frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _scale_order(width, height):
    """按当前帧尺寸优先尝试基准缩放，再回退到通用档位。"""
    ratio = float(width) / REFERENCE_WIDTH if width > 0 else 0.0
    ordered = []
    if ratio > 0 and math.isfinite(ratio):
        ordered.append(ratio)
    for value in SCALES:
        if not any(abs(value - old) < 0.002 for old in ordered):
            ordered.append(value)
    return tuple(ordered)


def _scale_candidates(length, scale):
    exact = length * scale
    values = (
        max(1, int(round(exact))),
        max(1, int(math.floor(exact))),
        max(1, int(math.ceil(exact))),
    )
    return tuple(dict.fromkeys(values))


def _match_template(frame, name, path, threshold, roi=MATCH_ROI,
                    exact_only=False, min_side=64):
    """多缩放带掩码模板匹配，返回 (score, x, y, w, h, scale)。"""
    gray = _gray_frame(frame, min_side=min_side)
    if gray is None:
        return None
    template, mask = _load_template(name, path)
    height, width = gray.shape[:2]
    x0 = max(0, int(width * roi[0]))
    y0 = max(0, int(height * roi[1]))
    x1 = min(width, int(width * roi[2]))
    y1 = min(height, int(height * roi[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    search = gray[y0:y1, x0:x1]
    best = None
    scale_order = _scale_order(width, height)
    if exact_only:
        scale_order = scale_order[:1]
    for scale_index, scale in enumerate(scale_order):
        for tw in _scale_candidates(template.shape[1], scale):
            if tw > search.shape[1]:
                continue
            for th in _scale_candidates(template.shape[0], scale):
                if th > search.shape[0]:
                    continue
                tpl = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
                msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                result = cv2.matchTemplate(
                    search, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
                result = np.nan_to_num(result, nan=-1.0, posinf=-1.0,
                                       neginf=-1.0)
                _min, score, _minloc, loc = cv2.minMaxLoc(result)
                if not np.isfinite(score):
                    continue
                if best is None or score > best[0]:
                    best = (float(score), int(loc[0]), int(loc[1]),
                            tw, th, scale)
        # 基准比例命中时立即返回，避免一次点击扫描十几组尺寸。
        if scale_index == 0 and best is not None and best[0] >= threshold:
            break
    if best is None or best[0] < threshold:
        return None
    score, x, y, tw, th, scale = best
    patch = search[y:y + th, x:x + tw]
    if patch.size == 0 or float(patch.std()) < 2.0:
        return None
    return score, x0 + x, y0 + y, tw, th, scale


def match_baseoperation(frame):
    return _match_template(frame, "baseoperation", BASE_OPERATION_FILE,
                           MATCH_THRESH)


def match_step_icon(frame, exact_only=False):
    # step2_icon.png 的 alpha 只保留气泡与鼠标的稳定轮廓，灯泡发光和
    # 鼠标左键会闪烁，背景与下方人物也已从掩码中排除。
    return _match_template(frame, "step_icon", STEP_ICON_FILE,
                           ICON_MATCH_THRESH, roi=MARKER_ROI,
                           exact_only=exact_only)


def match_next_button(frame):
    return _match_template(frame, "next_button", NEXT_BUTTON_FILE,
                           NEXT_MATCH_THRESH, roi=NEXT_ROI)


def match_accept_buttons(frame):
    # 同时匹配橙色「接受」和粉色「拒绝」，避免把其他橙色按钮误认成任务接受。
    return _match_template(frame, "accept_buttons", ACCEPT_BUTTONS_FILE,
                           ACCEPT_MATCH_THRESH, roi=NEXT_ROI,
                           exact_only=True)


def match_quest_confirm(frame):
    return _match_template(frame, "quest_confirm", QUEST_CONFIRM_FILE,
                           QUEST_CONFIRM_MATCH_THRESH, roi=NEXT_ROI)


def match_quest_complete_toast(frame):
    # 遮罩忽略任务名称，只识别右下角「任务完成！」头部和图标。
    return _match_template(frame, "quest_complete_toast",
                           QUEST_COMPLETE_TOAST_FILE,
                           QUEST_TOAST_MATCH_THRESH, roi=TOAST_ROI)


def match_task3_complete_toast(frame):
    """识别任务 3 的“任务完成！”提示，掩码只保留标题白字和信封图标。"""
    match = _match_template(frame, "task3_complete_toast",
                            TASK3_TOAST_FILE,
                            TASK3_TOAST_MATCH_THRESH, roi=TOAST_ROI)
    if match is None or match[5] < 0.90 or match[0] < 0.85:
        return None
    return match


def match_task4_ctrl_prompt(frame):
    """识别小石球上方的 Ctrl 教学提示，用来锁定本次任务目标。"""
    match = _match_template(frame, "task4_ctrl_prompt",
                            TASK4_CTRL_FILE,
                            TASK4_CTRL_MATCH_THRESH,
                            roi=TASK4_CTRL_ROI)
    if match is None or match[5] < 0.95:
        return None
    return match


def match_book_icon(frame, exact_only=False):
    # 书本图标带固定鼠标提示，鼠标左键闪烁区域已在掩码中挖空。
    return _match_template(frame, "book_icon", BOOK_ICON_FILE,
                           BOOK_MATCH_THRESH, roi=MARKER_ROI,
                           exact_only=exact_only)


def match_task2_marker(frame):
    """识别任务 2 接取后罗杰头顶的羊皮卷任务气泡。"""
    return _match_template(frame, "task2_marker", QUEST2_MARKER_FILE,
                           QUEST2_MARKER_MATCH_THRESH, roi=MARKER_ROI)


def match_task3_scroll(frame):
    """识别妮娜任务进行中的羊皮卷气泡，掩码排除天空、花朵和人物。"""
    return _match_template(frame, "task3_scroll", TASK3_SCROLL_FILE,
                           TASK3_SCROLL_MATCH_THRESH, roi=MARKER_ROI)


def match_task2_inventory(frame):
    """识别右侧道具栏标题/页签，判断道具栏是否已打开。"""
    return _match_template(frame, "task2_inventory", QUEST2_INVENTORY_FILE,
                           QUEST2_INVENTORY_MATCH_THRESH, roi=TASK2_ROI)


def match_task2_apple(frame):
    """识别道具栏里的罗杰苹果；模板不含数量数字，可连续使用多份。"""
    return _match_template(frame, "task2_apple", QUEST2_APPLE_FILE,
                           QUEST2_APPLE_MATCH_THRESH, roi=TASK2_ROI)


def match_skill_snail_row(frame):
    """识别技能窗口中“蜗牛投掷术”的图标与名称行。"""
    return _match_template(frame, "skill_snail_row", SKILL_SNAIL_ROW_FILE,
                           SKILL_ROW_MATCH_THRESH, roi=SKILL_ROI)


def match_quiz_magician(frame):
    """识别罗宾答题第二题的“魔法师”选项。"""
    return _match_template(frame, "quiz_magician", QUIZ_MAGICIAN_FILE,
                           QUIZ_OPTION_MATCH_THRESH,
                           roi=(0.40, 0.45, 0.65, 0.65))


def match_quiz_fly_north(frame):
    """识别罗宾答题第三题的“飞侠 - 诺特勒斯”选项。"""
    return _match_template(frame, "quiz_fly_north", QUIZ_FLY_NORTH_FILE,
                           QUIZ_OPTION_MATCH_THRESH,
                           roi=(0.40, 0.45, 0.65, 0.65))


def _match_template_in_box(frame, name, path, threshold, box):
    """在 ``box=[x0,y0,x1,y1]`` 像素区域内做同样的多尺度模板匹配。"""
    if frame is None or box is None:
        return None
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    match = _match_template(frame[y0:y1, x0:x1], name, path, threshold,
                            roi=(0.0, 0.0, 1.0, 1.0), min_side=4)
    if match is None:
        return None
    score, x, y, tw, th, scale = match
    return score, x0 + x, y0 + y, tw, th, scale


def _skill_plus_is_enabled(frame, match):
    """模板只负责定位，再检查框内橙色占比判断加号是否可点。"""
    if frame is None or match is None:
        return False
    _score, x, y, width, height, _scale = match
    roi = frame[max(0, y):min(frame.shape[0], y + height),
                max(0, x):min(frame.shape[1], x + width)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = ((hsv[:, :, 0] > 5) & (hsv[:, :, 0] < 32)
              & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 140))
    return float(orange.mean()) >= SKILL_PLUS_MIN_ORANGE


def match_skill_snail_plus(frame, row_match=None):
    """在蜗牛投掷术行右侧做二次模板匹配，只返回仍可点击的橙色加号。"""
    row = row_match if row_match is not None else match_skill_snail_row(frame)
    if row is None:
        return None
    _score, x, y, width, height, _scale = row
    box = [
        x + width * 0.90, y + height * 0.35,
        x + width * 1.35, y + height * 1.55,
    ]
    match = _match_template_in_box(
        frame, "skill_plus", SKILL_PLUS_FILE,
        SKILL_PLUS_MATCH_THRESH, box)
    return match if _skill_plus_is_enabled(frame, match) else None


def _button_frame_point(match):
    _score, x, y, _width, _height, scale = match
    return x + CONFIRM_REL[0] * scale, y + CONFIRM_REL[1] * scale


def _relative_point(match, relative):
    _score, x, y, _width, _height, scale = match
    return x + relative[0] * scale, y + relative[1] * scale


def _click_match(frame, match, relative, kind, *, settle_s=0.04, hold_s=0.05):
    score, x, y, width, height, _scale = match
    cx, cy = _relative_point(match, relative)
    point = partyinvite._screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError(f"无法把 {kind} 映射到屏幕坐标")
    route = partyinvite.click_point(
        point, f"onboarding-{kind}", frame_point=(cx, cy), frame=frame,
        settle_s=settle_s, hold_s=hold_s)
    with _lock:
        _state["clicks"] += 1
        _state["last_click"] = time.time()
        _state["last_score"] = round(score, 3)
        _state["last_box"] = [x, y, width, height]
        _state["error"] = ""
    _record("click", f"点击 {kind} score={score:.3f} "
                      f"frame=({cx:.0f},{cy:.0f}) screen={point} / {route}")
    return route


def _click_confirm(frame, match):
    return _click_match(frame, match, CONFIRM_REL,
                        "baseoperation-confirm")


def _click_icon(frame, match):
    return _click_match(frame, match, ICON_CLICK_REL, "step-icon")


def _click_next(frame, match):
    return _click_match(frame, match, NEXT_CLICK_REL, "next-button")


def _click_accept(frame, match):
    return _click_match(frame, match, ACCEPT_CLICK_REL, "quest-accept")


def _click_quest_confirm(frame, match):
    return _click_match(frame, match, QUEST_CONFIRM_CLICK_REL,
                        "quest-confirm")


def _click_book(frame, match):
    return _click_match(frame, match, (19.0, 18.0), "book-icon")


def _click_task3_marker(frame, match):
    return _click_match(frame, match, QUEST3_MARKER_CLICK_REL,
                        "task3-marker")


def _click_task2_marker(frame, match):
    return _click_match(frame, match, QUEST2_MARKER_CLICK_REL,
                        "task2-marker")


def _find_task_bubble(frame):
    """按优先级识别头顶任务气泡，返回 (类型, 匹配结果)。"""
    for kind, matcher in (
        ("icon", lambda f: match_step_icon(f, exact_only=True)),
        ("icon", match_step_icon),
        ("scroll3", match_task3_scroll),
        ("scroll2", match_task2_marker),
        ("book", lambda f: match_book_icon(f, exact_only=True)),
        ("book", match_book_icon),
    ):
        match = matcher(frame)
        if match is not None:
            return kind, match
    return "", None


def _wait_for_task_bubble(timeout=ICON_WAIT_S):
    deadline = time.monotonic() + timeout
    while True:
        frame = screen.grabber.snapshot()
        kind, match = _find_task_bubble(frame)
        if match is not None:
            return kind, frame, match
        if time.monotonic() >= deadline:
            return "", frame, None
        time.sleep(0.15)


def _click_task_bubble(kind, frame, match):
    if kind == "icon":
        return _click_icon(frame, match)
    if kind == "scroll3":
        return _click_task3_marker(frame, match)
    if kind == "scroll2":
        return _click_task2_marker(frame, match)
    if kind == "book":
        return _click_book(frame, match)
    raise RuntimeError(f"未知的任务气泡类型：{kind}")


def _click_task2_apple(frame, match):
    """双击道具栏里的苹果；第一下不挪走鼠标，第二下后才停到右上角。"""
    score, x, y, width, height, scale = match
    cx, cy = _relative_point(match, QUEST2_APPLE_CLICK_REL)
    point = partyinvite._screen_point(frame, cx, cy)
    if point is None:
        raise RuntimeError("无法把罗杰苹果映射到屏幕坐标")
    route = partyinvite.click_point(
        point, "task2-apple-1", frame_point=(cx, cy), frame=frame,
        park=False)
    time.sleep(0.09)
    route = partyinvite.click_point(
        point, "task2-apple-2", frame_point=(cx, cy), frame=frame,
        park=True)
    with _lock:
        _state["clicks"] += 2
        _state["last_click"] = time.time()
        _state["last_score"] = round(score, 3)
        _state["last_box"] = [x, y, width, height]
        _state["error"] = ""
    _record("click", f"双击 task2-apple score={score:.3f} "
                      f"frame=({cx:.0f},{cy:.0f}) screen={point} / {route}")
    return route


def _lie_running():
    try:
        from runtime import lie
        return bool(lie._state.get("running"))
    except Exception:  # noqa: BLE001
        return False


def _has_game_window():
    """抓屏器或窗口枚举任一看到游戏，未前置/最小化时也能开始恢复。"""
    if screen.grabber.window_found:
        return True
    try:
        return bool(window.find_game_window())
    except Exception:  # noqa: BLE001
        return False


def _hid_alt_tab_once():
    """通过当前全局输入出口发送一次系统级 Alt+Tab。"""
    from runtime import botrun

    sender = getattr(botrun.game_bot, "sender", None)
    if sender is None or not getattr(sender, "_started", True):
        return False
    if partyinvite.input_route() != "hid":
        return False
    begin = getattr(sender, "begin_exclusive", None)
    exclusive = bool(begin("onboarding-focus") if callable(begin) else True)
    if not exclusive:
        return False
    try:
        release_all = getattr(sender, "release_all", None)
        if callable(release_all):
            release_all()
        sender.set_keys(("AltLeft",), True, force=True)
        time.sleep(0.04)
        sender.set_keys(("AltLeft", "Tab"), True, force=True)
        time.sleep(0.08)
        sender.set_keys(("Tab",), False, force=True)
        time.sleep(0.04)
        sender.set_keys(("AltLeft",), False, force=True)
        return True
    except Exception:  # noqa: BLE001
        try:
            sender.release_all()
        except Exception:  # noqa: BLE001
            pass
        return False
    finally:
        end = getattr(sender, "end_exclusive", None)
        if callable(end):
            end("onboarding-focus")


def _focus_game():
    last_message = ""
    for _attempt in range(2):
        stamp = screen.grabber.stamp()
        ok, message = window.bring_to_front()
        if ok:
            if stamp > 0:
                screen.grabber.wait_fresh(stamp, 1.2)
            time.sleep(STEP_DELAY_S)
            return
        last_message = message
        time.sleep(0.2)
    # 游戏以管理员权限运行、服务为普通权限时，Win32 前置会被 UIPI 拒绝；
    # CH9329 是真实键盘设备，可由操作系统处理 Alt+Tab，从而恢复最小化窗口。
    for _attempt in range(10):
        if not _hid_alt_tab_once():
            break
        time.sleep(0.18)
        stamp = screen.grabber.stamp()
        ok, message = window.bring_to_front()
        if ok:
            if stamp > 0:
                screen.grabber.wait_fresh(stamp, 1.2)
            time.sleep(STEP_DELAY_S)
            return
        last_message = message
    raise RuntimeError(f"无法前置游戏窗口：{last_message}")


def press_key(name, hold_s=0.06, kind="onboarding-key"):
    """通过当前全局输入出口发送一次短按键。"""
    from runtime import botrun

    sender = getattr(botrun.game_bot, "sender", None)
    if sender is None or not getattr(sender, "_started", True):
        raise RuntimeError("全局输入出口尚未启动")
    _focus_game()
    begin = getattr(sender, "begin_exclusive", None)
    exclusive = bool(begin("onboarding") if callable(begin) else True)
    if not exclusive:
        raise RuntimeError("其他自动输入正在占用输入出口")
    try:
        release_all = getattr(sender, "release_all", None)
        if callable(release_all):
            release_all()
        down = sender.set_keys((str(name),), True, force=True)
        time.sleep(max(0.02, float(hold_s)))
        up = sender.set_keys((str(name),), False, force=True)
        ok_down = bool(down[0] if isinstance(down, tuple) else down)
        ok_up = bool(up[0] if isinstance(up, tuple) else up)
        if not ok_down or not ok_up:
            raise RuntimeError(f"按键 {name} 发送失败")
        _record("key", f"按下 {name} / {partyinvite.input_route()}")
    finally:
        end = getattr(sender, "end_exclusive", None)
        if callable(end):
            end("onboarding")


def _press_combo(names, hold_s=0.25, kind="onboarding-combo"):
    """同时按住一组键并松开，用于脚本化攀爬平台。"""
    from runtime import botrun

    sender = getattr(botrun.game_bot, "sender", None)
    if sender is None or not getattr(sender, "_started", True):
        raise RuntimeError("全局输入出口尚未启动")
    _focus_game()
    begin = getattr(sender, "begin_exclusive", None)
    exclusive = bool(begin("onboarding") if callable(begin) else True)
    if not exclusive:
        raise RuntimeError("其他自动输入正在占用输入出口")
    keys = tuple(str(name) for name in names)
    try:
        release_all = getattr(sender, "release_all", None)
        if callable(release_all):
            release_all()
        down = sender.set_keys(keys, True, force=True)
        time.sleep(max(0.02, float(hold_s)))
        up = sender.set_keys(keys, False, force=True)
        ok_down = bool(down[0] if isinstance(down, tuple) else down)
        ok_up = bool(up[0] if isinstance(up, tuple) else up)
        if not ok_down or not ok_up:
            raise RuntimeError(f"组合键 {keys} 发送失败")
        _record("key", f"按住 {'+'.join(keys)} {hold_s:.2f}s / "
                       f"{partyinvite.input_route()}")
    finally:
        end = getattr(sender, "end_exclusive", None)
        if callable(end):
            end("onboarding")


def _wait_for_dialog(timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        match = match_baseoperation(frame)
        if match is not None:
            with _lock:
                _state["last_score"] = round(match[0], 3)
                _state["last_box"] = [match[1], match[2], match[3], match[4]]
            return frame, match
        time.sleep(0.1)
    return None, None


def _wait_for_match(match_fn, timeout=WAIT_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        match = match_fn(frame)
        if match is not None:
            with _lock:
                _state["last_score"] = round(match[0], 3)
                _state["last_box"] = [match[1], match[2], match[3], match[4]]
            return frame, match
        time.sleep(0.1)
    return None, None


def _wait_for_dynamic_match(match_fn, timeout=ICON_WAIT_S,
                            frames_per_poll=12, frame_gap=0.05,
                            fallback_fn=None):
    """先连续截取一批帧，再逐帧匹配，避免慢速匹配错过闪烁画面。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frames = []
        for _ in range(frames_per_poll):
            frame = screen.grabber.snapshot()
            if frame is not None and (not frames or frame is not frames[-1]):
                frames.append(frame)
            time.sleep(frame_gap)
        for matcher, candidates in ((match_fn, frames),
                                    (fallback_fn, frames[:2])):
            if matcher is None:
                continue
            for frame in candidates:
                match = matcher(frame)
                if match is not None:
                    with _lock:
                        _state["last_score"] = round(match[0], 3)
                        _state["last_box"] = [match[1], match[2],
                                              match[3], match[4]]
                    return frame, match
        time.sleep(0.05)
    return None, None


def _wait_until_gone(match_fn, timeout=CLOSED_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        if match_fn(frame) is None:
            return True
        time.sleep(0.1)
    return False


def _accept_quest(frame, match):
    _set_step("accept", "success", f"识别分 {match[0]:.3f}")
    _click_accept(frame, match)
    time.sleep(STEP_DELAY_S)
    _note_toast(screen.grabber.snapshot())
    if not _wait_until_gone(match_accept_buttons, CLOSED_TIMEOUT_S):
        raise RuntimeError("点击接受后任务对话框没有关闭")
    _record("accept", "已接受任务", "ok")


def _note_toast_match(match):
    if match is None or _state.get("toast_seen"):
        return
    score = round(match[0], 3)
    with _lock:
        _state["toast_seen"] = True
        _state["toast_score"] = score
    _record("finish", f"识别到任务完成弹窗 score={score}", "ok")


def _note_toast(frame):
    _note_toast_match(match_quest_complete_toast(frame))


def _dialog_terminal_match(terminal, frame):
    if terminal == "accept":
        return match_accept_buttons(frame)
    return match_quest_confirm(frame)


def _dialog_terminal_click(terminal, frame, match):
    if terminal == "accept":
        return _click_accept(frame, match)
    return _click_quest_confirm(frame, match)


def _click_dialog_to_terminal(terminal, error_prefix="任务对话"):
    """通用对话推进：点下一页直到接受或确定，点击后确认对话框关闭。"""
    next_clicks = 0
    missing = 0
    frame = screen.grabber.snapshot()
    while next_clicks < FINAL_NEXT_LIMIT:
        terminal_match = _dialog_terminal_match(terminal, frame)
        if terminal_match is not None:
            _dialog_terminal_click(terminal, frame, terminal_match)
            time.sleep(STEP_DELAY_S)
            if not _wait_until_gone(
                    lambda value: _dialog_terminal_match(terminal, value),
                    CLOSED_TIMEOUT_S):
                label = "接受" if terminal == "accept" else "确定"
                raise RuntimeError(f"点击{label}后任务对话没有关闭")
            return next_clicks, terminal_match
        next_match = match_next_button(frame)
        if next_match is not None:
            missing = 0
            _click_next(frame, next_match)
            next_clicks += 1
            time.sleep(NEXT_CLICK_DELAY_S)
            frame = screen.grabber.snapshot()
            continue
        missing += 1
        if missing >= NEXT_STABLE_MISS:
            terminal_label = "接受" if terminal == "accept" else "确定"
            raise RuntimeError(
                f"{error_prefix}没有出现下一页或{terminal_label}按钮")
        time.sleep(0.1)
        frame = screen.grabber.snapshot()
    else:
        raise RuntimeError(f"{error_prefix}的下一页点击次数超过上限")


def _click_dialog_to_confirm(error_prefix="接受任务后"):
    return _click_dialog_to_terminal("confirm", error_prefix)


def _complete_book_quest(frame=None, match=None):
    """点击书本图标，完成NPC交付对话。"""
    _set_step("book_icon", "running")
    _record("book_icon", "等待任务完成书本图标")
    if match is None:
        frame, match = _wait_for_dynamic_match(
            lambda f: match_book_icon(f, exact_only=True), BOOK_WAIT_S,
            fallback_fn=match_book_icon)
    if match is None:
        _set_step("book_icon", "skipped", "当前未出现书本图标")
        _set_step("book_next", "skipped", "没有书本对话")
        _set_step("book_finish", "success", "无需书本收尾")
        _record("book_icon", "当前未出现书本图标，已跳过", "ok")
        return
    _set_step("book_icon", "success", f"识别分 {match[0]:.3f}")
    _click_book(frame, match)
    time.sleep(STEP_DELAY_S)
    _record("book_icon", "书本图标已点击", "ok")

    _set_step("book_next", "running")
    _record("book_next", "等待书本对话的下一页/确定按钮")
    next_clicks, confirm_match = _run_dialog_chain(
        "书本对话", BOOK_DIALOG_LIMIT, terminal="confirm")
    _set_step("book_next", "success",
              f"下一页 {next_clicks} 次，确定 {confirm_match[0]:.3f}")
    _set_step("book_finish", "success", "任务 1 完成")
    _record("book_next", f"书本对话完成，下一页点击 {next_clicks} 次", "ok")


def _run_dialog_chain(error_prefix="任务对话", limit=BOOK_DIALOG_LIMIT,
                      terminal="confirm"):
    """灯泡和书本共用：下一页 → 确定，直到不再出现这两个按钮。"""
    total_clicks = 0
    last_confirm = None
    for _ in range(limit):
        frame = screen.grabber.snapshot()
        if (_dialog_terminal_match(terminal, frame) is None
                and match_next_button(frame) is None):
            break
        clicks, confirm_match = _click_dialog_to_terminal(
            terminal, error_prefix)
        total_clicks += clicks
        last_confirm = confirm_match
    if last_confirm is None:
        label = "接受" if terminal == "accept" else "确定"
        raise RuntimeError(f"{error_prefix}没有出现{label}按钮")
    return total_clicks, last_confirm


def _complete_quest_dialog(optional=False):
    """接受任务后继续点下一页直到确定，并记录任务完成弹窗。"""
    frame = screen.grabber.snapshot()
    _note_toast(frame)
    if (optional and match_quest_confirm(frame) is None
            and match_next_button(frame) is None):
        return (0, bool(_state.get("toast_seen")),
                float(_state.get("toast_score") or 0.0))
    _set_step("confirm", "running")
    next_clicks, confirm_match = _run_dialog_chain("接受任务后",
                                                   BOOK_DIALOG_LIMIT)
    _set_step("confirm", "success", f"识别分 {confirm_match[0]:.3f}")
    _record("confirm", "已点击确定", "ok")
    _note_toast(screen.grabber.snapshot())
    if not _state.get("toast_seen"):
        frame, toast = _wait_for_match(match_quest_complete_toast,
                                       TOAST_WAIT_S)
        _note_toast_match(toast)
    return (next_clicks, bool(_state.get("toast_seen")),
            float(_state.get("toast_score") or 0.0))


def _current_map_id():
    """读取导航模块当前地图；只用于选择任务，不启动任何导航资源。"""
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
        if dbg is None:
            return ""
        with dbg.lock:
            # 刷新小地图会先清空 cfg/dbg.map_id，等待后台重新匹配。在此期间
            # 实时定位 info 仍保留已经识别的地图号；任务选择不能因此退回
            # task1，否则刷新后点“一键任务”会跑错流程。
            raw = ((getattr(dbg, "cfg", {}) or {}).get("map_id")
                   or getattr(dbg, "map_id", "")
                   or (getattr(dbg, "info", {}) or {}).get("map_id")
                   or "")
            return str(raw).strip()
    except Exception:  # noqa: BLE001
        return ""


def _select_task(explicit=None):
    key = str(explicit or "").strip().lower()
    if key in ("task1", "task2", "task3", "task4", "task5",
               "task6", "travel"):
        return key
    raw = _current_map_id()
    digits = str(raw or "").strip()
    map_id = int(digits, 10) if digits.isdigit() else -1
    return TASK_BY_MAP_ID.get(map_id, "task1")


def _map_stage_rank(map_id):
    """返回地图对应的最早任务阶段，已越过所有任务时返回阶段总数。"""
    norm = _normalise_map_id(map_id)
    if not norm:
        return -1
    ranks = [TASK_STAGE_RANK[task]
             for task, maps in TASK_STAGE_MAPS.items() if norm in maps]
    if ranks:
        return min(ranks)
    try:
        # 只把新手任务已知后续地图视为“已越过全部任务”。
        # 导航默认地图 102000000 属于未知图，不能据此跳过任务。
        if int(TASK_FINAL_MAPS["task6"]) < int(norm) <= 50000:
            return len(TASK_STAGE_ORDER)
    except ValueError:
        pass
    return -1


def _mark_prior_tasks_done(selected):
    """从流程中间开始时，把当前任务之前的任务都标成已完成。"""
    rank = TASK_STAGE_RANK.get(selected, -1)
    if rank <= 0:
        return
    detail = "当前地图已越过该任务，按已完成处理"
    for key in TASK_STAGE_ORDER[:rank]:
        for step_key in TASK_STEPS.get(key, ()):
            _set_step(step_key, "skipped", detail)
    if rank >= TASK_STAGE_RANK["task3"]:
        for step_key, _label in SKILL_STEP_DEFS:
            _set_step(step_key, "skipped", detail)


def _click_dialog_until_gone(error_prefix="任务对话", *, allow_accept=False,
                             limit=TASK2_DIALOG_LIMIT, first_wait=3.0,
                             watch_task3_toast=False,
                             option_selectors=()):
    """反复处理下一页/接受/确定，直到对话窗体消失。

    任务 2 的接受后教程和最终奖励对话都以“下一页”直接关闭，没有统一的
    确定按钮，因此不能沿用任务 1 必须等到确定的判定。
    """
    started = time.monotonic()
    frame = screen.grabber.snapshot()
    saw_dialog = False
    missing = 0
    counts = {"next": 0, "accept": 0, "confirm": 0}
    if watch_task3_toast:
        counts["task3_toast"] = False
    if option_selectors:
        counts["answer"] = 0
    option_wait_until = 0.0
    option_attempts = {}
    total = 0
    while total < limit:
        now = time.monotonic()
        if option_wait_until and now < option_wait_until:
            time.sleep(0.12)
            frame = screen.grabber.snapshot()
            continue
        if option_wait_until:
            option_wait_until = 0.0
        if (watch_task3_toast and saw_dialog
                and match_task3_complete_toast(frame)):
            counts["task3_toast"] = True
        for selector in option_selectors:
            option = selector(frame)
            if option is None:
                continue
            option_key = (getattr(selector, "__name__", repr(selector)),
                          option[1], option[2], option[3], option[4])
            if option_attempts.get(option_key, 0) >= 3:
                continue
            _click_match(frame, option,
                         (min(28.0, option[3] * 0.28), option[4] / 2.0),
                         "quiz-option", settle_s=0.18, hold_s=0.10)
            option_attempts[option_key] = option_attempts.get(option_key, 0) + 1
            counts["answer"] += 1
            total += 1
            saw_dialog = True
            # 选项点击本身会推进题目，不能紧接着再点“下一页”，否则会跳过
            # 下一题。给界面 1.2 秒完成切换；若仍停留在同页才走兜底。
            option_wait_until = time.monotonic() + 1.2
            break
        if option_wait_until:
            continue
        if allow_accept:
            accept_match = match_accept_buttons(frame)
            if accept_match is not None:
                _click_accept(frame, accept_match)
                counts["accept"] += 1
                total += 1
                saw_dialog = True
                missing = 0
                time.sleep(STEP_DELAY_S)
                frame = screen.grabber.snapshot()
                continue
        confirm_match = match_quest_confirm(frame)
        if confirm_match is not None:
            _click_quest_confirm(frame, confirm_match)
            counts["confirm"] += 1
            total += 1
            saw_dialog = True
            missing = 0
            time.sleep(STEP_DELAY_S)
            frame = screen.grabber.snapshot()
            continue
        next_match = match_next_button(frame)
        if next_match is not None:
            _click_next(frame, next_match)
            counts["next"] += 1
            total += 1
            saw_dialog = True
            missing = 0
            time.sleep(NEXT_CLICK_DELAY_S)
            frame = screen.grabber.snapshot()
            continue
        if saw_dialog:
            missing += 1
            if watch_task3_toast and counts.get("task3_toast") and missing >= 2:
                return counts
            if missing >= TASK2_DIALOG_CLOSED_MISS:
                return counts
        elif time.monotonic() - started >= first_wait:
            raise RuntimeError(f"{error_prefix}没有出现下一页或接受按钮")
        time.sleep(0.1)
        frame = screen.grabber.snapshot()
    raise RuntimeError(f"{error_prefix}的按钮点击次数超过上限")


def _close_task2_inventory_if_open():
    frame = screen.grabber.snapshot()
    if match_task2_inventory(frame) is None:
        return
    press_key("KeyI", kind="onboarding-close-inventory")
    deadline = time.monotonic() + TASK2_INVENTORY_WAIT_S
    while time.monotonic() < deadline:
        time.sleep(0.1)
        if match_task2_inventory(screen.grabber.snapshot()) is None:
            return
    raise RuntimeError("关闭道具栏失败")


def _use_task2_apple():
    """打开道具栏并双击罗杰的苹果，直到模板从背包中消失。"""
    _set_step("t2_inventory", "running")
    _record("task2_inventory", "检查道具栏和罗杰的苹果")
    frame = screen.grabber.snapshot()
    was_open = match_task2_inventory(frame) is not None
    apple_match = match_task2_apple(frame)
    if not was_open and apple_match is None:
        press_key("KeyI", kind="onboarding-open-inventory")
        deadline = time.monotonic() + TASK2_INVENTORY_WAIT_S
        while time.monotonic() < deadline:
            time.sleep(0.12)
            frame = screen.grabber.snapshot()
            inventory_open = match_task2_inventory(frame) is not None
            apple_match = match_task2_apple(frame)
            if inventory_open or apple_match is not None:
                break
        else:
            inventory_open = False
        if not inventory_open and apple_match is None:
            raise RuntimeError("按 I 后没有识别到道具栏")
    _set_step("t2_inventory", "skipped" if was_open else "success",
              "道具栏已经处于打开状态" if was_open else "道具栏已打开")

    if apple_match is None:
        _set_step("t2_apple", "skipped", "当前道具栏中没有罗杰的苹果")
        _record("task2_apple", "道具栏里没有待使用的罗杰苹果，继续任务交付")
        _close_task2_inventory_if_open()
        return 0

    _set_step("t2_apple", "running")
    used = 0
    for _attempt in range(TASK2_APPLE_ATTEMPTS):
        frame = screen.grabber.snapshot()
        apple_match = match_task2_apple(frame)
        if apple_match is None:
            break
        _click_task2_apple(frame, apple_match)
        used += 1
        time.sleep(0.35)
    else:
        raise RuntimeError("罗杰的苹果仍然留在道具栏，未能全部使用")

    if used <= 0:
        raise RuntimeError("未执行罗杰苹果双击")
    _set_step("t2_apple", "success", f"识分 {apple_match[0]:.3f}" if apple_match else
              f"已使用 {used} 个罗杰苹果")
    _record("task2_apple", f"罗杰的苹果已使用 {used} 次", "ok")
    _close_task2_inventory_if_open()
    return used


def _finish_task2():
    """点击书本气泡并推进到任务完成提示。"""
    _set_step("t2_return", "running")
    _record("task2_return", "等待罗杰头顶的书本交付图标")
    frame, match = _wait_for_dynamic_match(
        lambda f: match_book_icon(f, exact_only=True), BOOK_WAIT_S,
        fallback_fn=match_book_icon)
    if match is None:
        raise RuntimeError("使用苹果后没有识别到罗杰的任务交付书本")
    _set_step("t2_return", "success", f"识别分 {match[0]:.3f}")
    _click_book(frame, match)
    time.sleep(STEP_DELAY_S)
    _record("task2_return", "已点击罗杰的任务交付书本", "ok")

    _set_step("t2_dialog", "running")
    _record("task2_dialog", "推进任务 2 完成对话")
    counts = _click_dialog_until_gone(
        "罗杰的任务完成对话", allow_accept=False,
        limit=TASK2_DIALOG_LIMIT, first_wait=4.0)
    _note_toast(screen.grabber.snapshot())
    if not _state.get("toast_seen"):
        frame, toast = _wait_for_match(match_quest_complete_toast,
                                       TOAST_WAIT_S)
        _note_toast_match(toast)
    _set_step("t2_dialog", "success",
              f"下一页 {counts['next']} 次，窗体已关闭")
    if not _state.get("toast_seen"):
        raise RuntimeError("任务对话已关闭，但没有识别到任务完成提示")
    _set_step("t2_finish", "success",
              f"任务完成提示 score={_state['toast_score']}")
    _record("task2_finish",
            f"任务 2 完成：罗杰和苹果，下一页点击 {counts['next']} 次",
            "ok")


def _close_skill_window():
    """技能加点结束后关闭技能窗口，并用模板确认窗口真的消失。"""
    _set_step("skill_close", "running")
    if match_skill_snail_row(screen.grabber.snapshot()) is None:
        _set_step("skill_close", "skipped", "技能窗口已经关闭")
        _record("skill_close", "技能窗口已经关闭", "ok")
        return
    press_key("KeyK", kind="onboarding-close-skills")
    deadline = time.monotonic() + SKILL_CLOSE_WAIT_S
    while time.monotonic() < deadline:
        time.sleep(0.15)
        if match_skill_snail_row(screen.grabber.snapshot()) is None:
            _set_step("skill_close", "success", "技能窗口已关闭")
            _record("skill_close", "技能窗口已关闭，默认技能流程完成", "ok")
            return
    raise RuntimeError("技能加点完成后未能关闭技能窗口")


def _learn_snail_throw():
    """把当前可用技能点全部加到默认技能“蜗牛投掷术”。

    先模板定位技能行，再在该行右侧二次模板定位橙色加号；颜色检查只用于
    判断加号是否仍可点击，不依赖任何固定屏幕坐标。
    """
    _set_step("skill_window", "running")
    _record("skill_window", "等待技能窗口与蜗牛投掷术模板")
    deadline = time.monotonic() + 1.5
    frame = None
    row_match = None
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        row_match = match_skill_snail_row(frame)
        if row_match is not None:
            break
        time.sleep(0.12)
    if row_match is None:
        # 任务 2 完成时通常会自动打开；若教程已自动消失，用技能快捷键重新打开。
        press_key("KeyK", kind="onboarding-open-skills")
        deadline = time.monotonic() + SKILL_WAIT_S
        while time.monotonic() < deadline:
            time.sleep(0.15)
            frame = screen.grabber.snapshot()
            row_match = match_skill_snail_row(frame)
            if row_match is not None:
                break
    if row_match is None:
        _set_step("skill_window", "skipped", "未识别到技能窗口")
        _set_step("skill_add", "skipped", "当前没有可操作的蜗牛投掷术技能行")
        _set_step("skill_done", "skipped", "跳过默认技能加点")
        _set_step("skill_close", "skipped", "技能窗口未打开")
        _record("skill_window", "未识别到技能窗口，跳过技能加点", "ok")
        return 0

    _set_step("skill_window", "success",
              f"蜗牛投掷术行 score={row_match[0]:.3f}")
    _set_step("skill_add", "running")
    added = 0
    for _attempt in range(SKILL_POINT_ATTEMPTS):
        frame = screen.grabber.snapshot()
        row_match = match_skill_snail_row(frame)
        if row_match is None:
            break
        plus_match = match_skill_snail_plus(frame, row_match)
        if plus_match is None:
            break
        _click_match(frame, plus_match, SKILL_PLUS_CLICK_REL,
                     "skill-snail-plus")
        added += 1
        time.sleep(0.35)

    if added > 0:
        _set_step("skill_add", "success", f"已使用 {added} 个技能点")
        _set_step("skill_done", "success",
                  f"蜗牛投掷术已升级 {added} 次")
        _record("skill_add", f"蜗牛投掷术已加点 {added} 次", "ok")
    else:
        _set_step("skill_add", "skipped",
                  "蜗牛投掷术加号已不可用或当前没有技能点")
        _set_step("skill_done", "success", "默认技能已处于已学习状态")
        _record("skill_add", "没有可用技能点，蜗牛投掷术无需继续加点", "ok")
    _close_skill_window()
    return added


def _normalise_map_id(value):
    raw = str(value or "").strip()
    if not raw.isdigit():
        return ""
    return str(int(raw)).zfill(9)


def _forward_portal(map_id, *, target_map=None, portal_name=None):
    """从地图标注选出传送门；默认优先 out 开头的向前传送门。"""
    path = apppaths.navdata_dir() / str(map_id) / "annotations.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    current_id = int(str(map_id)) if str(map_id).isdigit() else -1
    wanted_target = _normalise_map_id(target_map) if target_map else ""
    wanted_name = str(portal_name or "").strip().lower()
    candidates = []
    for index, item in enumerate(data.get("portals") or []):
        try:
            target_num = int(item.get("target_map"))
        except (TypeError, ValueError):
            continue
        if target_num <= 0 or target_num >= 999999999 or target_num == current_id:
            continue
        world = item.get("world")
        if not isinstance(world, (list, tuple)) or len(world) < 2:
            continue
        try:
            world = (float(world[0]), float(world[1]))
        except (TypeError, ValueError):
            continue
        name = str(item.get("name") or "")
        target = _normalise_map_id(target_num)
        if wanted_target and target != wanted_target:
            continue
        if wanted_name and name.lower() != wanted_name:
            continue
        priority = 0 if name.lower().startswith("out") else 1
        candidates.append((priority, index, name,
                           target, world))
    if not candidates:
        return None
    candidates.sort(key=lambda value: (value[0], value[1]))
    _priority, _index, name, target, world = candidates[0]
    return {"name": name, "target": target, "world": world}


def _minimap_probe(map_id, hud_box):
    """用目标地图的小地图模板判断当前画面是否已经切到该地图。"""
    try:
        from nav.minilocator import MinimapLocator
        probe = MinimapLocator(map_id, quiet=True)
        ok, _msg = probe.set_hud_box(hud_box)
        return probe if ok else None
    except Exception:  # noqa: BLE001
        return None


def _frame_matches_probe(frame, probe):
    if frame is None or probe is None:
        return False
    try:
        result = probe.locate(frame)
        return bool(result.get("ok"))
    except Exception:  # noqa: BLE001
        return False


def _minimap_task_icon(frame=None):
    """在小地图内容区内找亮绿色任务图标，返回 (score, x, y, w, h)。"""
    if frame is None:
        frame = screen.grabber.snapshot()
    if frame is None:
        return None
    try:
        from web.routes import minimap as r_minimap

        cfg = r_minimap._load_cfg()
        box = r_minimap._as_box(cfg.get("hud_box_refined")
                                or cfg.get("hud_box_manual"))
        box = r_minimap._scale_box(box, frame, cfg.get("hud_box_frame"))
        if box is None:
            from vision import minimap as vminimap

            box = r_minimap._as_box(vminimap.mm_info().get("hud"))
        if box is None:
            return None
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0 + 3), max(0, y0 + 3)
        x1, y1 = min(frame.shape[1], x1 - 3), min(frame.shape[0], y1 - 3)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        crop = frame[y0:y1, x0:x1]
        b, g, r = cv2.split(crop.astype(np.int16))
        mask = ((g > 170) & (g - r > 80) & (g - b > 80)).astype(np.uint8)
        count, _labels, stats, _cents = cv2.connectedComponentsWithStats(
            mask, 8)
        cands = []
        for i in range(1, count):
            cw, ch, area = int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
            if 6 <= area <= 120 and cw <= 16 and ch <= 20:
                cands.append((area, x0 + int(stats[i, 0]),
                              y0 + int(stats[i, 1]), cw, ch))
        if not cands:
            return None
        area, cx, cy, cw, ch = max(cands, key=lambda item: item[0])
        return min(1.0, area / 30.0), cx, cy, cw, ch
    except Exception:  # noqa: BLE001
        return None


def _minimap_task_icon_missing(samples=4, gap=0.08):
    """短时抽样确认小地图里没有任务图标；框未知时不做判断。"""
    try:
        from web.routes import minimap as r_minimap

        cfg = r_minimap._load_cfg()
        if r_minimap._as_box(cfg.get("hud_box_refined")
                             or cfg.get("hud_box_manual")) is None:
            return False
    except Exception:  # noqa: BLE001
        return False
    for _ in range(max(1, samples)):
        if _minimap_task_icon() is not None:
            return False
        time.sleep(gap)
    return True


def _current_task_done_from_minimap(selected, current_map):
    """当前任务所在最终地图上连续没有任务图标且没有任务气泡时，视为已完成。"""
    if _normalise_map_id(current_map) != TASK_FINAL_MAPS.get(selected):
        return False
    if not _minimap_task_icon_missing():
        return False
    frame = screen.grabber.snapshot()
    if frame is None:
        return False
    cues = (match_accept_buttons, match_next_button, match_quest_confirm,
            match_book_icon, match_step_icon, match_task2_marker,
            match_task3_scroll, match_task5_icon, match_task6_icon)
    return all(matcher(frame) is None for matcher in cues)


def _map_title_signature(frame):
    """截取左上角地图标题文字区域，作为切图前后的图像签名。"""
    if frame is None:
        return None
    height, width = frame.shape[:2]
    x0, x1 = int(width * 0.024), int(width * 0.09)
    y0, y1 = int(height * 0.030), int(height * 0.074)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (100, 34), interpolation=cv2.INTER_AREA)


def _map_title_changed(before, frame):
    after = _map_title_signature(frame)
    if before is None or after is None or before.shape != after.shape:
        return False
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16))
    return float(diff.mean()) >= 8.0


def _wait_for_map_title_change(before, timeout=2.5):
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        time.sleep(0.12)
        frame = screen.grabber.snapshot()
        if _map_title_changed(before, frame):
            stable += 1
            if stable >= 2:
                return True
        else:
            stable = 0
    return False


def _advance_to_next_map(*, target_map=None, portal_name=None):
    """自动走到当前地图的向前传送门，按上键切图并切换到目标导航图。"""
    current = _normalise_map_id(_current_map_id())
    if not current:
        raise RuntimeError("当前地图编号为空，无法自动前往下一地图")
    wanted_target = _normalise_map_id(target_map) if target_map else ""
    if wanted_target and current == wanted_target:
        for key in ("map_walk", "map_enter", "map_switch"):
            _set_step(key, "skipped", f"已在目标地图 {current}")
        return current
    portal = _forward_portal(current, target_map=target_map,
                             portal_name=portal_name)
    if portal is None:
        _set_step("map_walk", "skipped", f"地图 {current} 没有可前进的传送门")
        _set_step("map_enter", "skipped", "未找到下一地图传送门")
        _set_step("map_switch", "skipped", "保持当前地图")
        _record("map_walk", f"地图 {current} 没有向前传送门", "ok")
        return None

    target = portal["target"]
    wx, wy = portal["world"]
    _record("map_walk",
            f"地图 {current} → {target}：{portal['name']} ({wx:.0f},{wy:.0f})")
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"导航模块不可用：{e}") from e
    if dbg is None or not dbg.ensure():
        raise RuntimeError("导航模块尚未就绪")
    with dbg.lock:
        nav_map = _normalise_map_id(dbg.cfg.get("map_id") or dbg.map_id)
    if nav_map != current:
        raise RuntimeError(f"导航当前地图 {nav_map or '空'} 与接口地图 {current} 不一致")

    _set_step("map_walk", "running")
    frame = screen.grabber.snapshot()
    ground = None
    try:
        ground = dbg.nav.md.ground_at(wx, wy, tol=70.0)
    except Exception:  # noqa: BLE001
        pass
    goal = (wx, float(ground[1]) if ground else wy)
    with dbg.lock:
        dbg.auto_run = False
        dbg._auto_next = False
        dbg._settle_step = None
        dbg._halt("")
        dbg.goal = goal
        dbg.touch()
    ok, msg = dbg.start_auto(refresh=True)
    if not ok:
        raise RuntimeError(f"前往传送门的寻路启动失败：{msg or dbg.err}")
    _record("map_walk", f"开始自动寻路到传送门 goal={goal}")

    deadline = time.monotonic() + MAP_WALK_WAIT_S
    while time.monotonic() < deadline:
        time.sleep(0.25)
        with dbg.lock:
            running = bool(dbg.auto_run or dbg.mode in ("running", "settling"))
            halt = str((dbg.info or {}).get("last_halt") or "")
            err = str(dbg.err or "")
        if not running:
            if err and not halt:
                raise RuntimeError(f"自动寻路失败：{err}")
            break
    else:
        raise RuntimeError("自动寻路到传送门超时")
    _set_step("map_walk", "success", "已到达传送门附近")
    _record("map_walk", "已到达传送门位置", "ok")

    _set_step("map_enter", "running")
    before_title = _map_title_signature(screen.grabber.snapshot())
    entered = False
    for attempt in range(PORTAL_UP_ATTEMPTS):
        press_key("up", hold_s=0.08,
                  kind=f"onboarding-enter-portal-{attempt + 1}")
        if _wait_for_map_title_change(before_title):
            entered = True
            break
    if not entered:
        raise RuntimeError("站在传送门上按上键后没有切换到下一地图")
    with dbg.lock:
        dbg.auto_run = False
        dbg._halt("进入下一地图")
    _set_step("map_enter", "success", "已通过传送门进入下一地图")
    _record("map_enter", f"已进入下一地图 {target}", "ok")

    _set_step("map_switch", "running")
    ok, msg = dbg.set_map(target)
    if not ok:
        raise RuntimeError(f"切换目标地图失败：{msg}")
    _refresh_minimap_after_map_switch(target)
    ok, msg = dbg.refresh_localization(timeout=MAP_SWITCH_WAIT_S)
    if not ok:
        raise RuntimeError(f"下一地图定位失败：{msg}")
    _set_step("map_switch", "success", f"已切换到 {target}")
    _record("map_switch", f"导航地图已切换并定位到 {target}", "ok")
    return target


def _refresh_minimap_after_map_switch(target):
    """在任务开始或切到出口后同步小地图框，目标地图已知时跳过全图库匹配。"""
    try:
        from web.routes import minimap as r_minimap
        from navui import debugger as navdbg
        response = r_minimap._detect_hud_sync(
            {}, identify=False, expected_map_id=target,
            skip_if_unchanged=True)
        payload = json.loads(response.body.decode("utf-8"))
        if not payload.get("ok"):
            _record("map_switch",
                    f"新地图小地图自动刷新未成功：{payload.get('msg', '')}",
                    "info")
            return
        if payload.get("unchanged"):
            return
        dbg = getattr(navdbg, "dbg", None)
        if dbg is not None:
            dbg.set_map(target)
        _record("map_switch",
                f"新地图小地图已刷新 box={payload.get('box')}", "ok")
    except Exception as e:  # noqa: BLE001
        _record("map_switch", f"新地图小地图刷新失败：{e}", "info")


def _refresh_minimap_at_task_start():
    """每个任务开始时最多同步一次小地图框，不重复跑全图库匹配。"""
    current = _normalise_map_id(_current_map_id())
    if current and _map_stage_rank(current) >= 0:
        _refresh_minimap_after_map_switch(current)
        return


def _run_task2():
    """执行或续跑任务 2：罗杰和苹果。"""
    with _lock:
        _state["task"] = "task2"
    _set_step("t2_focus", "running")
    _record("task2_start", "开始任务 2：罗杰和苹果")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 2")
    _focus_game()
    _set_step("t2_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())

    frame = screen.grabber.snapshot()
    _note_toast(frame)
    skill_visible = match_skill_snail_row(frame) is not None
    task_cues = (
        match_book_icon(frame) is not None
        or match_accept_buttons(frame) is not None
        or match_next_button(frame) is not None
        or match_quest_confirm(frame) is not None
        or match_step_icon(frame) is not None
        or match_task2_marker(frame) is not None
        or match_task2_inventory(frame) is not None
        or match_task2_apple(frame) is not None
    )
    if skill_visible and not task_cues:
        for key in ("t2_accept", "t2_inventory", "t2_apple",
                    "t2_return", "t2_dialog"):
            _set_step(key, "skipped", "任务 2 已完成，继续默认技能加点")
        _set_step("t2_finish", "success", "任务 2 已完成")
        _learn_snail_throw()
        target = _advance_to_next_map()
        with _lock:
            _state["done"] = True
            skill_done = next(
                (item for item in _state["steps"]
                 if item["key"] == "skill_done"), None)
            _state["step"] = (
                f"任务 2、技能加点已完成，已到 {target}"
                if target else "任务 2 与默认技能已完成")
            _state["error"] = ""
        return
    if _state.get("toast_seen"):
        for key in ("t2_accept", "t2_inventory", "t2_apple",
                    "t2_return", "t2_dialog"):
            _set_step(key, "skipped", "已识别到任务 2 完成提示")
        _set_step("t2_finish", "success", "任务 2 已完成")
        _learn_snail_throw()
        target = _advance_to_next_map()
        with _lock:
            _state["done"] = True
            _state["step"] = (
                f"任务 2、技能加点已完成，已到 {target}"
                if target else "任务 2 与默认技能已完成")
        return

    book_match = match_book_icon(frame)
    if book_match is not None:
        for key in ("t2_accept", "t2_inventory", "t2_apple"):
            _set_step(key, "skipped", "当前已在任务 2 交付阶段")
        _finish_task2()
        _learn_snail_throw()
        target = _advance_to_next_map()
    else:
        dialog_visible = (match_accept_buttons(frame) is not None
                          or match_next_button(frame) is not None
                          or match_quest_confirm(frame) is not None)
        scroll_match = match_task2_marker(frame)
        inventory_open = match_task2_inventory(frame) is not None
        apple_match = match_task2_apple(frame)
        icon_match = None if (dialog_visible or scroll_match or inventory_open
                              or apple_match) else match_step_icon(frame)
        if icon_match is not None:
            _set_step("t2_accept", "running")
            _record("task2_accept", "点击罗杰头顶的灯泡任务气泡")
            _click_icon(frame, icon_match)
            time.sleep(STEP_DELAY_S)
            counts = _click_dialog_until_gone(
                "任务 2 接取对话", allow_accept=True,
                limit=TASK2_DIALOG_LIMIT, first_wait=5.0)
            if counts["accept"] <= 0:
                raise RuntimeError("任务 2 对话中没有出现接受按钮")
            _set_step("t2_accept", "success",
                      f"下一页 {counts['next']} 次，接受 {counts['accept']} 次")
            _record("task2_accept", "任务 2 已接取并完成引导对话", "ok")
        elif dialog_visible:
            _set_step("t2_accept", "running")
            counts = _click_dialog_until_gone(
                "任务 2 接取对话", allow_accept=True,
                limit=TASK2_DIALOG_LIMIT, first_wait=0.0)
            _set_step("t2_accept", "success",
                      f"下一页 {counts['next']} 次，接受 {counts['accept']} 次")
        elif scroll_match is not None or inventory_open or apple_match is not None:
            _set_step("t2_accept", "skipped", "任务 2 已经接取")
        else:
            frame, match = _wait_for_dynamic_match(
                lambda f: match_step_icon(f, exact_only=True), ICON_WAIT_S,
                fallback_fn=match_step_icon)
            if match is None:
                for key in ("t2_accept", "t2_inventory", "t2_apple",
                            "t2_return", "t2_dialog"):
                    _set_step(key, "skipped", "本图任务已完成，自动前往下一地图")
                _set_step("t2_finish", "success", "任务 2 已完成")
                target = _advance_to_next_map()
                with _lock:
                    _state["done"] = True
                    _state["step"] = (
                        f"已自动进入下一地图 {target}" if target else
                        "任务 2 与默认技能已完成")
                    _state["error"] = ""
                return
            _set_step("t2_accept", "running")
            _click_icon(frame, match)
            time.sleep(STEP_DELAY_S)
            counts = _click_dialog_until_gone(
                "任务 2 接取对话", allow_accept=True,
                limit=TASK2_DIALOG_LIMIT, first_wait=5.0)
            if counts["accept"] <= 0:
                raise RuntimeError("任务 2 对话中没有出现接受按钮")
            _set_step("t2_accept", "success",
                      f"下一页 {counts['next']} 次，接受 {counts['accept']} 次")

        _use_task2_apple()
        _finish_task2()
        _learn_snail_throw()
        target = _advance_to_next_map()

    with _lock:
        _state["done"] = True
        _state["step"] = (
            f"任务 2、技能加点已完成，已到 {target}" if target else
            "任务 2 与默认技能已完成")
        _state["error"] = ""


def _run_task3(max_cycles=2):
    """执行或续跑任务 3：妮娜任务接取与对话。"""
    with _lock:
        _state["task"] = "task3"
    _set_step("t3_focus", "running")
    _record("task3_start", "开始任务 3：妮娜")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 3")
    _focus_game()
    _set_step("t3_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())

    frame = screen.grabber.snapshot()
    resume_house = _normalise_map_id(_current_map_id()) == "000020001"
    if resume_house:
        for key in ("t3_accept", "t3_progress", "t3_enter_house"):
            _set_step(key, "skipped", "续跑：已在蘑菇村村民家")
        dialog_visible = False
    else:
        dialog_visible = (match_accept_buttons(frame) is not None
                          or match_next_button(frame) is not None
                          or match_quest_confirm(frame) is not None)
    marker_kind, marker_match = "", None
    if not dialog_visible and not resume_house:
        marker_match = match_task3_scroll(frame)
        if marker_match is not None:
            marker_kind = "scroll3"
        else:
            marker_match = match_task2_marker(frame)
            marker_kind = "scroll2" if marker_match is not None else ""
    if dialog_visible:
        _set_step("t3_accept", "running")
        _record("task3_accept", "当前已在任务对话中，继续点击")
        counts = _click_dialog_until_gone(
            "任务 3 接取对话", allow_accept=True, limit=TASK2_DIALOG_LIMIT,
            first_wait=5.0)
        _set_step("t3_accept", "success",
                  f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
                  f"确定 {counts['confirm']} 次")
        _record("task3_accept", "任务 3 接取对话已完成", "ok")
    elif marker_match is not None:
        _set_step("t3_accept", "skipped", "任务 3 已经接取")
    elif resume_house:
        pass
    else:
        icon_match = match_step_icon(frame, exact_only=True)
        if icon_match is None:
            frame, icon_match = _wait_for_dynamic_match(
                lambda f: match_step_icon(f, exact_only=True),
                ICON_WAIT_S, fallback_fn=match_step_icon)
        if icon_match is None:
            late_kind, late_match = _find_task_bubble(frame)
            if late_match is None:
                for key in TASK_STEPS["task3"]:
                    _set_step(key, "skipped", "当前地图没有更多任务")
                _set_step("t3_finish", "success", "当前地图任务已全部完成")
                with _lock:
                    _state["done"] = True
                    _state["step"] = "当前地图没有更多任务"
                    _state["error"] = ""
                return
            _set_step("t3_accept", "skipped", "任务 3 已经接取")
            raise RuntimeError(
                f"等待任务灯泡时出现未处理的标记：{late_kind}")
        _set_step("t3_accept", "running")
        _record("task3_accept", "点击妮娜头顶的任务灯泡")
        _click_icon(frame, icon_match)
        time.sleep(STEP_DELAY_S)
        counts = _click_dialog_until_gone(
            "任务 3 接取对话", allow_accept=True, limit=TASK2_DIALOG_LIMIT,
            first_wait=5.0)
        _set_step("t3_accept", "success",
                  f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
                  f"确定 {counts['confirm']} 次")
        _record("task3_accept", "任务 3 接取对话已完成", "ok")
        frame = screen.grabber.snapshot()
        marker_match = match_task3_scroll(frame)
        marker_kind = "scroll3" if marker_match is not None else ""

    if marker_match is not None and not resume_house:
        _set_step("t3_progress", "running")
        _record("task3_progress", "点击妮娜头顶的进行中任务标记")
        _click_task_bubble(marker_kind, frame, marker_match)
        time.sleep(STEP_DELAY_S)
        followup = _click_dialog_until_gone(
            "任务 3 后续对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0)
        _set_step("t3_progress", "success",
                  f"后续对话下一页 {followup['next']} 次，"
                  f"确定 {followup['confirm']} 次")
        _record("task3_progress", "任务 3 后续对话已完成", "ok")
    else:
        _set_step("t3_progress", "skipped" if resume_house else "pending",
                  "续跑：已在蘑菇村村民家" if resume_house
                  else "当前未看到妮娜的任务标记")
    if not resume_house:
        _set_step("t3_enter_house", "running")
        _advance_to_next_map(target_map="000020001")
        _set_step("t3_enter_house", "success", "已进入蘑菇村村民家")
        _record("task3_enter_house", "已进入右侧黄色屋顶的房屋", "ok")

    _set_step("t3_talk_san", "running")
    bubble_kind, frame, bubble = _wait_for_task_bubble()
    if bubble is None:
        raise RuntimeError("进入房屋后未识别到珊的任务气泡")
    _record("task3_talk_san", f"识别到珊的任务气泡：{bubble_kind}")
    _click_task_bubble(bubble_kind, frame, bubble)
    time.sleep(STEP_DELAY_S)
    counts = _click_dialog_until_gone(
        "与珊的任务对话", allow_accept=True, limit=TASK2_DIALOG_LIMIT,
        first_wait=5.0, watch_task3_toast=True)
    _set_step("t3_talk_san", "success",
              f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
              f"确定 {counts['confirm']} 次")
    _record("task3_talk_san", "与珊的任务对话已完成", "ok")

    _set_step("t3_return", "running")
    _advance_to_next_map(target_map="000020000")
    _set_step("t3_return", "success", "已返回蘑菇村")
    _record("task3_return", "已返回妮娜所在的蘑菇村", "ok")
    time.sleep(STEP_DELAY_S)
    return_kind, return_frame, return_bubble = _wait_for_task_bubble(5.0)
    task3_toast = bool(counts.get("task3_toast"))
    if return_bubble is not None:
        _record("task3_return", f"妮娜头顶发现 {return_kind} 任务气泡")
        _click_task_bubble(return_kind, return_frame, return_bubble)
        time.sleep(STEP_DELAY_S)
        followup = _click_dialog_until_gone(
            "返回妮娜后的任务对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
            watch_task3_toast=True)
        task3_toast = task3_toast or bool(followup.get("task3_toast"))
        _set_step("t3_return", "success",
                  f"已返回并与妮娜完成 {return_kind} 对话")
    else:
        _record("task3_return", "返回后妮娜头顶没有任务气泡", "info")
    if task3_toast:
        with _lock:
            states = {item["key"]: item["state"] for item in _state["steps"]}
        for key in TASK_STEPS["task3"]:
            if states.get(key) == "pending":
                _set_step(key, "skipped", "任务 3 已完成")
        _set_step("t3_finish", "success", "识别到任务完成提示")
        with _lock:
            _state["done"] = True
            _state["step"] = "任务 3 已自动完成"
            _state["error"] = ""
    else:
        _set_step("t3_finish", "pending", "未识别到任务完成提示")
        with _lock:
            _state["done"] = False
            _state["step"] = "任务 3 已推进，等待后续任务"
            _state["error"] = ""
    if task3_toast and max_cycles > 1:
        current = _normalise_map_id(_current_map_id())
        frame = screen.grabber.snapshot()
        next_kind, next_match = _find_task_bubble(frame)
        if current == "000020000" and next_match is not None:
            _record("task3_continue",
                    f"检测到后续任务标记 {next_kind}，继续执行下一轮")
            _run_task3(max_cycles=max_cycles - 1)


def _run_travel():
    """只执行当前地图的向前出口切换，不识别或接手新任务。"""
    with _lock:
        _state["task"] = "travel"
    _record("travel_start", "开始自动前往下一张地图")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能自动切图")
    _focus_game()
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())
    target = _advance_to_next_map()
    if not target:
        raise RuntimeError("当前地图没有可前进的传送门")
    with _lock:
        _state["done"] = True
        _state["step"] = f"已自动进入下一地图 {target}"
        _state["error"] = ""
    _record("travel_done", f"自动切图完成：{target}", "ok")


def _task4_bar_exp():
    """读取当前经验百分比，用来确认 YOLO 确实击杀了一只怪。"""
    try:
        from vision import statusbars
        with statusbars.bar_lock:
            values = statusbars.bar_state.get("values") or {}
            valid = statusbars.bar_state.get("valid") or {}
            if valid.get("exp", True) and values.get("exp") is not None:
                return float(values["exp"])
    except Exception:  # noqa: BLE001
        pass
    return None


def _task4_feet():
    """读取导航定位到的当前人物脚下世界坐标。"""
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
        if dbg is None:
            return None
        with dbg.lock:
            info = dict(dbg.info or {})
        if not info.get("loc_ok"):
            return None
        feet = info.get("feet")
        if isinstance(feet, (list, tuple)) and len(feet) >= 2:
            return float(feet[0]), float(feet[1])
    except Exception:  # noqa: BLE001
        pass
    return None


def _task4_on_platform():
    feet = _task4_feet()
    if feet is None:
        return True
    return abs(feet[1] - 95.0) <= 40.0


def _task4_fell_off():
    feet = _task4_feet()
    return feet is not None and feet[1] > 145.0


def _task4_climb_to_platform():
    """脚本化走到台阶口并连续两次右跳，爬回小石球所在的 y=95 平台。"""
    _record("task4_climb", "开始走向台阶并爬上小石球平台")
    _press_combo(("right",), hold_s=4.2, kind="task4-walk-step")
    _press_combo(("right", "jump"), hold_s=0.62,
                 kind="task4-jump-level1")
    time.sleep(0.12)
    _press_combo(("right",), hold_s=0.55, kind="task4-walk-level1")
    _press_combo(("right", "jump"), hold_s=0.56,
                 kind="task4-jump-level2")
    time.sleep(0.12)
    _press_combo(("right",), hold_s=3.45, kind="task4-walk-platform")
    time.sleep(0.35)
    feet = _task4_feet()
    if feet is not None:
        _record("task4_climb", f"爬台后定位 feet=({feet[0]:.0f},{feet[1]:.0f})")


def _task4_align_to_target():
    """用 Ctrl 提示锁定目标，并用 YOLO 检测框换算世界 X 后站位。"""
    from vision import detector

    deadline = time.monotonic() + 5.0
    target_x = None
    while time.monotonic() < deadline:
        frame = screen.grabber.snapshot()
        ctrl_match = match_task4_ctrl_prompt(frame)
        with detector.det_lock:
            vis = list(detector.det_state.get("vis") or [])
        try:
            from navui import debugger as navdbg
            dbg = getattr(navdbg, "dbg", None)
            with dbg.lock:
                cam = dbg.info.get("cam_M")
        except Exception:  # noqa: BLE001
            cam = None
        if cam:
            prompt_cx = prompt_cy = None
            if ctrl_match is not None:
                prompt_cx = ctrl_match[1] + ctrl_match[3] * 0.5
                prompt_cy = ctrl_match[2] + ctrl_match[4] * 0.70
            best = None
            for item in vis:
                box = item.get("box") or []
                if len(box) < 4:
                    continue
                cx = (float(box[0]) + float(box[2])) * 0.5
                cy = (float(box[1]) + float(box[3])) * 0.5
                if prompt_cx is not None:
                    score = abs(cx - prompt_cx) + abs(cy - prompt_cy)
                    if score <= 130.0 and (best is None or score < best[0]):
                        best = (score, cx)
                else:
                    wx = cx + float(cam[0][2])
                    wy = float(box[3]) + float(cam[1][2])
                    if 300.0 <= wx <= 1200.0 and 20.0 <= wy <= 170.0:
                        if best is None or abs(wx - 760.0) < best[0]:
                            best = (abs(wx - 760.0), cx)
            if best is not None:
                target_x = best[1] + float(cam[0][2])
                _record("task4_align",
                        "YOLO 已识别 Ctrl 目标"
                        if prompt_cx is not None else
                        "YOLO 已识别平台目标")
            elif prompt_cx is not None:
                target_x = prompt_cx + float(cam[0][2])
                _record("task4_align", "识别到 Ctrl 提示，等待 YOLO 稳定")
        if target_x is not None:
            break
        time.sleep(0.25)
    feet = _task4_feet()
    if target_x is None or feet is None:
        return None
    side = 1.0 if feet[0] >= target_x else -1.0
    desired_x = target_x + side * 60.0
    delta = desired_x - feet[0]
    if abs(delta) <= 25.0:
        return target_x
    key = "right" if delta > 0 else "left"
    hold = min(4.2, max(0.12, abs(delta) / 114.0))
    _record("task4_align",
            f"目标世界 X={target_x:.0f}，人物 X={feet[0]:.0f}，"
            f"{key} {hold:.2f}s")
    _press_combo((key,), hold_s=hold, kind="task4-align-target")
    time.sleep(0.25)
    return target_x


def _task4_hunt_one_kill(timeout=90.0):
    """锁定 Ctrl 小石球并脚本攻击；被击落时重新爬台，完成提示为击杀证据。"""
    from vision import detector

    killed = False
    window.bring_to_front()
    detector.ensure_enabled()
    deadline = time.monotonic() + timeout
    attempt = 0
    while time.monotonic() < deadline and not killed and attempt < 4:
        attempt += 1
        if not _task4_on_platform():
            _task4_climb_to_platform()
        target_x = _task4_align_to_target()
        if target_x is None:
            _record("task4_hunt", "当前画面未锁定到 Ctrl 小石球", "info")
            time.sleep(0.5)
            continue
        feet = _task4_feet()
        if feet is not None:
            face_key = "left" if target_x < feet[0] else "right"
            _press_combo((face_key,), hold_s=0.08, kind="task4-face-target")
        _record("task4_hunt",
                f"第 {attempt} 次在目标平台攻击 Ctrl 小石球")
        attempt_deadline = min(deadline, time.monotonic() + 18.0)
        off_count = 0
        while time.monotonic() < attempt_deadline:
            frame = screen.grabber.snapshot()
            if match_task3_complete_toast(frame):
                killed = True
                _record("task4_hunt", "识别到任务完成提示，确认击杀小石球",
                        "ok")
                break
            if _task4_fell_off():
                off_count += 1
                if off_count >= 2:
                    _record("task4_hunt", "人物被击落平台，准备重新爬台")
                    break
            else:
                off_count = 0
            press_key("attack", hold_s=0.06, kind="task4-attack")
            time.sleep(0.16)
        if not killed and _task4_fell_off():
            _task4_climb_to_platform()
    return killed


def _task4_walk_to_world(wx, wy, timeout=90.0):
    """用导航数据走到指定世界坐标，供任务 4 前往出口 NPC。"""
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"导航模块不可用：{e}") from e
    if dbg is None or not dbg.ensure():
        raise RuntimeError("导航模块尚未就绪")
    goal_y = float(wy)
    try:
        ground = dbg.nav.md.ground_at(float(wx), float(wy), tol=70.0)
        if ground:
            goal_y = float(ground[1])
    except Exception:  # noqa: BLE001
        pass
    with dbg.lock:
        dbg.auto_run = False
        dbg._auto_next = False
        dbg._settle_step = None
        dbg._halt("")
        dbg.goal = (float(wx), goal_y)
        dbg.touch()
    ok, msg = dbg.start_auto(refresh=True)
    if not ok:
        raise RuntimeError(f"前往出口 NPC 的寻路启动失败：{msg or dbg.err}")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.25)
        with dbg.lock:
            running = bool(dbg.auto_run or dbg.mode in ("running", "settling"))
            feet = list((dbg.info or {}).get("feet") or [])
            loc_ok = bool((dbg.info or {}).get("loc_ok"))
            err = str(dbg.err or "")
        if len(feet) >= 2 and loc_ok:
            if abs(float(feet[0]) - float(wx)) <= 55.0 and \
                    abs(float(feet[1]) - goal_y) <= 45.0:
                with dbg.lock:
                    dbg.auto_run = False
                    dbg._halt("onboarding task4 reached")
                return
        if not running:
            if err and "到达" not in err:
                _record("task4_walk", f"寻路结束但未完全到达：{err}", "info")
            return
    raise RuntimeError("前往出口 NPC 的寻路超时")


def _task4_turn_in_at_exit():
    """前往右上角出口 NPC，识别其任务气泡并完成交付对话。"""
    _record("task4_turnin", "前往出口 NPC 交付任务")
    _task4_walk_to_world(972.0, -685.0)
    time.sleep(1.0)
    for attempt in range(3):
        frame, bubble = _wait_for_dynamic_match(
            match_book_icon, 7.0, frames_per_poll=2)
        kind = "book" if bubble is not None else ""
        if bubble is None:
            kind, frame, bubble = _wait_for_task_bubble(3.0)
        if bubble is None:
            _record("task4_turnin", "出口 NPC 当前没有任务气泡", "info")
            return False
        _record("task4_turnin",
                f"第 {attempt + 1} 次点击出口 NPC 任务气泡：{kind}")
        _click_task_bubble(kind, frame, bubble)
        deadline = time.monotonic() + 3.5
        dialog_seen = False
        while time.monotonic() < deadline:
            time.sleep(0.15)
            check = screen.grabber.snapshot()
            if match_task3_complete_toast(check):
                _record("task4_turnin", "识别到出口交付完成提示", "ok")
                return True
            if (match_next_button(check) is not None
                    or match_accept_buttons(check) is not None
                    or match_quest_confirm(check) is not None):
                dialog_seen = True
                break
        if not dialog_seen:
            _record("task4_turnin",
                    "气泡已点击但对话未出现，等待画面稳定后重试", "info")
            continue
        counts = _click_dialog_until_gone(
            "任务 4 出口交付对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
            watch_task3_toast=True)
        after_kind, after_match = _find_task_bubble(screen.grabber.snapshot())
        done = bool(counts.get("task3_toast")) or after_match is None
        if done:
            _record("task4_turnin",
                    f"出口 NPC 交付完成，下一页 {counts['next']} 次，"
                    f"确定 {counts['confirm']} 次",
                    "ok")
        else:
            _record("task4_turnin",
                    f"交付后仍有任务标记：{after_kind}", "info")
        return done
    return False


def _run_task4():
    """执行任务 4：接取任务，启用 YOLO 击杀一只小石球，再回 NPC 交付。"""
    with _lock:
        _state["task"] = "task4"
    _set_step("t4_focus", "running")
    _record("task4_start", "开始任务 4：蘑菇村东入口")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 4")
    _focus_game()
    _set_step("t4_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())

    frame = screen.grabber.snapshot()
    dialog_visible = (match_accept_buttons(frame) is not None
                      or match_next_button(frame) is not None
                      or match_quest_confirm(frame) is not None)
    toast_seen = False
    already_accepted = False
    if not dialog_visible:
        frame, book_match = _wait_for_dynamic_match(
            match_book_icon, 2.0, frames_per_poll=2)
        if book_match is not None:
            bubble_kind, bubble = "book", book_match
        else:
            bubble_kind, frame, bubble = _wait_for_task_bubble(ICON_WAIT_S)
        if bubble is None:
            # 任务接取后，起点 NPC 的灯泡可能已经消失。脚本重启后不能仅凭
            # 当前画面没有气泡就判断“没有任务”，应先去出口 NPC 检查是否
            # 已经满足交付条件；若不可交付，再回到打怪平台继续执行目标。
            _set_step("t4_accept", "skipped",
                      "当前没有可接任务气泡，按已接取处理并检查出口交付")
            already_accepted = True
            bubble_kind = ""
        elif bubble_kind in ("scroll3", "scroll2"):
            already_accepted = True
            _set_step("t4_accept", "skipped", "任务 4 已接取")
        elif bubble_kind == "book":
            already_accepted = True
            _set_step("t4_accept", "skipped",
                      "任务 4 已接取，进入出口交付阶段")
        else:
            _set_step("t4_accept", "running")
            _record("task4_accept",
                    f"点击任务气泡：{bubble_kind}", "info")
            _click_task_bubble(bubble_kind, frame, bubble)
            time.sleep(STEP_DELAY_S)
            counts = _click_dialog_until_gone(
                "任务 4 接取对话", allow_accept=True,
                limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
                watch_task3_toast=True)
            toast_seen = bool(counts.get("task3_toast"))
            _set_step("t4_accept", "success",
                      f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
                      f"确定 {counts['confirm']} 次")
            _record("task4_accept", "任务 4 接取对话已完成", "ok")
    else:
        _set_step("t4_accept", "running")
        counts = _click_dialog_until_gone(
            "任务 4 接取对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
            watch_task3_toast=True)
        toast_seen = bool(counts.get("task3_toast"))
        _set_step("t4_accept", "success",
                  f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
                  f"确定 {counts['confirm']} 次")
        _record("task4_accept", "任务 4 接取对话已完成", "ok")

    if already_accepted:
        _set_step("t4_progress", "running", "检查出口 NPC 是否已可交付")
        if _task4_turn_in_at_exit():
            _set_step("t4_progress", "success", "任务目标已完成")
            _set_step("t4_finish", "success", "已在出口 NPC 完成交付")
            with _lock:
                _state["done"] = True
                _state["step"] = "任务 4 已自动完成"
                _state["error"] = ""
            return
        _record("task4_turnin", "出口 NPC 尚不可交付，返回打怪平台")
        _task4_walk_to_world(780.0, 95.0)

    _set_step("t4_progress", "running")
    _record("task4_hunt", "启用 YOLO 挂机击杀 1 只小石球")
    if not _task4_hunt_one_kill():
        raise RuntimeError("YOLO 打怪未在限定时间内击杀小石球")
    _set_step("t4_progress", "success", "已击杀 1 只小石球")

    if _task4_turn_in_at_exit():
        _set_step("t4_finish", "success", "任务 4 已完成")
        with _lock:
            _state["done"] = True
            _state["step"] = "任务 4 已自动完成"
            _state["error"] = ""
    else:
        raise RuntimeError("出口 NPC 未出现可交付的任务气泡或对话")


TASK5_NPC_WORLD = (216.0, 275.0)
TASK6_NPC_WORLD = (1113.0, 215.0)


def _npc_bubble_roi(frame, world):
    """根据导航相机把 NPC 的世界坐标换算成画面搜索区域。"""
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
        if dbg is None:
            return None
        with dbg.lock:
            cam = list((dbg.info or {}).get("cam_M") or [])
        tx, ty = float(cam[0][2]), float(cam[1][2])
    except (IndexError, TypeError, ValueError):
        return None
    except Exception:  # noqa: BLE001
        return None
    if frame is None:
        return None
    height, width = frame.shape[:2]
    screen_x = float(world[0]) - tx
    feet_y = float(world[1]) - ty
    x0 = max(0.0, screen_x - 105.0)
    x1 = min(float(width), screen_x + 105.0)
    y0 = max(0.0, feet_y - 235.0)
    y1 = min(float(height), feet_y - 15.0)
    if x1 - x0 < 64.0 or y1 - y0 < 64.0:
        return None
    return x0 / width, y0 / height, x1 / width, y1 / height


def _task5_bubble_roi(frame):
    return _npc_bubble_roi(frame, TASK5_NPC_WORLD)


def _task6_bubble_roi(frame):
    return _npc_bubble_roi(frame, TASK6_NPC_WORLD)


def match_task5_icon(frame):
    """只识别任务 5 发布 NPC 罗宾附近的灯泡气泡。"""
    roi = _task5_bubble_roi(frame)
    if roi is None:
        return None
    return _match_template(frame, "step_icon", STEP_ICON_FILE,
                           ICON_MATCH_THRESH, roi=roi)


def match_task6_icon(frame):
    """只识别任务 6 右侧 NPC 附近的灯泡气泡。"""
    roi = _task6_bubble_roi(frame)
    if roi is None:
        return None
    return _match_template(frame, "step_icon", STEP_ICON_FILE,
                           ICON_MATCH_THRESH, roi=roi)


def _run_task5_accept():
    """前往罗宾，模板识别任务气泡并接取任务 5。"""
    with _lock:
        _state["task"] = "task5"
    _set_step("t5_focus", "running")
    _record("task5_start", "开始任务 5：前往蜗牛打猎场Ⅰ的罗宾")
    current = _normalise_map_id(_current_map_id())
    if current != "000040000":
        raise RuntimeError(f"任务 5 需要位于 000040000，当前地图为 {current or '未知'}")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 5")
    _focus_game()
    _set_step("t5_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())

    _set_step("t5_walk", "running")
    _record("task5_walk", "自动前往罗宾附近")
    _task4_walk_to_world(*TASK5_NPC_WORLD)
    _set_step("t5_walk", "success", "已到达罗宾附近")

    _set_step("t5_accept", "running")
    for attempt in range(3):
        frame, bubble = _wait_for_dynamic_match(
            match_task5_icon, 9.0, frames_per_poll=3, frame_gap=0.06)
        if bubble is None:
            continue
        _record("task5_accept",
                f"第 {attempt + 1} 次识别到任务 5 灯泡 score={bubble[0]:.3f}")
        _click_icon(frame, bubble)
        deadline = time.monotonic() + 4.0
        dialog_seen = False
        while time.monotonic() < deadline:
            time.sleep(0.15)
            check = screen.grabber.snapshot()
            if (match_next_button(check) is not None
                    or match_accept_buttons(check) is not None
                    or match_quest_confirm(check) is not None):
                dialog_seen = True
                break
        if not dialog_seen:
            _record("task5_accept", "气泡已点击但接取对话未出现，重试", "info")
            continue
        _set_step("t5_accept", "success", f"识别分 {bubble[0]:.3f}")
        _set_step("t5_dialog", "running")
        counts = _click_dialog_until_gone(
            "任务 5 接取对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0)
        if counts["accept"] <= 0:
            raise RuntimeError("任务 5 对话中没有识别到接受按钮")
        _set_step(
            "t5_dialog", "success",
            f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
            f"确定 {counts['confirm']} 次")
        check = screen.grabber.snapshot()
        if match_task5_icon(check) is not None:
            _record("task5_accept", "接取后任务灯泡仍然存在，继续确认", "info")
            continue
        _record("task5_accept", "任务 5 已接取", "ok")
        return
    raise RuntimeError("未识别到可接取的任务 5 灯泡，或点击后没有出现接受对话")


def _run_task5_complete():
    """识别任务 5 的书本完成气泡，点击并完成交付对话。"""
    frame = screen.grabber.snapshot()
    if (match_quest_confirm(frame) is not None
            or match_next_button(frame) is not None):
        counts = _click_dialog_until_gone(
            "任务 5 答题对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
            watch_task3_toast=True,
            option_selectors=(match_quiz_fly_north, match_quiz_magician))
        _set_step("t5_finish", "success",
                  f"下一页 {counts['next']} 次，确定 {counts['confirm']} 次")
        _record("task5_done", "任务 5 已完成", "ok")
        return
    frame, book = _wait_for_dynamic_match(
        lambda f: match_book_icon(f, exact_only=True), 10.0,
        frames_per_poll=3, frame_gap=0.06, fallback_fn=match_book_icon)
    if book is None:
        raise RuntimeError("任务 5 未出现可交付的书本气泡")
    _record("task5_complete",
            f"识别到任务 5 书本气泡 score={book[0]:.3f}", "ok")
    _click_book(frame, book)
    deadline = time.monotonic() + 4.0
    dialog_seen = False
    while time.monotonic() < deadline:
        time.sleep(0.15)
        check = screen.grabber.snapshot()
        if (match_next_button(check) is not None
                or match_quest_confirm(check) is not None
                or match_accept_buttons(check) is not None):
            dialog_seen = True
            break
    if not dialog_seen:
        _record("task5_complete", "书本已点击但未出现对话，等待确认", "info")
    counts = _click_dialog_until_gone(
        "任务 5 交付对话", allow_accept=True,
        limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
        watch_task3_toast=True,
        option_selectors=(match_quiz_fly_north, match_quiz_magician))
    check = screen.grabber.snapshot()
    if match_book_icon(check) is not None:
        raise RuntimeError("任务 5 交付对话结束后仍有书本气泡")
    _set_step("t5_finish", "success",
              f"下一页 {counts['next']} 次，确定 {counts['confirm']} 次")
    _record("task5_done", "任务 5 已完成", "ok")


def _scan_new_quest_markers():
    """扫描新地图当前画面中的任务气泡，返回可读标记列表。"""
    frame = screen.grabber.snapshot()
    found = []
    for kind, matcher in (
        ("灯泡", match_step_icon),
        ("书本", match_book_icon),
        ("卷轴", match_task3_scroll),
        ("苹果标记", match_task2_marker),
    ):
        match = matcher(frame)
        if match is not None:
            found.append((kind, f"({match[1]:.0f},{match[2]:.0f})",
                          round(match[0], 3)))
    return found


def _run_task5():
    """完成任务 5、前往下一地图并检查沿途新任务。"""
    with _lock:
        _state["task"] = "task5"
    _set_step("t5_focus", "running")
    _record("task5_start", "开始任务 5：接取/交付并前往下一路口")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 5")
    _focus_game()
    _set_step("t5_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())
    current = _normalise_map_id(_current_map_id())
    if current != "000040000":
        raise RuntimeError(f"任务 5 需要位于 000040000，当前地图为 {current or '未知'}")

    frame = screen.grabber.snapshot()
    dialog_visible = (match_accept_buttons(frame) is not None
                      or match_next_button(frame) is not None
                      or match_quest_confirm(frame) is not None)
    book_visible = match_book_icon(frame) is not None
    if dialog_visible or book_visible:
        for key in ("t5_walk", "t5_accept", "t5_dialog"):
            _set_step(key, "skipped", "任务 5 已接取，直接进入交付")
    else:
        _run_task5_accept()
    _run_task5_complete()

    _set_step("t5_next_map", "running")
    target = _advance_to_next_map()
    if not target:
        raise RuntimeError("任务 5 完成后没有找到下一张地图的传送门")
    _set_step("t5_next_map", "success", f"已自动进入下一地图 {target}")

    _set_step("t5_newquest", "running")
    time.sleep(1.0)
    markers = _scan_new_quest_markers()
    if markers:
        detail = "；".join(f"{kind} {position} score={score}"
                          for kind, position, score in markers)
    else:
        detail = "当前画面没有任务气泡"
    _set_step("t5_newquest", "success", detail)
    _record("task5_newquest", f"新地图任务检查：{detail}", "ok")
    with _lock:
        _state["done"] = True
        _state["step"] = f"任务 5 已完成，已到达 {target}；{detail}"
        _state["error"] = ""


def _task6_nav_cam():
    try:
        from navui import debugger as navdbg
        dbg = getattr(navdbg, "dbg", None)
        if dbg is None:
            return None
        with dbg.lock:
            cam = list((dbg.info or {}).get("cam_M") or [])
        if len(cam) >= 2 and len(cam[0]) >= 3 and len(cam[1]) >= 3:
            return float(cam[0][2]), float(cam[1][2])
    except Exception:  # noqa: BLE001
        pass
    return None


def _task6_vis_snails():
    from vision import detector

    with detector.det_lock:
        return list(detector.det_state.get("vis") or [])


def _task6_hunt_snails(required=10, timeout=240.0):
    """用 YOLO 轨迹锁定蜗牛，在同一平台逐一击杀并计数。"""
    from vision import detector

    detector.ensure_enabled()
    window.bring_to_front()
    killed = 0
    dead_tids = set()
    deadline = time.monotonic() + timeout
    last_exp = _task4_bar_exp()
    _record("task6_hunt", f"开始击杀 {required} 只蜗牛，初始经验={last_exp}")
    scan_dir = "right"
    logged_vis = False
    while killed < required and time.monotonic() < deadline:
        feet = _task4_feet()
        cam = _task6_nav_cam()
        vis = _task6_vis_snails()
        if cam is None or feet is None:
            time.sleep(0.25)
            continue
        if not logged_vis:
            sample = [(item.get("tid"), item.get("box"))
                      for item in vis[:6]]
            _record("task6_vis",
                    f"feet={feet} cam={cam} vis={sample}", "info")
            logged_vis = True
        candidates = []
        for item in vis:
            tid = item.get("tid")
            box = item.get("box") or []
            if tid is None or tid in dead_tids or len(box) < 4:
                continue
            wx = (float(box[0]) + float(box[2])) * 0.5 + cam[0]
            wy = float(box[3]) + cam[1]
            if abs(wy - feet[1]) > 130.0:
                continue
            candidates.append((abs(wx - feet[0]), tid, wx, wy))
        if not candidates:
            _record("task6_hunt", "当前平台没有可见蜗牛，沿平台寻找", "info")
            _press_combo((scan_dir,), hold_s=0.9, kind="task6-scan-platform")
            scan_dir = "left" if scan_dir == "right" else "right"
            time.sleep(0.35)
            continue
        candidates.sort(key=lambda row: row[0])
        _, target_tid, target_x, target_y = candidates[0]
        side = 1.0 if feet[0] >= target_x else -1.0
        desired_x = target_x + side * 55.0
        delta = desired_x - feet[0]
        if abs(delta) > 22.0:
            key = "right" if delta > 0 else "left"
            hold = min(2.2, max(0.10, abs(delta) / 114.0))
            _press_combo((key,), hold_s=hold, kind="task6-approach")
        feet = _task4_feet() or feet
        face = "left" if target_x < feet[0] else "right"
        _press_combo((face,), hold_s=0.06, kind="task6-face-target")
        attack_deadline = min(deadline, time.monotonic() + 12.0)
        missing = 0
        killed_target = False
        while time.monotonic() < attack_deadline:
            present = any(item.get("tid") == target_tid
                          for item in _task6_vis_snails())
            if not present:
                missing += 1
                if missing >= 3:
                    dead_tids.add(target_tid)
                    killed += 1
                    killed_target = True
                    exp = _task4_bar_exp()
                    _record("task6_hunt",
                            f"击杀蜗牛 {killed}/{required} tid={target_tid} "
                            f"经验={exp}", "ok")
                    break
            else:
                missing = 0
            press_key("attack", hold_s=0.06, kind="task6-attack")
            time.sleep(0.14)
        if not killed_target:
            _record("task6_hunt", f"目标 tid={target_tid} 未确认消失，换目标",
                    "info")
    if killed < required:
        raise RuntimeError(f"任务 6 只确认击杀 {killed}/{required} 只蜗牛")
    return killed


def _task6_turn_in():
    """返回右侧 NPC 叁，识别完成气泡并交付任务 6。"""
    _task4_walk_to_world(*TASK6_NPC_WORLD)
    time.sleep(0.8)
    for attempt in range(3):
        frame, bubble = _wait_for_dynamic_match(
            lambda f: match_book_icon(f, exact_only=True), 8.0,
            frames_per_poll=3, frame_gap=0.06, fallback_fn=match_book_icon)
        if bubble is None:
            raise RuntimeError("任务 6 完成后 NPC 叁没有出现书本气泡")
        _record("task6_turnin",
                f"第 {attempt + 1} 次识别到交付气泡 score={bubble[0]:.3f}")
        _click_book(frame, bubble)
        deadline = time.monotonic() + 5.0
        dialog_seen = False
        while time.monotonic() < deadline:
            time.sleep(0.15)
            check = screen.grabber.snapshot()
            if (match_next_button(check) is not None
                    or match_quest_confirm(check) is not None
                    or match_accept_buttons(check) is not None):
                dialog_seen = True
                break
        if not dialog_seen:
            _record("task6_turnin", "气泡已点击但对话未出现，重试", "info")
            continue
        counts = _click_dialog_until_gone(
            "任务 6 交付对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=8.0,
            watch_task3_toast=True)
        check = screen.grabber.snapshot()
        if (match_book_icon(check) is None
                and match_task2_marker(check) is None):
            _record("task6_turnin", "任务 6 交付完成", "ok")
            return counts
        _record("task6_turnin", "交付后仍有任务气泡，继续确认", "info")
    raise RuntimeError("任务 6 交付对话未使任务气泡消失")


def _run_task6_finish():
    """进入 000040001 打猎 10 只蜗牛，再返回 000040000 交付。"""
    _set_step("t6_hunt", "running")
    current = _normalise_map_id(_current_map_id())
    if current == "000040000":
        target = _advance_to_next_map(target_map="000040001",
                                      portal_name="east00")
        if target != "000040001":
            raise RuntimeError(f"未能进入 000040001，实际地图 {target}")
    elif current != "000040001":
        raise RuntimeError(f"任务 6 打猎需要位于 000040000/000040001，当前 {current}")
    killed = _task6_hunt_snails(10)
    _set_step("t6_hunt", "success", f"已击杀 {killed} 只蜗牛")

    _set_step("t6_return", "running")
    target = _advance_to_next_map(target_map="000040000",
                                  portal_name="west00")
    if target != "000040000":
        raise RuntimeError(f"未能返回 000040000，实际地图 {target}")
    counts = _task6_turn_in()
    _set_step("t6_return", "success",
              f"下一页 {counts['next']} 次，确定 {counts['confirm']} 次")
    _set_step("t6_finish", "success", "任务 6 完成")
    with _lock:
        _state["done"] = True
        _state["step"] = "任务 6 已完成"
        _state["error"] = ""
    _record("task6_done", "任务 6 已完成", "ok")


def _run_task6_accept():
    """前往 000040000 右侧 NPC，识别任务灯泡并接取任务 6。"""
    with _lock:
        _state["task"] = "task6"
    _set_step("t6_focus", "running")
    _record("task6_start", "开始任务 6：前往右侧 NPC 接取")
    if not _has_game_window():
        raise RuntimeError("未找到游戏窗口")
    if _lie_running():
        raise RuntimeError("测谎进行中，不能执行任务 6")
    _focus_game()
    _set_step("t6_focus", "success", "游戏窗口已前置")
    if partyinvite._uipi_would_block_click():
        raise RuntimeError(partyinvite._uipi_error_message())
    current = _normalise_map_id(_current_map_id())
    if current == "000040001":
        for key in ("t6_walk", "t6_accept", "t6_dialog"):
            _set_step(key, "skipped", "任务 6 已接取，继续打猎蜗牛")
        _run_task6_finish()
        return
    if current != "000040000":
        raise RuntimeError(f"任务 6 需要位于 000040000/000040001，当前地图为 {current or '未知'}")

    frame = screen.grabber.snapshot()
    if (match_accept_buttons(frame) is not None
            or match_next_button(frame) is not None
            or match_quest_confirm(frame) is not None):
        for key in ("t6_walk", "t6_accept"):
            _set_step(key, "skipped", "任务 6 已接取，继续当前对话")
        _set_step("t6_dialog", "running")
        counts = _click_dialog_until_gone(
            "任务 6 进度对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=12.0,
            watch_task3_toast=True)
        _set_step(
            "t6_dialog", "success",
            f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
            f"确定 {counts['confirm']} 次")
        _run_task6_finish()
        return
    marker = match_task2_marker(frame)
    if marker is not None:
        for key in ("t6_walk", "t6_accept"):
            _set_step(key, "skipped", "任务 6 已接取，点击进行中气泡")
        _record("task6_accept",
                f"识别到任务 6 进行中气泡 score={marker[0]:.3f}", "ok")
        _click_task2_marker(frame, marker)
        _set_step("t6_dialog", "running")
        counts = _click_dialog_until_gone(
            "任务 6 进度对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=12.0,
            watch_task3_toast=True)
        _set_step(
            "t6_dialog", "success",
            f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
            f"确定 {counts['confirm']} 次")
        _run_task6_finish()
        return

    _set_step("t6_walk", "running")
    _record("task6_walk", "自动前往右侧 NPC")
    _task4_walk_to_world(*TASK6_NPC_WORLD)
    _set_step("t6_walk", "success", "已到达右侧 NPC")

    _set_step("t6_accept", "running")
    for attempt in range(3):
        frame, bubble = _wait_for_dynamic_match(
            match_task6_icon, 9.0, frames_per_poll=3, frame_gap=0.06)
        if bubble is None:
            continue
        _record("task6_accept",
                f"第 {attempt + 1} 次识别到任务 6 灯泡 score={bubble[0]:.3f}")
        _click_icon(frame, bubble)
        deadline = time.monotonic() + 4.0
        dialog_seen = False
        while time.monotonic() < deadline:
            time.sleep(0.15)
            check = screen.grabber.snapshot()
            if (match_next_button(check) is not None
                    or match_accept_buttons(check) is not None
                    or match_quest_confirm(check) is not None):
                dialog_seen = True
                break
        if not dialog_seen:
            _record("task6_accept", "气泡已点击但对话未出现，重试", "info")
            continue
        _set_step("t6_accept", "success", f"识别分 {bubble[0]:.3f}")
        _set_step("t6_dialog", "running")
        counts = _click_dialog_until_gone(
            "任务 6 接取对话", allow_accept=True,
            limit=TASK2_DIALOG_LIMIT, first_wait=5.0,
            watch_task3_toast=True)
        _set_step(
            "t6_dialog", "success",
            f"下一页 {counts['next']} 次，接受 {counts['accept']} 次，"
            f"确定 {counts['confirm']} 次")
        check = screen.grabber.snapshot()
        if match_task6_icon(check) is not None:
            _record("task6_accept", "接取后任务灯泡仍然存在，继续确认", "info")
            continue
        _run_task6_finish()
        return
    raise RuntimeError("未识别到可接取的任务 6 灯泡，或点击后没有出现对话")


def status():
    with _lock:
        data = dict(_state)
        data["steps"] = [dict(item) for item in _state["steps"]]
        data["trace"] = [dict(item) for item in _state["trace"]]
        data["tasks"] = _task_snapshot(
            {item["key"]: item for item in _state["steps"]})
    data["input"] = partyinvite.input_route()
    data["enabled"] = ENABLED
    return data


def _task_snapshot(steps_by_key):
    """把零散的识别/点击步骤按任务分组供 WebUI 显示。"""
    tasks = []
    for key, label, title, keys in TASK_GROUPS:
        substeps = [dict(steps_by_key[k]) for k in keys if k in steps_by_key]
        states = [item["state"] for item in substeps]
        if "failed" in states:
            state = "failed"
        elif "running" in states:
            state = "running"
        elif states and all(s in ("success", "skipped") for s in states):
            state = "success"
        elif any(s in ("success", "running") for s in states):
            state = "running"
        else:
            state = "pending"
        detail = next((item["detail"] for item in substeps
                       if item["state"] in ("failed", "running")), "")
        tasks.append({
            "key": key,
            "label": label,
            "title": title,
            "state": state,
            "detail": detail,
            "steps": substeps,
        })
    return tasks


def _finish_completed_task(selected, reason=None):
    """当前任务已完成时，直接走当前任务出口。"""
    detail = reason or "当前地图未检测到任务图标，按已完成处理并前往出口"
    _record("task_done", detail, "ok")
    for step_key in TASK_STEPS.get(selected, ()):
        _set_step(step_key, "skipped", detail)
    if selected == "task6":
        _advance_to_next_map(target_map="000040000", portal_name="west00")
        _set_step("t6_return", "running")
        counts = _task6_turn_in()
        _set_step("t6_return", "success",
                  f"下一页 {counts['next']} 次，确定 {counts['confirm']} 次")
        _set_step("t6_finish", "success", "任务 6 已完成")
        step = "任务 6 已完成"
    else:
        target = _advance_to_next_map()
        step = (f"{selected} 已完成，已自动前往下一地图 {target}"
                if target else f"{selected} 已完成")
    with _lock:
        _state["done"] = True
        _state["step"] = step
        _state["error"] = ""


def run_once(explicit_task=None):
    """一键执行当前地图对应的新手任务，也可显式指定 task1 / task2。"""
    if not ENABLED:
        return {"ok": False, "msg": "新手任务功能已暂时屏蔽", **status()}
    selected = _select_task(explicit_task)
    current_map = _normalise_map_id(_current_map_id())
    with _lock:
        if _state["running"]:
            return {"ok": False, "msg": "新手任务正在执行中", **status()}
        old_steps = {item["key"]: dict(item) for item in _state["steps"]}
        steps = _fresh_steps()
        selected_keys = set(TASK_STEPS[selected])
        for item in steps:
            if item["key"] in selected_keys:
                continue
            old = old_steps.get(item["key"])
            if old is not None:
                item["state"] = old.get("state", "pending")
                item["detail"] = old.get("detail", "")
        _state.update({
            "running": True,
            "done": False,
            "task": selected,
            "step": "前置游戏窗口",
            "error": "",
            "last_score": 0.0,
            "last_box": None,
            "toast_seen": False,
            "toast_score": 0.0,
            "steps": steps,
            "trace": [],
        })
    try:
        if (explicit_task is None
                and _map_stage_rank(current_map) >= len(TASK_STAGE_ORDER)):
            detail = "当前地图已越过所有新手任务，前置任务按已完成处理"
            _mark_prior_tasks_done("task6")
            for step_key in TASK_STEPS["task6"]:
                _set_step(step_key, "skipped", detail)
            _record("task_done", detail, "ok")
            with _lock:
                _state["done"] = True
                _state["step"] = detail
                _state["error"] = ""
            return {"ok": True, **status()}
        _refresh_minimap_at_task_start()
        _mark_prior_tasks_done(selected)
        if _current_task_done_from_minimap(selected, current_map):
            _finish_completed_task(selected)
            return {"ok": True, **status()}
        if selected == "task2":
            _run_task2()
            return {"ok": True, **status()}
        if selected == "task3":
            _run_task3()
            target = _advance_to_next_map()
            if target:
                with _lock:
                    _state["done"] = True
                    _state["step"] = f"任务 3 已完成，已自动进入下一地图 {target}"
                    _state["error"] = ""
            return {"ok": True, **status()}
        if selected == "travel":
            _run_travel()
            return {"ok": True, **status()}
        if selected == "task4":
            _run_task4()
            return {"ok": True, **status()}
        if selected == "task5":
            _run_task5()
            return {"ok": True, **status()}
        if selected == "task6":
            _run_task6_accept()
            return {"ok": True, **status()}
        _set_step("focus", "running")
        _record("start", "开始任务 1：新手任务")
        if not _has_game_window():
            raise RuntimeError("未找到游戏窗口")
        if _lie_running():
            raise RuntimeError("测谎进行中，不能执行新手任务")
        _focus_game()
        _set_step("focus", "success", "游戏窗口已前置")
        if partyinvite._uipi_would_block_click():
            raise RuntimeError(partyinvite._uipi_error_message())
        _note_toast(screen.grabber.snapshot())

        _set_step("base", "running")
        _record("base", "等待基础操作说明弹窗")
        frame, match = _wait_for_dialog()
        if match is None:
            _set_step("base", "skipped", "当前画面未出现该弹窗，已跳过")
            _record("base", "当前画面未出现基础操作说明弹窗，已跳过", "ok")
        else:
            _set_step("base", "success", f"识别分 {match[0]:.3f}")
            for attempt in range(CONFIRM_ATTEMPTS):
                _click_confirm(frame, match)
                time.sleep(STEP_DELAY_S)
                if _wait_until_gone(match_baseoperation):
                    break
                if attempt + 1 >= CONFIRM_ATTEMPTS:
                    raise RuntimeError("点击确定后基础操作说明弹窗没有关闭")
                frame = screen.grabber.snapshot()
                match = match_baseoperation(frame)
                if match is None:
                    break
            _record("base", "基础操作说明已确认", "ok")

        clicks = 0
        post_next_clicks = 0
        toast_seen = False
        toast_score = 0.0
        confirm_done = False
        skip_task1_finish = False
        frame = screen.grabber.snapshot()
        accept_match = match_accept_buttons(frame)
        if accept_match is not None:
            _set_step("icon", "skipped", "当前已在接受任务对话框")
            _set_step("next", "skipped", "当前已在接受任务对话框")
            _set_step("accept", "running")
            _record("accept", "当前已在接受任务对话框，直接点击接受")
            _accept_quest(frame, accept_match)
            _set_step("confirm", "running")
            post_next_clicks, toast_seen, toast_score = (
                _complete_quest_dialog(optional=True))
            confirm_done = True
        elif (match_quest_confirm(frame) is not None
              or match_next_button(frame) is not None):
            _set_step("icon", "skipped", "当前已在任务对话页")
            _set_step("next", "skipped", "当前已在任务对话页")
            _set_step("accept", "skipped", "当前已在任务对话页")
            _set_step("confirm", "running")
            _record("confirm", "当前已在任务对话页，继续点下一页直到确定")
            post_next_clicks, toast_seen, toast_score = _complete_quest_dialog()
            confirm_done = True
        elif (book_result := _wait_for_dynamic_match(
                lambda f: match_book_icon(f, exact_only=True),
                BOOK_QUICK_WAIT_S))[1] is not None:
            book_frame, book_match = book_result
            for key in ("base", "icon", "next", "accept",
                        "confirm", "finish"):
                _set_step(key, "skipped", "任务 1 已完成")
            _record("book_icon", "当前已在任务 1 接取完成状态，直接执行交付")
            _complete_book_quest(book_frame, book_match)
            skip_task1_finish = True
            toast_seen = bool(_state.get("toast_seen"))
            toast_score = float(_state.get("toast_score") or 0.0)
        else:
            _set_step("icon", "running")
            _record("icon", "等待任务提示气泡")
            frame, match = _wait_for_dynamic_match(
                lambda f: match_step_icon(f, exact_only=True), ICON_WAIT_S,
                fallback_fn=match_step_icon)
            if match is None:
                _finish_completed_task(
                    "task1",
                    "本图未识别到任务提示气泡，按已完成处理并前往下一地图")
                return {"ok": True, **status()}
            _set_step("icon", "success", f"识别分 {match[0]:.3f}")
            _click_icon(frame, match)
            time.sleep(STEP_DELAY_S)
            _record("icon", "任务提示气泡已点击", "ok")

            _set_step("next", "running")
            _record("next", "等待对话“下一页”和“接受”按钮")
            clicks, accept_match = _run_dialog_chain("接受任务后", 1,
                                                     terminal="accept")
            _set_step("next", "success", f"共点击 {clicks} 次")
            _record("next", f"“下一页”共点击 {clicks} 次", "ok")
            _set_step("accept", "success",
                      f"识别分 {accept_match[0]:.3f}")
            _record("accept", "已接受任务", "ok")
            _set_step("confirm", "running")
            post_next_clicks, toast_seen, toast_score = (
                _complete_quest_dialog(optional=True))
            confirm_done = True

        if not skip_task1_finish:
            _set_step("finish", "running")
            if toast_seen:
                _set_step("finish", "success",
                          f"任务完成弹窗 score={toast_score}")
            elif confirm_done:
                _set_step("finish", "success", "确定已点击，对话已关闭")
            else:
                _set_step("finish", "success", "对话已结束")
            _complete_book_quest()
        with _lock:
            _state["done"] = True
            _state["step"] = "新手任务已完成"
            _state["error"] = ""
        _record("success",
                f"任务 1 完成：灯泡接取、书本交付 "
                f"（下一页点击 {clicks + post_next_clicks} 次）",
                "ok")
        return {"ok": True, **status()}
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        with _lock:
            _state["error"] = message
            _state["step"] = "失败"
        _fail_running_step(message)
        _record("failed", message, "error")
        return {"ok": False, "msg": message, **status()}
    finally:
        with _lock:
            _state["running"] = False


def reset():
    """清除最近一次执行结果，允许重新点击按钮尝试。"""
    with _lock:
        if _state["running"]:
            return status()
        _state.update({
            "done": False,
            "task": "",
            "step": "待机",
            "last_score": 0.0,
            "last_box": None,
            "error": "",
            "toast_seen": False,
            "toast_score": 0.0,
            "steps": _fresh_steps(),
            "trace": [],
        })
    return status()
