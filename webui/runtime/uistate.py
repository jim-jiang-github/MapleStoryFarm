# -*- coding: utf-8 -*-
"""面板 UI 状态（哪张技能卡被选中）：纯显示状态，不参与决策。"""
import json
import threading

from infra import jsonstore
from infra import paths as apppaths


# ---------------- 面板 UI 状态（哪个技能「选中」了） ----------------
# 纯显示状态，**不参与决策**：选中只是让画面只画那一个技能的范围框（调范围的
# 时候不被其它技能的框糊在一起），打不打、先打谁完全由 cfg["skills"] 的顺序决定。
# 和 botconf.json 分开放：那是 bot 的参数，混进这种「哪张卡被点了」的状态会让
# clamp_cfg 过滤得莫名其妙。
UI_FILE = apppaths.DATA_DIR / "ui.json"
ui_lock = threading.Lock()
ui_state = {"skill_focus": -1}       # -1 = 没选中，照旧全画


def _load_ui_state():
    if not UI_FILE.exists():
        return
    try:
        raw = json.loads(UI_FILE.read_text(encoding="utf-8"))
        f = int(raw.get("skill_focus", -1))
    except Exception as e:  # noqa: BLE001
        print(f"[ui] 读取 {UI_FILE.name} 失败，用默认值: {e}")
        return
    with ui_lock:
        ui_state["skill_focus"] = f if f >= 0 else -1


def _save_ui_state():
    try:
        with ui_lock:
            data = dict(ui_state)
        jsonstore.write_json(UI_FILE, data, indent=None)
    except Exception as e:  # noqa: BLE001
        print(f"[ui] 写 {UI_FILE.name} 失败: {e}")


def reload_profile():
    global UI_FILE
    UI_FILE = apppaths.DATA_DIR / "ui.json"
    with ui_lock:
        ui_state["skill_focus"] = -1
    _load_ui_state()


_load_ui_state()
