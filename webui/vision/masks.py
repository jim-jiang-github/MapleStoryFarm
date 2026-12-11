# -*- coding: utf-8 -*-
"""UI 排除区：检测前把固定 UI 涂灰，区域可在 WebUI 框选并持久化。"""
import json
import threading

from infra import jsonstore
from infra import paths as apppaths


# ---------------- UI 排除区（可在 WebUI 框选 / 保存） ----------------
# 归一化坐标（占客户区宽高的比例，与分辨率无关），存在同目录 masks.json 里。
MASK_FILE = apppaths.data_file("masks.json")
MASK_GRAY = 114  # 与 YOLO letterbox 填充值一致，对模型最"无感"
MIN_MASK_SIZE = 0.01  # 最小边长（归一化），防止手抖画出零面积小框
# 底栏固定屏蔽区：始终生效，不随角色配置，也不在面板里编辑。
FIXED_MASKS = ((0.0, 0.897, 1.0, 1.0),)
DEFAULT_MASKS = json.loads(
    apppaths.default_config_file("masks.json").read_text(encoding="utf-8")
)["masks"]

mask_lock = threading.Lock()  # 保护 UI_MASKS 的读改写 + 落盘
UI_MASKS = []                   # [{"id","x1","y1","x2","y2"}]


def _clamp01(v):
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def _clean_mask(raw, fallback_id=""):
    """把任意输入整理成一个合法区域；太小或坐标非法返回 None。"""
    if not isinstance(raw, dict):
        return None
    try:
        x1 = _clamp01(float(raw["x1"]))
        y1 = _clamp01(float(raw["y1"]))
        x2 = _clamp01(float(raw["x2"]))
        y2 = _clamp01(float(raw["y2"]))
    except (KeyError, TypeError, ValueError):
        return None
    if any(v != v for v in (x1, y1, x2, y2)):        # NaN
        return None
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 < MIN_MASK_SIZE or y2 - y1 < MIN_MASK_SIZE:
        return None
    return {"id": str(raw.get("id") or fallback_id),
            "x1": round(x1, 4), "y1": round(y1, 4),
            "x2": round(x2, 4), "y2": round(y2, 4)}


def load_masks():
    if MASK_FILE.exists():
        try:
            data = json.loads(MASK_FILE.read_text(encoding="utf-8"))
            items = data.get("masks", []) if isinstance(data, dict) else data
            out, seen = [], set()
            for i, raw in enumerate(items):
                m = _clean_mask(raw, f"m{i + 1}")
                if m is None or m["id"] in seen:
                    continue
                seen.add(m["id"])
                out.append(m)
            return out
        except Exception as e:  # noqa: BLE001
            print(f"[mask] 读取 {MASK_FILE.name} 失败，改用默认区域: {e}")
    return [dict(m) for m in DEFAULT_MASKS]


def save_masks(masks):
    jsonstore.write_json(MASK_FILE, {"masks": masks})


def mask_snapshot():
    with mask_lock:
        return [dict(m) for m in UI_MASKS]


def mask_rects():
    """固定底栏 + 用户自定义区域。"""
    return fixed_mask_rects() + user_mask_rects()


def fixed_mask_rects():
    return list(FIXED_MASKS)


def user_mask_rects():
    """用户自定义区域快照，加锁一次取出。"""
    with mask_lock:
        return [(m["x1"], m["y1"], m["x2"], m["y2"]) for m in UI_MASKS]


def _next_mask_id():
    existing = {m["id"] for m in UI_MASKS}
    n = 1
    while f"m{n}" in existing:
        n += 1
    return f"m{n}"


UI_MASKS = load_masks()


def reload_profile():
    global MASK_FILE
    MASK_FILE = apppaths.data_file("masks.json")
    loaded = load_masks()
    with mask_lock:
        UI_MASKS[:] = loaded


def apply_ui_mask(frame, rects=None):
    """把这些区域涂成中性灰：模型根本看不到固定 UI，从根上消灭"灯泡变蝙蝠"。"""
    h, w = frame.shape[:2]
    for fx1, fy1, fx2, fy2 in (rects if rects is not None else mask_rects()):
        frame[int(fy1 * h):int(fy2 * h), int(fx1 * w):int(fx2 * w)] = MASK_GRAY
    return frame


def in_ui_mask(box, w, h, rects=None):
    """检测框中心落在排除区内则丢弃（涂灰之外的双保险）。"""
    cx = (box[0] + box[2]) / 2 / w
    cy = (box[1] + box[3]) / 2 / h
    for fx1, fy1, fx2, fy2 in (rects if rects is not None else mask_rects()):
        if fx1 <= cx <= fx2 and fy1 <= cy <= fy2:
            return True
    return False
