# -*- coding: utf-8 -*-
"""怪物头顶血条辅助判定。

YOLO 会因为技能特效、延迟、伤害数字短暂丢怪。这个模块只在怪物框正上方
一条固定高度的窄条里找受击血条，并把血量百分比挂到该 tid 上。
血条只作为辅助状态：没有连续可靠的空条证据时返回 unknown 或 low。
"""
from __future__ import annotations

import time

import cv2
import numpy as np

# 搜索范围：宽度严格用怪物框本身；血条必须位于怪物框上方。
ROI_UP_PX = 32
ROI_DOWN_PX = 1
REF_H = 768.0

GREEN_HUE = (35, 90)
GREEN_SAT_MIN = 45
GREEN_VAL_MIN = 45
DARK_MAX = 80
MIN_BAR_W = 10
MIN_GREEN_RUN = 3
MIN_BAR_ABOVE_PX = 2
MIN_BAR_ROWS = 2
MIN_BAR_H = 3
MAX_BAR_H = 16
MIN_BAR_ASPECT_RATIO = 2.5
MIN_OUTLINE_COVERAGE = 0.55
MIN_SIDE_COVERAGE = 0.35
EXPECTED_WIDTH_MIN_RATIO = 0.65
EXPECTED_WIDTH_MAX_RATIO = 1.45
EMPTY_POSITION_RATIO = 0.35

LOW_PCT = 20.0
EMPTY_PCT = 7.0
LOW_CONFIRM = 2
EMPTY_CONFIRM = 3
EMPTY_CONFIRM_SEC = 0.25
DEAD_BLACKLIST_SEC = 2.0
GHOST_TTL_SEC = 0.8
STATE_TTL_SEC = 6.0


def _roi_size(frame_h):
    scale = max(0.5, float(frame_h) / REF_H)
    return max(36, int(round(ROI_UP_PX * scale))), max(1, int(round(ROI_DOWN_PX * scale)))


def _runs(mask):
    """一行 mask 里的连续 True 区间，返回 [(start, end_exclusive)]。"""
    out = []
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _rectangle_outline_coverage(mask):
    """返回深色矩形上、下边和左右边的覆盖率。"""
    h, w = mask.shape
    top = np.count_nonzero(mask[0]) / float(w)
    bottom = np.count_nonzero(mask[-1]) / float(w)
    sides = (np.count_nonzero(mask[:, 0]) + np.count_nonzero(mask[:, -1])) / float(2 * h)
    return top, bottom, sides


def _green_reading(green, dark, x, y, w, h):
    """从已验证的深色条框内读取绿色填充，返回百分比和填充像素数。"""
    best = None
    green_rows = set()
    for yy in range(1, h - 1):
        row_green = green[y + yy, x:x + w]
        for gs, ge in _runs(row_green):
            if ge - gs < MIN_GREEN_RUN:
                continue
            row_bar = row_green | dark[y + yy, x:x + w]
            left = gs
            right = ge - 1
            while left > 0 and row_bar[left - 1]:
                left -= 1
            while right + 1 < row_bar.size and row_bar[right + 1]:
                right += 1

            # 左侧通常有 1~3 px 边框。从绿色起点开始计算有效条宽，
            # 避免左侧背景被计入分母而把正常血量压低。
            bar_w = right - gs + 1
            if bar_w < MIN_BAR_W:
                continue
            fill = int(np.count_nonzero(row_green[gs:right + 1]))
            if fill < MIN_GREEN_RUN:
                continue
            green_rows.add(yy)
            candidate = (fill, bar_w, gs, right + 1)
            if best is None or (candidate[0], -candidate[1]) > (best[0], -best[1]):
                best = candidate

    if best is None or len(green_rows) < MIN_BAR_ROWS:
        return None
    fill, bar_w, _, _ = best
    pct = max(0.0, min(100.0, fill / float(bar_w) * 100.0))
    return pct, fill, len(green_rows)


def _matches_expected(comp_box, expected):
    cx1, cy1, cx2, cy2 = map(float, comp_box)
    ex1, ey1, ex2, ey2 = map(float, expected[:4])
    candidate_w = cx2 - cx1
    candidate_h = cy2 - cy1
    expected_w = max(1.0, ex2 - ex1)
    expected_h = max(1.0, ey2 - ey1)
    width_ratio = candidate_w / expected_w
    if not (EXPECTED_WIDTH_MIN_RATIO <= width_ratio <= EXPECTED_WIDTH_MAX_RATIO):
        return False

    center_x = (cx1 + cx2) / 2.0
    expected_center_x = (ex1 + ex2) / 2.0
    center_y = (cy1 + cy2) / 2.0
    expected_center_y = (ey1 + ey2) / 2.0
    max_dx = max(8.0, expected_w * EMPTY_POSITION_RATIO)
    max_dy = max(3.0, expected_h)
    return abs(center_x - expected_center_x) <= max_dx and abs(center_y - expected_center_y) <= max_dy


def _find_bar(frame, box, expected=None):
    """在怪物正上方找绿色血条或已确认消失的空血条。

    有效血条必须具有完整的深色矩形边框，至少连续两行有绿色填充。
    expected 只来自此前真实识别到的绿色血条；只有这种历史成立时，
    才允许同位置、同宽度的全黑血条作为空血候选。
    """
    h, w = frame.shape[:2]
    x1 = int(max(0, round(float(box[0]))))
    x2 = int(min(w, round(float(box[2]))))
    top = float(box[1])
    up, down = _roi_size(h)
    y1 = int(max(0, int(round(top)) - up))
    y2 = int(min(h, int(round(top)) + down))
    if x2 - x1 < MIN_BAR_W or y2 - y1 < MIN_BAR_H:
        return None

    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    green = ((hsv[:, :, 0] >= GREEN_HUE[0]) & (hsv[:, :, 0] <= GREEN_HUE[1])
             & (hsv[:, :, 1] >= GREEN_SAT_MIN) & (hsv[:, :, 2] >= GREEN_VAL_MIN))
    dark = gray <= DARK_MAX

    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    green_candidates = []
    empty_candidates = []

    for index in range(1, count):
        x, y, bar_w, bar_h, area = (int(v) for v in stats[index])
        if bar_w < MIN_BAR_W or bar_h < MIN_BAR_H or bar_h > MAX_BAR_H:
            continue
        if bar_w / float(bar_h) < MIN_BAR_ASPECT_RATIO:
            continue

        # 血条位于怪物框上方。预留 MIN_BAR_ABOVE_PX，避免把怪物身体边缘
        # 或框顶附近的深色轮廓当作血条。
        if y + bar_h > roi.shape[0] - MIN_BAR_ABOVE_PX:
            continue

        component_dark = labels[y:y + bar_h, x:x + bar_w] == index
        top_cov, bottom_cov, side_cov = _rectangle_outline_coverage(component_dark)
        if min(top_cov, bottom_cov) < MIN_OUTLINE_COVERAGE:
            continue
        if side_cov < MIN_SIDE_COVERAGE:
            continue

        comp_box = [x1 + x, y1 + y, x1 + x + bar_w, y1 + y + bar_h]
        reading = _green_reading(green, dark, x, y, bar_w, bar_h)
        if reading is not None:
            pct, fill, green_rows = reading
            expected_penalty = 0.0
            if expected is not None:
                expected_w = max(1.0, float(expected[2]) - float(expected[0]))
                expected_penalty = abs(bar_w - expected_w)
            score = fill + green_rows * 4.0 - expected_penalty
            green_candidates.append({
                "pct": pct,
                "box": comp_box,
                "conf": round(min(1.0, 0.55 + green_rows * 0.1), 2),
                "source": "green",
                "_score": score,
            })
            continue

        if expected is None or not _matches_expected(comp_box, expected):
            continue
        green_pixels = int(np.count_nonzero(green[y:y + bar_h, x:x + bar_w]))
        if green_pixels != 0:
            continue
        empty_candidates.append({
            "pct": 0.0,
            "box": comp_box,
            "conf": 0.7,
            "source": "empty",
            "_score": area,
        })

    candidates = green_candidates or empty_candidates
    if not candidates:
        return None
    best = max(candidates, key=lambda item: item["_score"]).copy()
    best.pop("_score", None)
    return best


class MobHpTracker:
    """按 tid 维护血条读数和死亡短期黑名单。"""

    def __init__(self):
        self.states = {}

    def reset(self):
        self.states.clear()

    def _new_state(self, mob, now):
        return {
            "box": list(map(float, mob["box"])),
            "name": mob.get("name"),
            "conf": float(mob.get("conf") or 0.0),
            "last_seen": now,
            "bar": None,
            "last_pct": None,
            "low": 0,
            "empty": 0,
            "empty_since": None,
            "dead_until": 0.0,
        }

    @staticmethod
    def _info(tid, state, detected, hp_state):
        return {
            "tid": tid,
            "name": state.get("name"),
            "hp_pct": state.get("last_pct"),
            "hp_bar": list(state.get("bar") or []) or None,
            "hp_conf": detected["conf"] if detected else None,
            "hp_state": hp_state,
            "hp_source": detected["source"] if detected else None,
            "hp_ghost": False,
        }

    def _apply_green(self, state, detected):
        state["bar"] = list(detected["box"])
        state["last_pct"] = float(detected["pct"])
        state["empty"] = 0
        state["empty_since"] = None
        if detected["pct"] <= LOW_PCT:
            state["low"] += 1
        else:
            state["low"] = 0

    def _apply_empty(self, state, now):
        state["empty"] += 1
        if state["empty_since"] is None:
            state["empty_since"] = now
        elapsed = now - state["empty_since"]
        if state["empty"] < EMPTY_CONFIRM or elapsed < EMPTY_CONFIRM_SEC:
            return False
        state["last_pct"] = 0.0
        state["dead_until"] = now + DEAD_BLACKLIST_SEC
        return True

    def observe(self, frame, mobs, now=None):
        """返回 (hp_by_tid, ghost_mobs)。

        ghost_mobs 用于 YOLO 被特效遮住、但绿色血条证明怪还活着时短暂续命。
        空血条必须经过连续帧和时间确认，短暂遮挡不会直接判死。
        """
        now = time.time() if now is None else float(now)
        mobs = list(mobs or [])
        seen = set()
        hp_by_tid = {}
        ghosts = []

        for mob in mobs:
            tid = mob.get("tid")
            if tid is None or not mob.get("box"):
                continue
            seen.add(tid)
            state = self.states.get(tid)
            if state is None:
                state = self._new_state(mob, now)
                self.states[tid] = state
            state["box"] = list(map(float, mob["box"]))
            state["name"] = mob.get("name")
            state["conf"] = float(mob.get("conf") or 0.0)
            state["last_seen"] = now

            detected = _find_bar(frame, state["box"], expected=state.get("bar"))
            if detected and detected["source"] == "green":
                self._apply_green(state, detected)
                hp_state = "low" if state["low"] >= LOW_CONFIRM else "alive"
            elif detected and detected["source"] == "empty":
                if self._apply_empty(state, now):
                    hp_state = "dead"
                else:
                    previous = state.get("last_pct")
                    hp_state = "low" if previous is not None and previous <= LOW_PCT else "unknown"
            else:
                state["empty"] = 0
                state["empty_since"] = None
                previous = state.get("last_pct")
                hp_state = "low" if previous is not None and previous <= LOW_PCT else "unknown"

            if now < state.get("dead_until", 0.0):
                hp_state = "dead"
                state["last_pct"] = 0.0
            hp_by_tid[tid] = self._info(tid, state, detected, hp_state)

        for tid, state in list(self.states.items()):
            if tid in seen or now < state.get("dead_until", 0.0):
                continue
            if now - state.get("last_seen", 0.0) > GHOST_TTL_SEC:
                continue

            detected = _find_bar(frame, state["box"], expected=state.get("bar"))
            if detected and detected["source"] == "green":
                self._apply_green(state, detected)
                hp_state = "low" if state["low"] >= LOW_CONFIRM else "alive"
                hp_by_tid[tid] = self._info(tid, state, detected, hp_state)
                ghosts.append({
                    "tid": tid,
                    "name": state.get("name"),
                    "box": list(state["box"]),
                    "conf": max(0.80, state.get("conf", 0.0)),
                    "hits": 99,
                    "misses": 0,
                    "hp_ghost": True,
                })
            elif detected and detected["source"] == "empty":
                if self._apply_empty(state, now):
                    hp_by_tid[tid] = self._info(tid, state, detected, "dead")

        expired = [
            tid for tid, state in self.states.items()
            if now - state.get("last_seen", 0.0) > STATE_TTL_SEC
            and now >= state.get("dead_until", 0.0)
        ]
        for tid in expired:
            self.states.pop(tid, None)
        return hp_by_tid, ghosts
