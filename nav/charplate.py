# -*- coding: utf-8 -*-
"""人物名牌精定位：用「蓝色称号牌」找出人物在屏幕上的精确位置。

为什么用称号牌而不是名字牌：
  - 名字牌「煎饼1987」是白字黑描边，直接压在画面上，换角色/换名字就失效，
    模板匹配 80ms 也太慢。
  - 蓝色圆角称号牌（带红心图标）是客户端固定 UI 样式，颜色检测全帧唯一命中，
    <1ms，且与人物绑定：牌子在人物正下方，中心 x 与人物 x 基本重合。

输出人物屏幕坐标，配合 Locator.to_world() 即得到精确世界坐标：
  小地图黄点有 1/16 量化误差（±16 世界像素），名牌 + 相机 M 可精确到 1px。
多人组队时可能有多个牌子，用小地图给的粗世界坐标换算出的预期屏幕位置挑最近的。
"""
from __future__ import annotations

import time

import cv2
import numpy as np

# 搜索区（归一化）：人物被相机锁在画面中央附近，排除顶部任务栏/底部状态栏
SEARCH = (0.18, 0.28, 0.88, 0.70)
# 牌子中心/顶边 -> 人物锚点的偏移。
# 用 ORB 全局重定位的真值 M 反标：黄点 world->screen (671.6,396.8)，
# 牌子 cx=682 top=462，故 (-10.4, -65.2)。取整数便于维护。
FOOT_DX = -10
FOOT_DY = 65


class CharPlate:
    """输入 BGR 帧，输出人物屏幕坐标 (x,y) 与牌子矩形。"""

    def __init__(self, search=SEARCH, foot_dx=FOOT_DX, foot_dy=FOOT_DY):
        self.search = search
        self.foot_dx, self.foot_dy = foot_dx, foot_dy
        self.last = {}

    def _candidates(self, frame, near=None, radius=150):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = [int(v * (w if i % 2 == 0 else h))
                          for i, v in enumerate(self.search)]
        if near is not None:
            # 有小地图预测位置时只搜附近，面积通常缩到 1/10，快得多
            nx, ny = near
            x0 = max(x0, int(nx - radius)); x1 = min(x1, int(nx + radius))
            y0 = max(y0, int(ny - radius)); y1 = min(y1, int(ny + radius))
        if x1 - x0 < 40 or y1 - y0 < 30:
            return []
        b, g, r = cv2.split(frame[y0:y1, x0:x1].astype(np.int16))
        blue = ((b > r + 25) & (b > 90) & (b > g + 8)).astype(np.uint8) * 255
        # 横向闭运算把牌子边框/文字连成一条
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
        closed = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, kh)
        n, lab, st, ct = cv2.connectedComponentsWithStats(closed, 8)
        out = []
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < 120 or bw < 35 or bh < 8 or bw / max(1, bh) < 2.2:
                continue
            # 牌子内部应有亮色文字（排除纯蓝色 UI 块）
            sub = frame[y0 + y:y0 + y + bh, x0 + x:x0 + x + bw]
            bright = float((sub.max(2) > 190).mean())
            if bright < 0.12:
                continue
            out.append({
                "box": [int(x0 + x), int(y0 + y), int(bw), int(bh)],
                "area": int(area),
                "cx": float(x0 + x + bw / 2),
                "top": float(y0 + y),
                "bright": round(bright, 2),
            })
        return out

    def locate(self, frame, expect_screen=None):
        """返回 dict(ok, ms, screen, box, candidates, conf)。

        expect_screen: 由小地图粗世界坐标经相机 M 换算出的预期人物屏幕位置，
                       多个牌子时选最近的一个。
        """
        t0 = time.perf_counter()
        cands = self._candidates(frame, near=expect_screen)
        if not cands and expect_screen is not None:
            # 近处没找到（人物可能在画面边缘）-> 退回全搜索区
            cands = self._candidates(frame)
        out = {"ok": False, "ms": 0.0, "screen": None, "box": None,
               "candidates": cands, "conf": 0.0}
        if not cands:
            out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.last = out
            return out
        if expect_screen is not None and len(cands) > 1:
            ex, ey = expect_screen
            cands.sort(key=lambda c: (c["cx"] - ex) ** 2 + (c["top"] - ey) ** 2)
        else:
            cands.sort(key=lambda c: -c["area"])
        best = cands[0]
        out["box"] = best["box"]
        out["screen"] = [round(best["cx"] + self.foot_dx, 1),
                         round(best["top"] - self.foot_dy, 1)]
        out["conf"] = round(min(1.0, best["area"] / 600), 2)
        out["ok"] = True
        out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.last = out
        return out
