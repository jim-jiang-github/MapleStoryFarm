# -*- coding: utf-8 -*-
"""人物名字牌精定位：用玩家自己的名字文字做模板匹配，唯一锁定本人。

为什么换成名字牌（用户拍板）：
  - 原来的 CharPlate 找「蓝色圆角称号牌」，靠颜色连通域判定。画面里挤着一堆
    玩家/宠物时蓝色长条到处都是，很容易认错人；而且牌子矩形是连通域外接框，
    中心随文字长度/装饰浮动，像素级精度不够。
  - 名字「煎饼1987」是**固定文字 + 固定 UI 样式**，白字深色描边，全画面唯一，
    模板匹配能精确到 1px，且不会匹配到别人的名字。名字条相对人物是固定偏移
    （显示在脚底下方、水平居中），所以拿它当人物坐标基准最稳。

输出口径与 CharPlate 完全一致：`screen` = 人物**中心**的屏幕坐标，交给
NavPipeline 用相机 M 换算成 player_world（脚底再由 anchor_dy 还原）。
名字牌中心 -> 人物中心的偏移 name_dx/name_dy 是**可校准参数**（和 anchor_dy
一样），画面上会同时画出名字牌框与推算的人物点，方便一眼对齐。

性能：默认只在小地图预测位置附近 ±radius 的 ROI 里搜，且优先复用上一帧的
尺度与位置（帧间名字基本不动）；多尺度金字塔只 7 档，稳态 <2ms/帧。
模板文件不存在时静默降级，pipeline 自动回退到称号牌/小地图，headless 自测
用的合成帧不会因此失败。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

TPL_PATH = Path(__file__).resolve().parent / "data" / "nameplate.png"
# 名字牌中心 -> 人物中心的默认偏移（屏幕像素，y 向下为正）。
# 名字条在人物脚底下方、人物中心又在脚底上方，合起来人物中心在名字上方约 55px。
# 这是基于标定的初值，页面可调；画面会画出两者让用户对齐。
# 实测（同一帧里名字牌模板命中 (613.5,409.5)，称号牌标定的人物中心约 (640,335)，
# 脚底黄色十字 (640,395)）：名字条在人物**脚底下方**、且模板只截了左半段，
# 所以中心要右移一点、上移接近一个人物高度。这两个值是**页面可校准参数**。
NAME_DX = 26.0
NAME_DY = -75.0
REF_SCALE = 0.88              # 上面偏移是在这个模板尺度下标定的（网页截图）
REF_TPL_H = 18                # 标定偏移时用的名字牌模板高度（px）。外部人物锚点
                              # 按「实际牌高 / (REF_TPL_H*REF_SCALE)」缩放偏移，
                              # 不需要模板文件本身在场。
SCALES = (0.68, 0.78, 0.88, 1.00, 1.12, 1.26, 1.42)
THRESH = 0.60                 # TM_CCOEFF_NORMED 阈值（真机截图实测 0.80）
RADIUS = 240                  # 有小地图预测时，ROI 半边长
LOCAL_RADIUS = 70             # 有上一帧结果时，先在这个小范围里找
# 全画面兜底时排除的 UI 区（底部 HUD / 顶部任务栏），归一化
SEARCH = (0.05, 0.10, 0.95, 0.86)


class NamePlate:
    """输入 BGR 帧，输出 dict(ok, conf, box, center, screen, scale, ms)。"""

    def __init__(self, template=TPL_PATH, name_dx=NAME_DX, name_dy=NAME_DY,
                 scales=SCALES, thresh=THRESH, radius=RADIUS):
        self.name_dx = float(name_dx)
        self.name_dy = float(name_dy)
        self.scales = tuple(float(s) for s in scales)
        self.thresh = float(thresh)
        self.radius = float(radius)
        self.tpl = None
        self.last = {}
        try:
            img = cv2.imread(str(template), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size:
                self.tpl = img
        except Exception:                                    # noqa: BLE001
            self.tpl = None
        self._last_scale = None
        self._last_center = None

    # ---- 可校准偏移 -----------------------------------------------------
    def set_offset(self, dx=None, dy=None):
        if dx is not None:
            self.name_dx = float(dx)
        if dy is not None:
            self.name_dy = float(dy)

    # ---- ROI ------------------------------------------------------------
    def _roi(self, frame, expect_screen):
        h, w = frame.shape[:2]
        if self._last_center is not None:
            cx, cy = self._last_center
            r = LOCAL_RADIUS
            x0, y0 = int(cx - r), int(cy - r)
            x1, y1 = int(cx + r), int(cy + r)
        elif expect_screen is not None:
            ex, ey = expect_screen
            # 名字牌在人物下方，ROI 中心往下挪一点更好罩住
            x0, y0 = int(ex - self.radius), int(ey - self.radius * 0.7)
            x1, y1 = int(ex + self.radius), int(ey + self.radius * 1.3)
        else:
            x0, y0 = int(SEARCH[0] * w), int(SEARCH[1] * h)
            x1, y1 = int(SEARCH[2] * w), int(SEARCH[3] * h)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        return x0, y0, x1, y1

    def _match(self, roi_gray, scales):
        best = None
        th, tw = self.tpl.shape[:2]
        for s in scales:
            t = (self.tpl if abs(s - 1.0) < 1e-9 else
                 cv2.resize(self.tpl, None, fx=s, fy=s,
                            interpolation=(cv2.INTER_AREA if s < 1
                                           else cv2.INTER_LINEAR)))
            hh, ww = t.shape[:2]
            if hh >= roi_gray.shape[0] or ww >= roi_gray.shape[1]:
                continue
            res = cv2.matchTemplate(roi_gray, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if best is None or mx > best[0]:
                best = (float(mx), s, loc, (ww, hh))
        return best

    # ---- 对外 -----------------------------------------------------------
    def locate(self, frame, expect_screen=None):
        t0 = time.perf_counter()
        out = {"ok": False, "conf": 0.0, "box": None, "center": None,
               "screen": None, "scale": None, "ms": 0.0,
               "tpl": self.tpl is not None}
        if self.tpl is None or frame is None:
            self.last = out
            return out

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = self._roi(frame, expect_screen)
        roi = gray[y0:y1, x0:x1]

        # 稳态快路径：上一帧锁定尺度 + 局部小 ROI，只跑 1 次 matchTemplate。
        # 全画面多尺度约 60~70ms，会吃掉整个 20Hz 预算，只在冷启动/跟丢时用。
        best = None
        if roi.size and self._last_scale:
            best = self._match(roi, (self._last_scale,))
        if best is None or best[0] < self.thresh:
            if self._last_center is None:
                best = self._match(roi, self.scales) if roi.size else None
                if best is None or best[0] < self.thresh:
                    fx0, fy0 = int(SEARCH[0] * frame.shape[1]), int(SEARCH[1] * frame.shape[0])
                    fx1, fy1 = int(SEARCH[2] * frame.shape[1]), int(SEARCH[3] * frame.shape[0])
                    roi = gray[fy0:fy1, fx0:fx1]
                    x0, y0 = fx0, fy0
                    best = self._match(roi, self.scales) if roi.size else None
                if best is None or best[0] < self.thresh:
                    out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    self.last = out
                    return out
            if self._last_center is not None:
                cx, cy = self._last_center
                s = self._last_scale or REF_SCALE
                k = s / REF_SCALE
                out.update({
                    "ok": True,
                    "conf": 0.0,
                    "held": True,
                    "center": [round(cx, 1), round(cy, 1)],
                    "screen": [round(cx + self.name_dx * k, 1),
                               round(cy + self.name_dy * k, 1)],
                    "scale": s,
                    "ms": round((time.perf_counter() - t0) * 1000, 2),
                })
                self.last = out
                return out

        conf, s, (lx, ly), (ww, hh) = best
        bx, by = x0 + lx, y0 + ly
        cx, cy = bx + ww / 2.0, by + hh / 2.0
        self._last_scale = s
        self._last_center = (cx, cy)
        # 窗口分辨率/UI 缩放变了，名字牌也跟着变大变小，偏移必须同比缩放，
        # 否则换分辨率后人物坐标会整体偏几十 px。
        k = s / REF_SCALE
        out.update({
            "ok": True,
            "conf": round(conf, 3),
            "held": False,
            "box": [int(bx), int(by), int(ww), int(hh)],
            "center": [round(cx, 1), round(cy, 1)],
            "screen": [round(cx + self.name_dx * k, 1),
                       round(cy + self.name_dy * k, 1)],
            "scale": s,
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        self.last = out
        return out
