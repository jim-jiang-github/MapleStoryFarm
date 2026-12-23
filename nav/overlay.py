# -*- coding: utf-8 -*-
"""把世界坐标的地形/绳梯/路径投影到当前画面上（用于调试与人工验收）。"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

COLOR_FH = (60, 235, 95)        # 绿：可站立地面
COLOR_FH_NO_DOWN = (40, 40, 230)  # 红：禁止下穿的地形
COLOR_ROPE = (255, 210, 0)      # 青：绳索
COLOR_LADDER = (0, 150, 255)    # 橙：梯子
COLOR_PATH = (0, 60, 255)       # 红：规划路径
COLOR_NODE = (255, 0, 255)      # 紫：路径节点


def _down_jump_info(md):
    """返回 (map_forbidden, {from_fh: spans})；老地图/缺字段返回 None。"""
    if md is None:
        return None
    try:
        version = int(getattr(md, "annotations_version", 0) or 0)
    except (TypeError, ValueError):
        version = 0
    dj = getattr(md, "down_jump", None)
    if version < 10 or not isinstance(dj, dict):
        return None
    by_fh = defaultdict(list)
    for sp in dj.get("spans") or []:
        if not isinstance(sp, dict):
            continue
        try:
            fid = int(sp["from_fh"])
            x0 = float(sp["x0"])
            x1 = float(sp["x1"])
        except (KeyError, TypeError, ValueError):
            continue
        by_fh[fid].append({
            "x0": min(x0, x1),
            "x1": max(x0, x1),
            "can_down_jump": bool(sp.get("can_down_jump")),
        })
    return bool(dj.get("map_forbidden", False)), by_fh


class Overlay:
    def __init__(self, locator):
        self.loc = locator

    def _p(self, wx, wy):
        q = self.loc.to_screen(wx, wy)
        return None if q is None else (int(round(q[0])), int(round(q[1])))

    def draw(self, frame, geo=None, path_ids=None, graph=None,
             show_fh=True, show_climb=True, show_path=True, alpha=0.75):
        """直接在 frame 上叠加（会修改传入图像）；返回 frame。"""
        if self.loc.M is None:
            return frame
        h, w = frame.shape[:2]
        out = frame.copy() if alpha >= 1.0 else frame
        layer = out if alpha >= 1.0 else frame.copy()

        if geo is None:
            v = self.loc.view_rect(w, h)
            geo = self.loc.md.visible(v) if v else {"foothold": [], "rope": [], "ladder": []}

        def clip(p):
            return (-2000 < p[0] < w + 2000 and -2000 < p[1] < h + 2000)

        if show_fh:
            dj_info = _down_jump_info(getattr(self.loc, "md", None))
            for s in geo["foothold"]:
                a = self._p(s["x1"], s["y1"])
                b = self._p(s["x2"], s["y2"])
                if a and b and clip(a) and clip(b):
                    self._draw_foothold(layer, s, dj_info, clip)
        if show_climb:
            # 绳索只画中心线；梯子画攀爬区矩形，和游戏里的外形一致。
            for r in geo["rope"]:
                a = self._p(r["x"], r["y1"])
                b = self._p(r["x"], r["y2"])
                if a and b and clip(a) and clip(b):
                    cv2.line(layer, a, b, COLOR_ROPE, 2, cv2.LINE_AA)
            for r in geo["ladder"]:
                pad = float(r.get("pad", 14.0))
                p1 = self._p(r["x"] - pad, r["y1"])
                p2 = self._p(r["x"] + pad, r["y2"])
                if p1 and p2 and clip(p1) and clip(p2):
                    cv2.rectangle(layer, p1, p2, COLOR_LADDER, 2,
                                  cv2.LINE_AA)

        if show_path and path_ids and graph is not None:
            pts = []
            for i in path_ids:
                x, y, _ = graph.nodes[i]
                p = self._p(x, y)
                if p:
                    pts.append(p)
            for a, b in zip(pts, pts[1:]):
                cv2.line(layer, a, b, COLOR_PATH, 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(layer, p, 3, COLOR_NODE, -1)

        if alpha < 1.0:
            cv2.addWeighted(layer, alpha, out, 1 - alpha, 0, out)
        return out

    def _draw_foothold(self, layer, s, dj_info, clip):
        """默认绿色；只把明确标为 can_down_jump=false 的区间画红色。

        spans 是按采样网格生成的：相邻允许 span 之间的小空隙不代表地形
        禁止下跳，不能把整个 foothold 先涂红再回填绿色，否则平台上会出现
        一段一段的红色假象。
        """
        if dj_info is None:
            a = self._p(s["x1"], s["y1"])
            b = self._p(s["x2"], s["y2"])
            cv2.line(layer, a, b, COLOR_FH, 2, cv2.LINE_AA)
            return
        map_forbidden, by_fh = dj_info
        x1, y1 = float(s["x1"]), float(s["y1"])
        x2, y2 = float(s["x2"]), float(s["y2"])
        fid = int(s["id"])
        a = self._p(x1, y1)
        b = self._p(x2, y2)
        if map_forbidden or abs(x2 - x1) <= 1e-6:
            cv2.line(layer, a, b,
                     COLOR_FH_NO_DOWN if map_forbidden else COLOR_FH,
                     2, cv2.LINE_AA)
            return
        cv2.line(layer, a, b, COLOR_FH, 2, cv2.LINE_AA)
        lo, hi = min(x1, x2), max(x1, x2)
        md = getattr(self.loc, "md", None)

        def y_at(x):
            if md is not None and hasattr(md, "seg_y_at"):
                y = md.seg_y_at(s, x)
                if y is not None:
                    return float(y)
            t = (x - x1) / (x2 - x1)
            return y1 + (y2 - y1) * t

        for sp in by_fh.get(fid, ()):
            if sp["can_down_jump"]:
                continue
            xa = max(lo, sp["x0"])
            xb = min(hi, sp["x1"])
            if xa > xb + 1e-6:
                continue
            pa = self._p(xa, y_at(xa))
            if pa is None or not clip(pa):
                continue
            if xb - xa < 0.5:
                cv2.circle(layer, pa, 2, COLOR_FH_NO_DOWN, -1, cv2.LINE_AA)
                continue
            pb = self._p(xb, y_at(xb))
            if pb and clip(pb):
                cv2.line(layer, pa, pb, COLOR_FH_NO_DOWN, 2, cv2.LINE_AA)

    def world_marker(self, frame, wx, wy, label="", color=(0, 0, 255)):
        p = self._p(wx, wy)
        if p is None:
            return frame
        cv2.drawMarker(frame, p, color, cv2.MARKER_CROSS, 18, 2)
        if label:
            cv2.putText(frame, label, (p[0] + 10, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame
