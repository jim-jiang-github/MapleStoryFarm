# -*- coding: utf-8 -*-
"""地图几何数据：世界坐标 <-> 全景图像素，以及视口裁剪。

数据来源：WZ 导出的 foothold / rope / ladder，全部在同一个世界坐标系（像素）。
世界坐标 x 向右、y 向下；全景图像素 = 世界坐标 - (minx, miny)，scale=1。
"""
from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).with_name("data")
DATA_DIR_WZ = Path(__file__).with_name("data")


class MapData:
    """一张地图的静态几何。构造一次即可，之后只读、线程安全。"""

    def __init__(self, map_id=102000000):
        self.map_id = int(map_id)
        d = DATA_DIR / str(self.map_id)
        dw = DATA_DIR_WZ / str(self.map_id)
        if (dw / "annotations.json").is_file():
            ann = json.loads((dw / "annotations.json").read_text(encoding="utf-8"))
            fm = ann["fullmap"]
            raw = {
                "map_name": ann.get("name", ""),
                "street_name": ann.get("street_name", ""),
                "minx": fm["minx"], "miny": fm["miny"], "scale": fm["s"],
                "size": [fm["w"], fm["h"]],
                "foothold": [
                    {"id": f["id"], "x1": f["world"][0], "y1": f["world"][1],
                     "x2": f["world"][2], "y2": f["world"][3],
                     "prev": f["prev"], "next": f["next"], "layer": f["layer"]}
                    for f in ann["footholds"]
                ],
                "rope": [], "ladder": [],
            }
            for r in ann["ladders_ropes"]:
                x, y1, y2 = r["world"]
                (raw["rope"] if r["type"] == "rope" else raw["ladder"]).append(
                    {"x": x, "y1": y1, "y2": y2, "l": 0})
            d = dw
        else:
            raw = json.loads((d / "map.json").read_text(encoding="utf-8"))
        self.dir = d
        self.name = raw.get("map_name", "")
        self.street = raw.get("street_name", "")
        self.minx = float(raw["minx"])
        self.miny = float(raw["miny"])
        self.size = tuple(raw["size"])
        self.footholds = raw["foothold"]
        self.ropes = raw["rope"]
        self.ladders = raw["ladder"]
        self._by_id = {int(s["id"]): s for s in self.footholds}
        xs = [v for s in self.footholds for v in (s["x1"], s["x2"])]
        ys = [v for s in self.footholds for v in (s["y1"], s["y2"])]
        self.bounds = (min(xs), min(ys), max(xs), max(ys))

    # ---- 坐标换算 -------------------------------------------------------
    def w2p(self, wx, wy):
        """世界 -> 全景图像素。"""
        return wx - self.minx, wy - self.miny

    def p2w(self, px, py):
        """全景图像素 -> 世界。"""
        return px + self.minx, py + self.miny

    @staticmethod
    def seg_y_at(seg, x):
        """斜坡：给定世界 x，返回该地面段上的站立 y；x 越界返回 None。"""
        x1, y1, x2, y2 = seg["x1"], seg["y1"], seg["x2"], seg["y2"]
        lo, hi = min(x1, x2), max(x1, x2)
        if x < lo - 1e-6 or x > hi + 1e-6 or abs(x2 - x1) < 1e-6:
            return None
        return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

    def ground_at(self, wx, wy, tol=8.0):
        """找角色脚下最近的地面：返回 (seg, 站立y)；找不到返回 None。"""
        best, gap = None, tol
        for s in self.footholds:
            y = self.seg_y_at(s, wx)
            if y is None:
                continue
            d = abs(y - wy)
            if d < gap:
                best, gap = (s, y), d
        return best

    def visible(self, view, pad=90):
        """给定视口世界矩形 (x0,y0,x1,y1)，只返回落在其中的几何。

        避免每帧把 530 段全画一遍。返回 dict(foothold, rope, ladder)。
        """
        x0, y0, x1, y1 = view
        x0 -= pad; y0 -= pad; x1 += pad; y1 += pad

        def seg_hit(s):
            a, b, c, d = s["x1"], s["y1"], s["x2"], s["y2"]
            return max(a, c) >= x0 and min(a, c) <= x1 and max(b, d) >= y0 and min(b, d) <= y1

        def climb_hit(r):
            return (x0 <= r["x"] <= x1
                    and max(r["y1"], r["y2"]) >= y0
                    and min(r["y1"], r["y2"]) <= y1)

        return {
            "foothold": [s for s in self.footholds if seg_hit(s)],
            "rope": [r for r in self.ropes if climb_hit(r)],
            "ladder": [r for r in self.ladders if climb_hit(r)],
        }
