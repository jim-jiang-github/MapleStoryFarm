# -*- coding: utf-8 -*-
"""地图几何数据：世界坐标 <-> 全景图像素，以及视口裁剪。

数据来源：WZ 导出的 foothold / rope / ladder，全部在同一个世界坐标系（像素）。
世界坐标 x 向右、y 向下；全景图像素 = 世界坐标 - (minx, miny)，scale=1。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MAPLE_MAPDATA_DIR") or (ROOT / "mapdata"))
DATA_DIR_WZ = DATA_DIR


FULLMAP_FILES = ("fullmap.png", "fullmap_nobg.png")   # 新布局在前，旧布局兜底
MINIMAP_MASK_FILE = "minimap_mask.png"


def map_dir(map_id):
    """图号 → 数据目录。目录名可能带前导零（000020001），传进来的图号
    却常被转成了 int（20001），所以按「原样 / 补零到 9 位 / 去零」依次找。"""
    raw = str(map_id).strip()
    names = [raw]
    if raw.isdigit():
        names += [raw.zfill(9), str(int(raw))]
    for name in names:
        d = DATA_DIR / name
        if (d / "annotations.json").is_file():
            return d
    return DATA_DIR / raw


def fullmap_path(directory):
    """全景图文件：新布局 fullmap.png，旧布局 fullmap_nobg.png。"""
    for name in FULLMAP_FILES:
        p = directory / name
        if p.is_file():
            return p
    return directory / FULLMAP_FILES[0]


def load_minimap(directory, file_name):
    """读小地图图片，返回 (bgr, alpha)。alpha=255 的像素是地图内容。

    旧布局把透明度放在 minimap.png 的 alpha 通道里；新布局是不透明图 +
    单独的 minimap_mask.png（白 = 内容）。两种都归一成同一个返回值，
    读不到图返回 (None, None)。
    """
    import cv2
    import numpy as np
    src = cv2.imread(str(directory / file_name), cv2.IMREAD_UNCHANGED)
    if src is None:
        return None, None
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    alpha = src[:, :, 3].copy() if src.shape[2] == 4 else None
    bgr = np.ascontiguousarray(src[:, :, :3])
    mask_path = directory / MINIMAP_MASK_FILE
    mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_path.is_file() else None)
    if mask is not None:
        if mask.shape[:2] != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        alpha = mask if alpha is None else cv2.min(alpha, mask)
    if alpha is None:
        alpha = np.full(bgr.shape[:2], 255, np.uint8)
    return bgr, alpha


class MapData:
    """一张地图的静态几何。构造一次即可，之后只读、线程安全。"""

    def __init__(self, map_id=102000000):
        dw = map_dir(map_id)
        self.map_id = int(map_id) if str(map_id).strip().isdigit() else map_id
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
