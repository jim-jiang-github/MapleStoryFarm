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
DATA_DIR = Path(os.environ.get("TIMESAVER_MAPDATA_DIR") or (ROOT / "mapdata"))
DATA_DIR_WZ = DATA_DIR
_DEFAULT_DATA_DIR = DATA_DIR


FULLMAP_FILES = ("fullmap.png", "fullmap_nobg.png")   # 新布局在前，旧布局兜底
from .minidata import (MINIMAP_MASK_FILE, load_minimap,  # noqa: E402,F401
                       navigation_root)


def active_data_dir():
    """Resolve the navigation root dynamically while preserving DATA_DIR patches."""
    if DATA_DIR != _DEFAULT_DATA_DIR:
        return Path(DATA_DIR)
    return Path(navigation_root())


def map_dir(map_id):
    """图号 → 数据目录。目录名可能带前导零（000020001），传进来的图号
    却常被转成了 int（20001），所以按「原样 / 补零到 9 位 / 去零」依次找。"""
    base = active_data_dir()
    raw = str(map_id).strip()
    names = [raw]
    if raw.isdigit():
        names += [raw.zfill(9), str(int(raw))]
    for name in names:
        d = base / name
        if (d / "annotations.json").is_file():
            return d
    return base / raw


def fullmap_path(directory):
    """全景图文件：新布局 fullmap.png，旧布局 fullmap_nobg.png。"""
    for name in FULLMAP_FILES:
        p = directory / name
        if p.is_file():
            return p
    return directory / FULLMAP_FILES[0]


class MapData:
    """一张地图的静态几何。构造一次即可，之后只读、线程安全。"""

    def __init__(self, map_id=102000000):
        dw = map_dir(map_id)
        self.map_id = int(map_id) if str(map_id).strip().isdigit() else map_id
        ann = json.loads((dw / "annotations.json").read_text(encoding="utf-8"))
        try:
            self.annotations_version = int(ann.get("version") or 0)
        except (TypeError, ValueError):
            self.annotations_version = 0
        down_jump = ann.get("down_jump")
        self.down_jump = down_jump if isinstance(down_jump, dict) else None
        fm = ann["fullmap"]
        # 可选：地图导出带竖直碰撞墙时，人物中心需要离墙的碰撞半宽（px）。
        # 老地图没有这个字段 → 0，规划器保持原行为。
        self.body_half_w = float(ann.get("body_half_w", 0.0))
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
            is_ladder = r["type"] == "ladder"
            pad = r.get("bbox_pad", 14.0 if is_ladder else 7.0)
            (raw["rope"] if r["type"] == "rope" else raw["ladder"]).append(
                {"x": x, "y1": y1, "y2": y2, "l": 0,
                 "pad": float(pad)})
        d = dw
        self.dir = d
        self.name = raw.get("map_name", "")
        self.street = raw.get("street_name", "")
        self.minx = float(raw["minx"])
        self.miny = float(raw["miny"])
        self.size = tuple(raw["size"])
        vr = ann.get("vr") or ann.get("view_range")
        if isinstance(vr, dict):
            try:
                self.view_bounds = (float(vr["left"]), float(vr["top"]),
                                    float(vr["right"]), float(vr["bottom"]))
            except (KeyError, TypeError, ValueError):
                self.view_bounds = None
        else:
            self.view_bounds = None
        self.footholds = raw["foothold"]
        self.ropes = raw["rope"]
        self.ladders = raw["ladder"]
        self._by_id = {int(s["id"]): s for s in self.footholds}
        xs = [v for s in self.footholds for v in (s["x1"], s["x2"])]
        ys = [v for s in self.footholds for v in (s["y1"], s["y2"])]
        self.bounds = ((min(xs), min(ys), max(xs), max(ys)) if xs else
                       (self.minx, self.miny,
                        self.minx + self.size[0], self.miny + self.size[1]))
        if self.view_bounds is None and self.footholds:
            # 旧资源没有导出 VR 时按客户端兜底规则近似：
            # Footholdtree.cpp 的 walls=(左+25, 右-25)，borders=(顶-300, 底+100)。
            # 下边界再钳到全景图内容底边，避免把镜头推进贴图外。
            left, top, right, bottom = self.bounds
            content_bottom = self.miny + self.size[1]
            vr_bottom = min(bottom + 100.0, content_bottom)
            vr_bottom = max(vr_bottom, bottom + 10.0)
            self.view_bounds = (left + 25.0, top - 300.0,
                                right - 25.0, vr_bottom)

    # ---- 坐标换算 -------------------------------------------------------
    def w2p(self, wx, wy):
        """世界 -> 全景图像素。"""
        return wx - self.minx, wy - self.miny

    def p2w(self, px, py):
        """全景图像素 -> 世界。"""
        return px + self.minx, py + self.miny

    def camera_bounds(self):
        """相机可到达的地图边界。

        客户端按 WZ 的 VRLeft/Top/Right/Bottom 钳制相机；全景图可能比 VR 大，
        直接拿全景图尺寸当边界会让贴边时相机偏移。旧资源没有 VR 时继续用全景图。
        """
        if self.view_bounds is not None:
            return self.view_bounds
        return (self.minx, self.miny,
                self.minx + self.size[0], self.miny + self.size[1])

    @staticmethod
    def seg_y_at(seg, x):
        """斜坡：给定世界 x，返回该地面段上的站立 y；x 越界返回 None。"""
        x1, y1, x2, y2 = seg["x1"], seg["y1"], seg["x2"], seg["y2"]
        lo, hi = min(x1, x2), max(x1, x2)
        if x < lo - 1e-6 or x > hi + 1e-6 or abs(x2 - x1) < 1e-6:
            return None
        return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

    def ground_at(self, wx, wy, tol=8.0, x_tol=0.0):
        """找角色脚下最近的地面：返回 (seg, 站立y)；找不到返回 None。

        ``x_tol`` 只用于判断人物是否踩地：脚底定位有几像素横向误差时，
        站在平台边缘仍应算落地。寻路连边和点击吸附保留默认 0。
        """
        best, gap = None, tol
        margin = max(0.0, float(x_tol or 0.0))
        for s in self.footholds:
            y = self.seg_y_at(s, wx)
            if y is None:
                if margin <= 0.0:
                    continue
                x1, x2 = float(s["x1"]), float(s["x2"])
                lo, hi = sorted((x1, x2))
                if wx < lo - margin or wx > hi + margin:
                    continue
                clamped_x = lo if wx < lo else hi if wx > hi else wx
                y = self.seg_y_at(s, clamped_x)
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
