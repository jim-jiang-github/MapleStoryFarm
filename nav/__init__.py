# -*- coding: utf-8 -*-
"""基于 WZ 地图数据的实时定位与自动寻路。

两级定位（推荐）：
    from nav import NavPipeline
    nav = NavPipeline(102000000)      # 建库一次（~350ms）
    st = nav.update(frame)            # 小地图粗定位 -> 全景精定位 -> 名牌精定位
    st["player_world"]                # 人物精确世界坐标
    st["cam"]["M"]                    # 相机 screen->world 变换
    st["visible"]                     # 视口内的地面/绳梯

单级（只有全景图，不读小地图）：
    from nav import Locator, NavGraph, Overlay
    loc = Locator(102000000)
    info = loc.locate(frame)          # ORB 冷启动 ~45ms / 稳态 2~4ms
    loc.locate(frame, hint=mini)      # 传小地图结果可跳过 ORB
    graph = NavGraph(loc.md)
    ids, acts, cost = graph.path((x1,y1), (x2,y2))
    img = Overlay(loc).draw(frame, path_ids=ids, graph=graph)
"""
from .mapdata import MapData
from .locator import Locator
from .minilocator import MinimapLocator
from .charplate import CharPlate
from .pipeline import NavPipeline
from .navgraph import NavGraph
from .overlay import Overlay

__all__ = ["MapData", "Locator", "MinimapLocator", "CharPlate",
           "NavPipeline", "NavGraph", "Overlay"]
