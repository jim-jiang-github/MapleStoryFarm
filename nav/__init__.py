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

自动寻路（爬到地图最顶端，闭环：抓屏→定位→A*→按键→反馈→重规划）：
    from nav import MapData, NavGraph, AutoRunner, SimWorld, wincap
    g = NavGraph(MapData(102000000))
    # 真机见 tools/nav_autorun.py：observe=NavPipeline.update(grab_frame()),
    # send=bot.Sender / hidinput.HidKeyboard，fg/focus=wincap 前台闸门，
    # anchor_dy=96 把「人物中心」还原成图节点的「脚底」坐标。
    # 离线自测：SimWorld 当假游戏，send=world，command 驱动，绝不发真键。
    runner = AutoRunner(g, observe, send, goal=g.top_goal(), anchor_dy=96.0)
    res = runner.run()                # res["state"] == "reached" 表示到顶端带
命令行：
    python tools/nav_autorun.py --once          # 单帧校准（不发键/不需管理员）
    python tools/nav_autorun.py --dry-run       # 纯离线闭环自测
    python tools/nav_autorun.py --input soft    # 真机（须管理员，见根目录 bat）
    python test/unit_test/test_nav_autopilot.py          # 提交前自测（全绿才可提交）
"""
from .mapdata import MapData
from .locator import Locator
from .minilocator import MinimapLocator
from .charplate import CharPlate
from .nameplate import NamePlate, NAME_DX, NAME_DY
from .pipeline import NavPipeline
from .navgraph import NavGraph, jump_feasible
from .overlay import Overlay
from .pilot import Pilot
from .simworld import SimWorld, sim_reachable
from .driver import AutoRunner
# wincap 是平台模块：顶层 import 全部包在 try + sys.platform 判断里，
# 非 Windows / 少装 pywin32 时只是 WIN32_OK=False，不影响 import nav。
from . import wincap

__all__ = ["MapData", "Locator", "MinimapLocator", "CharPlate",
           "NamePlate", "NAME_DX", "NAME_DY",
           "NavPipeline", "NavGraph", "jump_feasible", "Overlay",
           "Pilot", "SimWorld", "sim_reachable", "AutoRunner", "wincap"]
