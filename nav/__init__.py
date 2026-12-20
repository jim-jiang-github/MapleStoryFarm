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
from importlib import import_module

# Import navigation components lazily.  Minimap-only code paths import
# ``nav.minidata``/``nav.minilocator`` without loading A*, overlays, or the
# Windows capture adapter.
_EXPORTS = {
    "MapData": (".mapdata", "MapData"),
    "Locator": (".locator", "Locator"),
    "MinimapLocator": (".minilocator", "MinimapLocator"),
    "CharPlate": (".charplate", "CharPlate"),
    "NAME_DX": (".nameplate", "NAME_DX"),
    "NAME_DY": (".nameplate", "NAME_DY"),
    "NavPipeline": (".pipeline", "NavPipeline"),
    "NavGraph": (".navgraph", "NavGraph"),
    "jump_feasible": (".navgraph", "jump_feasible"),
    "Overlay": (".overlay", "Overlay"),
    "Pilot": (".pilot", "Pilot"),
    "SimWorld": (".simworld", "SimWorld"),
    "sim_reachable": (".simworld", "sim_reachable"),
    "AutoRunner": (".driver", "AutoRunner"),
    "wincap": (".wincap", None),
    "driver": (".driver", None),
    "mapdata": (".mapdata", None),
}

__all__ = ["MapData", "Locator", "MinimapLocator", "CharPlate",
           "NAME_DX", "NAME_DY",
           "NavPipeline", "NavGraph", "jump_feasible", "Overlay",
           "Pilot", "SimWorld", "sim_reachable", "AutoRunner", "wincap"]


def __getattr__(name):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    module = import_module(module_name, __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS) | set(__all__))
