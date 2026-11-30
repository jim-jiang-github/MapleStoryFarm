# -*- coding: utf-8 -*-
"""寻路 / 小地图定位功能的可选加载门面。

寻路这一整块（webui/navdebug.py、webui/maptool.py、nav 包）依赖地图数据
mapdata/<图号>/，而 mapdata/ 不入库：换台机器、新克隆、打包时没带上，都会缺。
以前 server.py 直接 import，缺了就整个服务起不来，连挂机打怪都用不了。

现在统一从这里走：
  - 加载成功 → available=True，行为与以前完全一致；
  - 缺代码 / 缺地图数据 / MAPLE_NAV=0 → available=False，reason 写明原因，
    server.py 拿到的是一组「空实现」：叠图原样返回、人物锚点恒为未就绪、
    /api/navdbg/* 与 /api/maptool/* 统一回「功能不可用」，页面据此隐藏入口。

server.py 只认这个模块的接口，不再直接碰 navdebug / maptool。
"""
from __future__ import annotations

import html
import importlib
import os
import sys
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse

_WEBUI = Path(__file__).resolve().parent
MAP_FILE = "annotations.json"          # navdebug.setup_ready 认的就是这个文件

available = False
reason = ""
navdbg = None                           # webui/navdebug 模块；不可用时为 None
maptool = None                          # webui/maptool 模块；不可用时为 None
REF_SCALE = 1.0


def _import_sibling(name):
    """两种启动方式都兼容：包（webui.server）与顶层模块（python webui/server.py）。"""
    if __package__:
        try:
            return importlib.import_module(f".{name}", __package__)
        except ImportError:
            pass
    if str(_WEBUI) not in sys.path:
        sys.path.insert(0, str(_WEBUI))
    return importlib.import_module(name)


def has_map_data(data_dir):
    """地图数据目录下至少有一张带标注的地图才算有数据。"""
    try:
        return any((d / MAP_FILE).is_file() for d in Path(data_dir).iterdir()
                   if d.is_dir())
    except OSError:
        return False


def _load():
    global available, reason, navdbg, maptool, REF_SCALE
    if os.environ.get("MAPLE_NAV") == "0":
        reason = "已用环境变量 MAPLE_NAV=0 关闭"
        return
    try:
        nd = _import_sibling("navdebug")
        from nav.mapdata import DATA_DIR      # 地图数据目录的单一来源
        if not has_map_data(DATA_DIR):
            reason = f"没有找到地图数据（{DATA_DIR}）"
            return
        mt = _import_sibling("maptool")
        from nav.nameplate import REF_SCALE as ref_scale
    except Exception as e:                                  # noqa: BLE001
        # 不只接 ImportError：数据文件损坏、缺 DLL 等也在 import 期抛，
        # 一样只该关掉寻路，不该拖垮整个服务。原因原样留给日志和页面。
        reason = f"寻路模块加载失败：{type(e).__name__}: {e}"
        return
    navdbg, maptool, REF_SCALE = nd, mt, ref_scale
    available = True


def info():
    return {"available": available, "reason": reason}


def bind(grabber, encode_fn, bring_fn, char_provider, teleport_callback):
    """把 server.py 现成的抓屏 / 编码 / 窗口前置能力注入调试器。"""
    if not available:
        return
    navdbg.dbg.bind(grabber, encode_fn, bring_fn, char_provider=char_provider)
    navdbg.dbg.teleport_callback = teleport_callback


def nameplate():
    """寻路流水线当前的名字牌定位器；功能不可用或还没建图时为 None。"""
    if not available or navdbg.dbg.nav is None:
        return None
    return getattr(navdbg.dbg.nav, "nameplate", None)


def terrain_overlay(frame):
    """主页 /stream 的地形标注；功能不可用时原样返回。"""
    if not available:
        return frame
    return navdbg.nav_terrain_overlay(frame)


def _unavailable_payload():
    return {"ok": False, "available": False,
            "msg": f"寻路 / 小地图定位不可用：{reason}", "reason": reason}


def _fallback_router():
    r = APIRouter()

    # 主页每 5 秒轮询这个接口决定显示哪些入口，所以回 200 + available=false；
    # 其余接口是「要干活」的，回 503 让调用方明确知道没生效。
    @r.get("/api/navdbg/state")
    async def state():
        return JSONResponse(_unavailable_payload())

    @r.api_route("/api/navdbg/{rest:path}", methods=["GET", "POST"])
    @r.api_route("/api/maptool/{rest:path}", methods=["GET", "POST"])
    async def api(rest: str):
        return JSONResponse(_unavailable_payload(), status_code=503)

    @r.get("/navdbg", response_class=HTMLResponse)
    @r.get("/maptool", response_class=HTMLResponse)
    async def page():
        return HTMLResponse(
            "<!doctype html><meta charset='utf-8'><title>寻路不可用</title>"
            "<body style='font:14px/1.7 system-ui;padding:24px;color:#333'>"
            "<h3>寻路 / 小地图定位不可用</h3>"
            f"<p>{html.escape(reason)}</p>"
            "<p>把地图数据放进 <code>mapdata/&lt;图号&gt;/</code> 后重启服务即可启用；"
            "挂机打怪等其它功能不受影响。</p>", status_code=503)

    return r


def routers():
    if available:
        return [navdbg.router, maptool.router]
    return [_fallback_router()]


_load()
