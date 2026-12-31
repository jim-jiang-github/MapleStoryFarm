# -*- coding: utf-8 -*-
"""完整寻路 / 大地图匹配功能的可选加载门面。

寻路这一整块（navui/debugger.py、navui/maptool.py、nav 包）依赖完整寻路资源
navdata/<图号>/，旧版 mapdata/<图号>/ 仍可读取。mapdata/ 和 navdata/ 都不入库：
换台机器、新克隆、打包时没带上，都会缺。
以前 server.py 直接 import，缺了就整个服务起不来，连挂机打怪都用不了。

现在统一从这里走：
  - 加载成功 → available=True，行为与以前完全一致；
  - 缺代码 / 缺地图数据 / TIMESAVER_NAV=0 → available=False，reason 写明原因，
    server.py 拿到的是一组「空实现」：叠图原样返回、人物锚点恒为未就绪、
    /api/navdbg/* 与 /api/maptool/* 统一回「功能不可用」，页面据此隐藏入口。
    基础小地图不经过这里，独立由 vision.minimap 和 /api/mm/* 提供。

server.py 只认这个模块的接口，不直接碰 debugger / maptool。
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse

MAP_FILE = "annotations.json"          # navdebug.setup_ready 认的就是这个文件

available = False
reason = ""
navdbg = None                           # navui.debugger 模块；不可用时为 None
maptool = None                          # navui.maptool 模块；不可用时为 None
REF_SCALE = 1.0
REF_TPL_H = 18
NAME_DX = 0.0
NAME_DY = -75.0


def has_map_data(data_dir):
    """地图数据目录下至少有一张带标注的地图才算有数据。"""
    try:
        for directory in Path(data_dir).iterdir():
            if not directory.is_dir():
                continue
            try:
                annotations = json.loads(
                    (directory / MAP_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if (isinstance(annotations, dict)
                    and isinstance(annotations.get("fullmap"), dict)
                    and isinstance(annotations.get("footholds"), list)
                    and annotations["footholds"]
                    and ((directory / "fullmap.png").is_file()
                         or (directory / "fullmap_nobg.png").is_file())):
                return True
    except OSError:
        return False
    return False


def _load():
    global available, reason, navdbg, maptool, REF_SCALE, REF_TPL_H, NAME_DX, NAME_DY
    if os.environ.get("TIMESAVER_NAV") == "0":
        reason = "已用环境变量 TIMESAVER_NAV=0 关闭"
        return
    try:
        from navui import debugger as nd
        from nav.minidata import navigation_root
        data_dir = navigation_root()
        if not has_map_data(data_dir):
            reason = f"没有找到寻路地图数据（{data_dir}）"
            return
        from navui import maptool as mt
        from nav.nameplate import REF_SCALE as ref_scale
        from nav.nameplate import REF_TPL_H as ref_tpl_h
        from nav.nameplate import NAME_DX as name_dx
        from nav.nameplate import NAME_DY as name_dy
    except Exception as e:                                  # noqa: BLE001
        # 不只接 ImportError：数据文件损坏、缺 DLL 等也在 import 期抛，
        # 一样只该关掉寻路，不该拖垮整个服务。原因原样留给日志和页面。
        reason = f"寻路模块加载失败：{type(e).__name__}: {e}"
        return
    navdbg, maptool = nd, mt
    REF_SCALE, REF_TPL_H, NAME_DX, NAME_DY = ref_scale, ref_tpl_h, name_dx, name_dy
    available = True


def info():
    return {"available": available, "reason": reason}


def bind(grabber, encode_fn, bring_fn, char_provider, teleport_callback):
    """把 server.py 现成的抓屏 / 编码 / 窗口前置能力注入调试器。"""
    if not available:
        return
    navdbg.dbg.bind(grabber, encode_fn, bring_fn, char_provider=char_provider)
    navdbg.dbg.teleport_callback = teleport_callback


def preload():
    """服务装配阶段就建好定位器/导航图，不等用户打开寻路界面。"""
    if not available:
        return False
    try:
        return bool(navdbg.dbg.ensure())
    except Exception as e:                                  # noqa: BLE001
        reason = f"寻路预加载失败：{type(e).__name__}: {e}"
        return False


def stop_for_profile_switch():
    if available:
        navdbg.dbg.force_stop_for_profile_switch()


def shutdown():
    if available:
        navdbg.dbg.shutdown()


def reload_profile():
    if available:
        from infra import paths

        cfg_file = paths.DATA_DIR / "navdbg.json"
        navdbg.reload_profile(cfg_file)
        maptool.reload_profile(cfg_file)
        preload()


def sync_hud_box(box, frame_size=None, map_id=None):
    """基础小地图刷新后，通知可选的导航运行时同步新框。"""
    if not available:
        return False, "完整寻路不可用"
    return navdbg.dbg.sync_hud_box(box, frame_size, map_id=map_id)


def clear_hud_box():
    """基础小地图因黑屏或删除框选而清空时，同步清掉导航运行时状态。"""
    if not available:
        return False, "完整寻路不可用"
    return navdbg.dbg.clear_hud_box()


def nameplate():
    """当前寻路流水线使用的名牌校准偏移；没有全局模板定位器。"""
    if not available or navdbg.dbg.nav is None:
        return None
    nav = navdbg.dbg.nav
    return SimpleNamespace(
        name_dx=float(getattr(nav, "name_dx", NAME_DX)),
        name_dy=float(getattr(nav, "name_dy", NAME_DY)),
    )


def terrain_overlay(frame):
    """主页 /stream 的地形标注；功能不可用时原样返回。"""
    if not available:
        return frame
    return navdbg.nav_terrain_overlay(frame)


def _unavailable_payload():
    return {"ok": False, "available": False,
            "msg": f"完整寻路 / 大地图匹配不可用：{reason}", "reason": reason}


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
            "<h3>完整寻路 / 大地图匹配不可用</h3>"
            f"<p>{html.escape(reason)}</p>"
            "<p>把寻路资源包放进 <code>navdata/&lt;图号&gt;/</code> 后重启服务即可启用；"
            "基础小地图、挂机打怪等功能不受影响。</p>", status_code=503)

    return r


def routers():
    if available:
        return [navdbg.router, maptool.router]
    return [_fallback_router()]


_load()
