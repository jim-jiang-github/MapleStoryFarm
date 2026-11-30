# -*- coding: utf-8 -*-
"""调试数据导出：一键把「现场」打成 zip，发给别人就能离线复现问题。

包里有什么（都在 zip 里的 README.txt 再写一遍）：
  frames/        连续十几帧原始游戏画面（约 1.2 秒）+ 第一帧的无损 PNG
  annotated.jpg  带全部标注的一帧（页面上看到的样子）
  timeline.json  每一帧对应的识别结果：小地图黄点、名牌、相机、人物框…
  state/         各接口当下的返回：stats / bot / char / bars / mm / navdbg
  config/        配置文件与人物模板
  logs/          service.log 末尾 + 寻路调试器日志
  env.json       代码版本、Python 与依赖版本、系统信息

访问口令（PREVIEW_TOKEN）会从日志里抹掉；截图里有角色名，发出去前自己掂量。
"""
import asyncio
import io
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

import settings
from capture import screen
from infra import bootstrap
from infra import paths as apppaths
from navui import feature as navfeature
from vision import charfinder
from vision import detector
from vision import minimap
from vision import render
from vision import statusbars
from web.routes import bars as r_bars
from web.routes import bot as r_bot
from web.routes import char as r_char
from web.routes import minimap as r_minimap
from web.routes import status as r_status

router = APIRouter()

FRAMES = 12                 # 连续抓几帧
FRAME_GAP = 0.1             # 帧间隔（秒）：12 帧 ≈ 1.2 秒，够看出抖动 / 跳变
LOG_TAIL = 400 * 1024       # service.log 只带末尾这么多字节
CONFIG_FILES = ("botconf.json", "detconf.json", "charconf.json", "bars.json",
                "masks.json", "navdbg.json", "ui.json", "chartpl.png")
PACKAGES = ("numpy", "opencv-python", "fastapi", "uvicorn", "mss", "pywin32",
            "scipy", "ultralytics", "openvino", "pyserial")
ROOT = Path(__file__).resolve().parents[3]


def _plain(obj):
    """把 numpy / Path / deque 之类转成能进 JSON 的东西。"""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)) or hasattr(obj, "popleft"):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 64 else f"<ndarray {obj.shape}>"
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _dump(obj):
    return json.dumps(_plain(obj), ensure_ascii=False, indent=1)


def _nav_dbg():
    return navfeature.navdbg.dbg if navfeature.available else None


def _sample():
    """这一刻各识别线程的结果（不含图像），和抓到的帧一一对应。"""
    with charfinder.char_lock:
        cs = charfinder.char_state
        char = {"box": cs["box"], "score": cs["score"], "ts": cs["ts"],
                "scale": cs["scale"], "misses": cs.get("misses"),
                "guard": cs.get("guard"), "error": cs.get("error")}
    with minimap.mm_lock:
        mm = dict(minimap.mm_state)
    with detector.det_lock:
        det = {"vis": list(detector.det_state["vis"]),
               "lock": detector.det_state["lock"]}
    with statusbars.bar_lock:
        bars = dict(statusbars.bar_state["values"])
    out = {"t": time.time(), "frame_ts": screen.grabber.last_frame_ts,
           "char": char, "mm": mm, "detect": det, "bars": bars}
    dbg = _nav_dbg()
    if dbg is not None:
        with dbg.lock:
            st = dbg._last_st or {}
            out["nav"] = {k: st.get(k) for k in (
                "ok", "ms", "mini", "nameplate", "cam", "view_M", "player_world",
                "player_source", "ground", "air")}
            out["nav"]["feet"] = dbg._last_feet
            out["nav"]["pw_smooth"] = dbg._last_pw
    return out


def _capture():
    frames, timeline = [], []
    for i in range(FRAMES):
        frames.append(screen.grabber.snapshot())
        timeline.append(dict(_sample(), i=i))
        time.sleep(FRAME_GAP)
    return frames, timeline


def _annotated(frame):
    out = render.overlay_char(frame.copy())
    out = statusbars.bars_overlay_frame(out)
    return navfeature.terrain_overlay(out)


def _git_head():
    try:
        r = subprocess.run(["git", "log", "-1", "--format=%H %cI %s"], cwd=str(ROOT),
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001  打包后的 exe 里没有 git
        return None


def _env():
    from importlib import metadata
    pkgs = {}
    for name in PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    try:
        import ctypes
        admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        admin = None
    return {"exported_at": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git_head(),
            "frozen": bool(getattr(sys, "frozen", False)),
            "python": sys.version, "platform": platform.platform(),
            "admin": admin, "packages": pkgs, "argv": sys.argv,
            "port": settings.PORT, "data_dir": str(apppaths.DATA_DIR),
            "window_found": screen.grabber.window_found,
            "client_size": list(screen.grabber.client_size),
            "capture_mode": screen.grabber.mode, "capture_error": screen.grabber.error,
            "nav": navfeature.info()}


def _scrub(text):
    return text.replace(settings.PREVIEW_TOKEN, "<token>") if settings.PREVIEW_TOKEN else text


def _log_tail():
    try:
        with open(bootstrap.LOG_FILE, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - LOG_TAIL))
            return _scrub(f.read().decode("utf-8", "replace"))
    except OSError as e:
        return f"(读不到 {bootstrap.LOG_FILE}: {e})"


def _jpg(frame, quality=92):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


async def _body(handler):
    try:
        resp = await handler()
        return json.loads(resp.body)
    except Exception as e:  # noqa: BLE001  单项失败不该让整个导出失败
        return {"export_error": f"{type(e).__name__}: {e}"}


def _build(frames, timeline, states):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", __doc__.strip() + "\n")
        z.writestr("env.json", _dump(_env()))
        z.writestr("timeline.json", _dump(timeline))
        for i, fr in enumerate(frames):
            z.writestr(f"frames/{i:02d}.jpg", _jpg(fr), zipfile.ZIP_STORED)
        if frames:
            ok, png = cv2.imencode(".png", frames[0])
            if ok:
                z.writestr("frames/00.png", png.tobytes(), zipfile.ZIP_STORED)
            try:
                z.writestr("annotated.jpg", _jpg(_annotated(frames[-1])),
                           zipfile.ZIP_STORED)
            except Exception as e:  # noqa: BLE001
                z.writestr("annotated.error.txt", f"{type(e).__name__}: {e}")
        for name, data in states.items():
            z.writestr(f"state/{name}.json", _dump(data))
        for name in CONFIG_FILES:
            p = apppaths.DATA_DIR / name
            if p.is_file():
                z.write(p, f"config/{name}")
        z.writestr("logs/service.log", _log_tail())
        dbg = _nav_dbg()
        if dbg is not None:
            z.writestr("logs/navdbg.log", _scrub("\n".join(str(x) for x in list(dbg.log))))
    return buf.getvalue()


@router.get("/api/debug/export")
async def debug_export():
    """打包当前现场（画面 + 识别结果 + 配置 + 日志）成 zip 下载。"""
    try:
        frames, timeline = await asyncio.to_thread(_capture)
        states = {"stats": await _body(r_status.stats), "bot": await _body(r_bot.bot_get),
                  "char": await _body(r_char.char_status),
                  "bars": await _body(r_bars.bars_get),
                  "mm": await _body(r_minimap.mm_get)}
        dbg = _nav_dbg()
        if dbg is not None:
            try:
                states["navdbg"] = dbg.state()
            except Exception as e:  # noqa: BLE001
                states["navdbg"] = {"export_error": f"{type(e).__name__}: {e}"}
        data = await asyncio.to_thread(_build, frames, timeline, states)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "msg": f"导出失败：{type(e).__name__}: {e}"},
                            status_code=500)
    name = time.strftime("msfarm-debug-%Y%m%d-%H%M%S.zip")
    return Response(content=data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "no-store"})
