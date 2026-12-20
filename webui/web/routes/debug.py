# -*- coding: utf-8 -*-
"""调试数据导出：一键把「现场」打成 zip，发给别人就能离线复现问题。

包里有什么（都在 zip 里的 README.txt 再写一遍）：
  frames/        10 秒内抽取的 12 帧原始游戏画面 + 第一帧的无损 PNG
  annotated.jpg  带全部标注的一帧（页面上看到的样子）
  timeline.json  约每 0.1 秒记录小地图黄点、名牌、相机、人物坐标等
  state/         各接口当下的返回：stats / bot / char / bars / mm / navdbg
  config/        配置文件与人物模板
  mapdata/       当前地图的标注、小地图、掩码和全景图（如存在，来自 mapdata/navdata）
  mapdata.json   地图文件导出结果、缺失和错误
  logs/          service.log / lie.log 末尾 + 寻路调试器日志
  env.json       代码版本、Python 与依赖版本、系统信息

截图里有角色名，发出去前自己掂量。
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
from runtime import botrun
from runtime import lie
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

FRAMES = 12
SAMPLE_GAP = 0.1
RECORD_SECONDS = 10
LOG_TAIL = 400 * 1024  # service.log 只带末尾这么多字节
CONFIG_FILES = (
    "botconf.json",
    "detconf.json",
    "charconf.json",
    "bars.json",
    "masks.json",
    "navdbg.json",
    "ui.json",
    "chartpl.png",
)
PACKAGES = (
    "numpy",
    "opencv-python",
    "fastapi",
    "uvicorn",
    "mss",
    "pywin32",
    "windows-capture",
    "scipy",
    "ultralytics",
    "openvino",
    "pyserial",
)
ROOT = Path(__file__).resolve().parents[3]
MAP_FILES = (
    "annotations.json",
    "fullmap.png",
    "fullmap_nobg.png",
    "minimap.png",
    "minimap_mask.png",
    "valid_mask.png",
)
MAP_LIMIT = 64 * 1024 * 1024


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
    """这一刻各识别线程的最新结果；不同线程的结果不保证同步。"""
    with charfinder.char_lock:
        cs = charfinder.char_state
        char = {
            "box": cs["box"],
            "score": cs["score"],
            "ts": cs["ts"],
            "scale": cs["scale"],
            "misses": cs.get("misses"),
            "guard": cs.get("guard"),
            "error": cs.get("error"),
        }
    with minimap.mm_lock:
        mm = dict(minimap.mm_state)
    with detector.det_lock:
        det = {
            "vis": list(detector.det_state["vis"]),
            "raw": list(detector.det_state.get("raw") or []),
            "species": dict(detector.det_state.get("species") or {}),
            "lock": detector.det_state["lock"],
        }
    with statusbars.bar_lock:
        bars = dict(statusbars.bar_state["values"])
    cfg, bot_status = botrun.game_bot.snapshot()
    out = {
        "t": time.time(),
        "frame_ts": screen.grabber.last_frame_ts,
        "char": char,
        "mm": mm,
        "detect": det,
        "bars": bars,
        "bot": {
            "on": bool(cfg.get("on")),
            "status": bot_status,
            "diag": botrun.game_bot.diag_snapshot(),
        },
    }
    dbg = _nav_dbg()
    if dbg is not None:
        with dbg.lock:
            st = dbg._last_st or {}
            out["nav"] = {
                k: st.get(k)
                for k in (
                    "ok",
                    "ms",
                    "mini",
                    "nameplate",
                    "cam",
                    "view_M",
                    "player_world",
                    "player_source",
                    "localization",
                    "ground",
                    "air",
                )
            }
            out["nav"]["feet"] = dbg._last_feet
            out["nav"]["pw_smooth"] = dbg._last_pw
            out["nav"]["map_id"] = dbg.map_id if dbg.nav is not None else None
    return out


def _capture():
    frames, timeline = [], []
    samples = round(RECORD_SECONDS / SAMPLE_GAP)
    frame_indices = {round(i * samples / (FRAMES - 1)) for i in range(FRAMES)}
    start = time.monotonic()
    for i in range(samples + 1):
        delay = start + i * SAMPLE_GAP - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        frame_name = None
        if i in frame_indices:
            frame_name = f"frames/{len(frames):02d}.jpg"
            frames.append(screen.grabber.snapshot())
        sample = _plain(_sample())
        sample.update(i=i, elapsed=round(time.monotonic() - start, 3), frame=frame_name)
        timeline.append(sample)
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


def _log_tail():
    try:
        with open(bootstrap.LOG_FILE, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - LOG_TAIL))
            return f.read().decode("utf-8", "replace")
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


def _export_map(z):
    result = {
        "source": None,
        "map_id": None,
        "included": [],
        "missing": [],
        "errors": {},
    }
    dbg = _nav_dbg()
    directory = None
    if dbg is not None:
        with dbg.lock:
            if dbg.nav is not None:
                directory = Path(dbg.nav.md.dir)
                result["map_id"] = str(dbg.map_id)
                result["source"] = "active"
            else:
                result["map_id"] = str(dbg.cfg.get("map_id") or "")
                result["source"] = "selected"
    else:
        try:
            cfg = json.loads(
                (apppaths.DATA_DIR / "navdbg.json").read_text(encoding="utf-8")
            )
            result["map_id"] = str(cfg.get("map_id") or "")
            result["source"] = "saved"
        except FileNotFoundError:
            result["errors"]["map"] = "没有已选地图"
        except (OSError, ValueError, AttributeError) as e:
            result["errors"]["map"] = f"读取地图配置失败：{type(e).__name__}"

    mid = result["map_id"]
    if not mid:
        result["errors"].setdefault("map", "没有已选地图")
    elif not mid.isascii() or not mid.isdecimal():
        result["errors"]["map"] = "地图 ID 不是数字"
    else:
        roots = [Path(apppaths.mapdata_dir())]
        nav_root = Path(apppaths.navdata_dir())
        if nav_root.resolve() not in {item.resolve() for item in roots}:
            roots.append(nav_root)
        if directory is None:
            candidates = [
                name
                for name in dict.fromkeys((mid, mid.zfill(9), mid.lstrip("0") or "0"))
            ]
            for name in candidates:
                directory = next(
                    (root / name for root in roots
                     if (root / name / "annotations.json").is_file()), None)
                if directory is not None:
                    break
            if directory is None:
                directory = next(
                    (root / name for root in roots for name in candidates
                     if (root / name).is_dir()), None)
        if directory is None:
            result["errors"]["map"] = "找不到地图目录"
        else:
            try:
                allowed = {root.resolve() for root in roots}
                names = dict.fromkeys((directory.name, *(
                    mid, mid.zfill(9), mid.lstrip("0") or "0")))
                map_dirs = []
                for candidate in (directory, *(
                        root / name for root in roots for name in names)):
                    if not candidate.is_dir() or candidate.is_symlink():
                        continue
                    resolved = candidate.resolve(strict=True)
                    if resolved.parent not in allowed:
                        continue
                    if not any(item.resolve() == resolved for item in map_dirs):
                        map_dirs.append(candidate)
                if directory.resolve() not in {item.resolve() for item in map_dirs}:
                    raise ValueError("地图目录不在 mapdata/navdata 内")
                total = 0
                result["directory"] = directory.name
                for name in MAP_FILES:
                    try:
                        p = next((item / name for item in map_dirs
                                  if (item / name).is_file()), None)
                        if p is None:
                            raise FileNotFoundError(name)
                        if (p.is_symlink()
                                or p.resolve().parent not in {
                                    item.resolve() for item in map_dirs}):
                            raise ValueError("文件不在地图目录内")
                        with p.open("rb") as f:
                            data = f.read(MAP_LIMIT - total + 1)
                        if len(data) > MAP_LIMIT - total:
                            raise ValueError("地图文件总大小超过 64 MiB")
                        z.writestr(
                            f"mapdata/{directory.name}/{name}",
                            data,
                            zipfile.ZIP_STORED
                            if name.endswith(".png")
                            else zipfile.ZIP_DEFLATED,
                        )
                        total += len(data)
                        result["included"].append(name)
                    except FileNotFoundError:
                        result["missing"].append(name)
                    except (OSError, ValueError) as e:
                        result["errors"][name] = f"{type(e).__name__}: {e}"
            except (OSError, ValueError) as e:
                result["errors"]["map"] = f"{type(e).__name__}: {e}"
    z.writestr("mapdata.json", _dump(result))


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
        _export_map(z)
        for name in CONFIG_FILES:
            p = apppaths.global_data_file(name) if name == "bars.json" else apppaths.DATA_DIR / name
            if p.is_file():
                z.write(p, f"config/{name}")
        z.writestr("logs/service.log", _log_tail())
        try:
            lie_log = Path(lie.LOG_FILE)
            if lie_log.is_file():
                with lie_log.open("rb") as f:
                    z.writestr("logs/lie.log", f.read()[-LOG_TAIL:])
        except OSError:
            pass
        dbg = _nav_dbg()
        if dbg is not None:
            z.writestr("logs/navdbg.log", "\n".join(str(x) for x in list(dbg.log)))
    return buf.getvalue()


@router.get("/api/debug/export")
async def debug_export():
    """打包当前现场（画面 + 识别结果 + 配置 + 日志）成 zip 下载。"""
    cfg, _ = botrun.game_bot.snapshot()
    inp = botrun.game_bot.input_info()
    keep_running = (bool(cfg.get("on"))
                    and inp.get("route") == "hid")
    if keep_running:
        botrun.game_bot.set_export_capture(True)
    try:
        frames, timeline = await asyncio.to_thread(_capture)
        states = {"stats": await _body(r_status.stats), "bot": await _body(r_bot.bot_get),
                  "char": await _body(r_char.char_status),
                  "bars": await _body(r_bars.bars_get),
                  "mm": await _body(r_minimap.mm_get)}
        states["export"] = {
            "keep_bot_running": keep_running,
            "input": inp,
            "note": ("硬件出口：导出期间挂机继续运行"
                     if keep_running else
                     "软件注入或挂机关闭：导出期间保持原状态，继续发键会打进 WebUI"),
        }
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
    finally:
        if keep_running:
            botrun.game_bot.set_export_capture(False)
    name = time.strftime("msfarm-debug-%Y%m%d-%H%M%S.zip")
    return Response(content=data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "no-store"})
