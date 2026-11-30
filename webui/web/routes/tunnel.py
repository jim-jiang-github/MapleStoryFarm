# -*- coding: utf-8 -*-
"""内网穿透接口。"""
import shutil
import subprocess
import threading
import time

from fastapi.responses import JSONResponse
from fastapi import APIRouter

from infra import bootstrap
from web import tunnel
import settings

router = APIRouter()


@router.get("/api/tunnel")
async def tunnel_get():
    d = tunnel._tunnel_payload()
    tail = f"?k={d['token']}" if d["token"] else ""
    d["mobile"] = f"{d['url']}/m{tail}" if d["url"] else ""
    d["desktop"] = f"{d['url']}/{tail}" if d["url"] else ""
    return JSONResponse(d)


@router.post("/api/tunnel/start")
async def tunnel_start():
    with tunnel.tunnel_lock:
        if tunnel._tunnel_alive():
            return JSONResponse({"ok": True, "running": True, "tool": tunnel.tunnel_state["tool"]})
        tunnel.tunnel_state["log"].clear()
        tunnel.tunnel_state["url"], tunnel.tunnel_state["err"] = "", ""
        tunnel.tunnel_state["t0"] = time.time()

        cf = tunnel._find_cloudflared()
        if cf:
            tool = "cloudflared"
            cmd = [cf, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{settings.PORT}"]
            pattern = tunnel.TUNNEL_CF_RE
        else:
            npx = shutil.which("npx")
            if not npx:
                msg = ("没找到 cloudflared（tools/bin/cloudflared.exe），也没有 Node/npx 可跑 "
                       "tunnelmole。装上 cloudflared 再点一次。")
                tunnel.tunnel_state["err"] = msg
                return JSONResponse({"error": msg}, status_code=400)
            tool = "tunnelmole"
            cmd = [npx, "-y", "tunnelmole", str(settings.PORT)]
            pattern = tunnel.TUNNEL_TM_RE

        # 口令门只在设了 PREVIEW_TOKEN 环境变量时才开（自己主动要的那种）；
        # 默认不生成：局域网访问（手机连 WiFi 直连）本来就不该被口令拦一道。
        # 隧道地址是随机域名 + 只在点按钮期间存在，公开窗口可控。

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                bufsize=1, encoding="utf-8", errors="replace", creationflags=flags)
        except Exception as e:  # noqa: BLE001
            tunnel.tunnel_state["err"] = f"启动 {tool} 失败：{e}"
            return JSONResponse({"error": tunnel.tunnel_state["err"]}, status_code=500)
        tunnel.tunnel_state["proc"], tunnel.tunnel_state["tool"] = proc, tool
        threading.Thread(target=tunnel._tunnel_reader, args=(proc, pattern),
                         name="tunnel-reader", daemon=True).start()
        bootstrap._log(f"内网穿透启动：{tool} -> localhost:{settings.PORT}")
    return JSONResponse({"ok": True, "running": True, "tool": tool})


@router.post("/api/tunnel/stop")
async def tunnel_stop():
    tunnel._tunnel_stop()
    bootstrap._log("内网穿透已停止")
    return JSONResponse({"ok": True, "running": False})
