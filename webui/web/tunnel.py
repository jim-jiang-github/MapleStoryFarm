# -*- coding: utf-8 -*-
"""一键内网穿透：看管 cloudflared / tunnelmole 子进程。"""
import atexit
import collections
import os
import re
import shutil
import threading
import time
from pathlib import Path

from infra import bootstrap
from infra import paths as apppaths
import settings


# ---------- 一键内网穿透（面板上的「外网」按钮） ----------
# 和 tools/tunnel.py 同一套判断：优先 cloudflared（MJPEG 长连接能真跑起来），
# 没有才退回 tunnelmole。区别是这里由服务器自己看管子进程，面板点一下就起，
# 不用再开一个黑窗口、也不用记端口。
TUNNEL_CF_RE = re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com")
TUNNEL_TM_RE = re.compile(r"https://[A-Za-z0-9._-]+\.tunnelmole\.(?:net|io)")

tunnel_state = {
    "proc": None,       # 隧道子进程（cloudflared / npx tunnelmole）
    "url": "",          # 解析出来的公网地址（https://xxx.trycloudflare.com）
    "tool": "",         # 这次用的是哪个工具
    "err": "",          # 起不来 / 半路退出的原因
    "log": collections.deque(maxlen=40),
    "t0": 0.0,          # 启动时刻：面板拿它显示「正在建立…」
}
tunnel_lock = threading.Lock()


def _find_cloudflared():
    """找 cloudflared：环境变量 → 内置 tools/bin → PATH。"""
    env = (os.environ.get("CLOUDFLARED") or "").strip()
    if env and Path(env).exists():
        return env
    # 源码运行：项目根/tools/bin；打包后：_MEIPASS/tools/bin（build_exe.py 带进来）
    p = apppaths.RES_DIR.parent / "tools" / "bin" / "cloudflared.exe"
    if p.exists() and p.stat().st_size > 10 * 1024 * 1024:   # 残缺文件不算
        return str(p)
    return shutil.which("cloudflared")


def _tunnel_alive():
    p = tunnel_state["proc"]
    return bool(p and p.poll() is None)


def _tunnel_reader(proc, pattern):
    """读子进程输出：一边攒日志，一边抓第一条公网地址。"""
    try:
        for line in proc.stdout:
            tunnel_state["log"].append(line.rstrip())
            if not tunnel_state["url"]:
                m = pattern.search(line)
                if m:
                    tunnel_state["url"] = m.group(0)
                    bootstrap._log(f"外网地址 {m.group(0)}")
    except Exception:  # noqa: BLE001  进程被强杀时读管道会抛，无所谓
        pass


def _tunnel_stop(reason=""):
    with tunnel_lock:
        proc = tunnel_state["proc"]
        tunnel_state["proc"] = None
        tunnel_state["url"] = ""
        tunnel_state["t0"] = 0.0
        if reason:
            tunnel_state["err"] = reason
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            pass


atexit.register(_tunnel_stop)   # 服务退出时别留个孤儿隧道


def _tunnel_payload():
    with tunnel_lock:
        alive = _tunnel_alive()
        url = tunnel_state["url"]
        # 进程已经退了但没解析出网址：把最后一行输出当提示（多半是网络/端口问题）
        hint = ""
        if not alive and not url and tunnel_state["log"]:
            hint = tunnel_state["log"][-1]
        return {"running": alive, "url": url, "tool": tunnel_state["tool"],
                "err": tunnel_state["err"], "hint": hint, "token": settings.PREVIEW_TOKEN,
                "elapsed": round(time.time() - tunnel_state["t0"], 1) if tunnel_state["t0"] else 0,
                "log": list(tunnel_state["log"])[-8:]}
