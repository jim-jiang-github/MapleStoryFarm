# -*- coding: utf-8 -*-
"""服务级配置：监听地址/端口、推流画质、访问口令。

只放「整个服务一份」的常量；各功能自己的门限放在各自模块里。
"""
import os


PREVIEW_W = 320          # 小方格宽度（px）
STREAM_W = 1024          # 推流分辨率宽度：预览可放大到千px级，1024 仍有清晰余量
DEFAULT_FPS = 30
JPEG_QUALITY = 72
JPEG_STREAM_Q = 85      # 实时流用：比 72 清楚，但按显示尺寸缩放后体积只有原来的 1/3
# 默认监听所有网卡：手机连同一个 WiFi 时直接走局域网地址最顺畅（往返几毫秒，
# 对比免费穿透的 1 秒往返是降维打击）。只想给本机用就 set PREVIEW_HOST=127.0.0.1。
HOST = (os.environ.get("PREVIEW_HOST") or "0.0.0.0").strip() or "0.0.0.0"
PORT = int(os.environ.get("PREVIEW_PORT") or 8765)


# 外网访问时的口令门（可选）：设了环境变量 PREVIEW_TOKEN 才生效。本机和局域网
# （手机/平板连家里 WiFi 直连）永远免口令——口令只拦「绕过路由器直接从公网进来」
# 的访问（比如有人在路由器上做了端口转发）。隧道流量不在这层管：cloudflared 是
# 从 127.0.0.1 转发进来的，天然放行。
PREVIEW_TOKEN = (os.environ.get("PREVIEW_TOKEN") or "").strip()
