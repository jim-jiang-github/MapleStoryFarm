# -*- coding: utf-8 -*-
"""服务级配置：监听地址/端口、推流画质。

只放「整个服务一份」的常量；各功能自己的门限放在各自模块里。
"""
import os


PREVIEW_W = 320          # 小方格宽度（px）
STREAM_W = 1024          # 推流分辨率宽度：预览可放大到千px级，1024 仍有清晰余量
DEFAULT_FPS = 30
JPEG_QUALITY = 72
JPEG_STREAM_Q = 85      # 实时流用：比 72 清楚，但按显示尺寸缩放后体积只有原来的 1/3
# 默认监听所有网卡：手机连同一个 WiFi 时直接走局域网地址最顺畅（往返几毫秒）。
# 只想给本机用就 set PREVIEW_HOST=127.0.0.1。
HOST = (os.environ.get("PREVIEW_HOST") or "0.0.0.0").strip() or "0.0.0.0"
PORT = int(os.environ.get("PREVIEW_PORT") or 8765)
