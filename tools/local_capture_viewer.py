# -*- coding: utf-8 -*-
"""本地抓屏渲染器：宿主机直接抓 VM 窗口 DC 并渲染，绕开 WebUI/MJPEG/浏览器。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from udp_game_stream import _dpi_aware, _find_window, _print_windows, grab_client


def _find_config():
    roots = [Path.cwd(), Path(sys.executable).parent]
    for root in roots:
        for parent in (root, *root.parents):
            p = parent / "webui" / "captureconf.json"
            if p.exists():
                return p
    return None


def _load_config():
    p = _find_config()
    if not p:
        return {}
    try:
        return json.loads(p.read_text("utf-8"))
    except Exception:
        return {}


def run(args):
    _dpi_aware()
    cfg = _load_config()
    title = args.title or cfg.get("vm_title") or "Clone_1 on JIMJIANGWIN11 - Virtual Machine Connection"
    x = args.x if args.x is not None else int(cfg.get("vm_offset_x", 1))
    y = args.y if args.y is not None else int(cfg.get("vm_offset_y", 67))
    w = args.width
    h = args.height

    hwnd = _find_window(title)
    if not hwnd:
        print(f"未找到虚拟机窗口：{title}", file=sys.stderr)
        _print_windows()
        return 2

    print(f"窗口：{title}  hwnd={hwnd}  区域 {w}x{h}+{x}+{y}")
    print("按 Esc 或 q 退出", flush=True)
    cv2.namedWindow("MXD Local Capture Viewer", cv2.WINDOW_NORMAL)

    frames = 0
    total_ms = 0.0
    t0 = time.perf_counter()
    try:
        while True:
            tick = time.perf_counter()
            full = grab_client(hwnd)
            if full is None:
                time.sleep(0.1)
                continue
            if y + h > full.shape[0] or x + w > full.shape[1]:
                print(f"抓取区域越界：client={full.shape[1]}x{full.shape[0]} offset=({x},{y})",
                      file=sys.stderr)
                return 3
            vis = full[y:y + h, x:x + w].copy()
            elapsed = (time.perf_counter() - tick) * 1000
            cv2.putText(vis, f"{elapsed:.1f} ms", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            cv2.imshow("MXD Local Capture Viewer", vis)
            frames += 1
            total_ms += elapsed
            now = time.perf_counter()
            if now - t0 >= 1.0:
                print(f"本地抓屏 {frames / (now - t0):.1f} fps  capture->render {total_ms / max(frames, 1):.1f} ms",
                      flush=True)
                frames, total_ms, t0 = 0, 0.0, now
            key = cv2.waitKey(1)
            if key in (27, ord("q")):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default="")
    parser.add_argument("--x", type=int)
    parser.add_argument("--y", type=int)
    parser.add_argument("--width", type=int, default=1366)
    parser.add_argument("--height", type=int, default=768)
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
