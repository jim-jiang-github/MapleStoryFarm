# -*- coding: utf-8 -*-
"""宿主机本地 UDP 画面查看器。直接收 UDP 帧并本地渲染，不走 WebUI/MJPEG。"""
from __future__ import annotations

import argparse
import ctypes
import socket
import struct
import sys
import time

import cv2
import numpy as np


MAGIC = b"MSF1"
HEADER = struct.Struct("<4sIIII")


def _dpi_aware():
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass


def _relax_console_errors():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


def run(args):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((args.bind, args.port))
    sock.settimeout(1.0)
    print(f"监听 {args.bind}:{args.port}，按 Esc 或 q 退出")

    cv2.namedWindow("MXD UDP Viewer", cv2.WINDOW_NORMAL)

    frame_id = None
    chunks = {}
    latest = None
    latest_ts = 0.0
    count = 0
    t0 = time.perf_counter()

    try:
        while True:
            try:
                data, _addr = sock.recvfrom(65535)
            except socket.timeout:
                continue

            if len(data) < HEADER.size or data[:4] != MAGIC:
                continue
            _, fid, idx, total, plen = HEADER.unpack(data[:HEADER.size])
            payload = data[HEADER.size:]
            if fid != frame_id:
                frame_id = fid
                chunks = {}
            if idx >= total:
                continue
            chunks[idx] = payload
            if len(chunks) != total:
                continue
            if sum(map(len, chunks.values())) != plen:
                continue
            payload = b"".join(chunks[i] for i in range(total))
            img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            chunks = {}
            if img is None:
                continue

            latest = img
            latest_ts = time.time()
            count += 1
            vis = latest.copy()
            cv2.imshow("MXD UDP Viewer", vis)
            key = cv2.waitKey(1)
            if key in (27, ord("q")):
                break

            now = time.perf_counter()
            if now - t0 >= 1.0:
                fps = count / (now - t0)
                age = (time.time() - latest_ts) * 1000 if latest_ts else -1
                text = f"{fps:5.1f} fps  age {age:5.1f}ms"
                print(text, flush=True)
                count, t0 = 0, now
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        sock.close()
    return 0


def main():
    _relax_console_errors()
    _dpi_aware()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9999)
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
