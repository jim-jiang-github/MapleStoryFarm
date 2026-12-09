# -*- coding: utf-8 -*-
"""VM 内直抓游戏画面 -> UDP -> 宿主机接收。

用法：

    # 在虚拟机里（发送端）
    python tools/udp_game_stream.py sender --host 宿主机IP --port 9999

    # 在宿主机（接收端）
    python tools/udp_game_stream.py receiver --port 9999 --preview

    # 在虚拟机里列出可见窗口，确认游戏窗口的准确标题
    MXD_UDP_SteamSender.exe list

如果 VM 里游戏窗口标题不是默认的「冒险岛怀旧服」，用 --title 指定。
"""
from __future__ import annotations

import argparse
import ctypes
import socket
import struct
import sys
import time

import cv2
import numpy as np
import psutil


MAGIC = b"MSF1"
HEADER = struct.Struct("<4sIIII")
MTU_DEFAULT = 1400
DEFAULT_TITLE = "冒险岛怀旧服"
GAME_TITLE_HINTS = ("冒险岛怀旧服", "冒险岛", "MapleStory", "mxdc")


def _auto_broadcast():
    """选第一个非环回 IPv4 所在子网的广播地址，虚拟机里就不用填宿主机 IP 了。"""
    for _name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family != socket.AF_INET:
                continue
            if a.address.startswith("127.") or a.address.startswith("169.254."):
                continue
            mask = a.netmask or "255.255.255.0"
            ipn = struct.unpack(">I", socket.inet_aton(a.address))[0]
            maskn = struct.unpack(">I", socket.inet_aton(mask))[0]
            bcast = socket.inet_ntoa(struct.pack(">I", ipn | (~maskn & 0xFFFFFFFF)))
            return bcast
    return "255.255.255.255"


def _dpi_aware():
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _relax_console_errors():
    """窗口标题里偶尔有当前代码页写不出的字符，别让它中断诊断输出。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


_ENUM_PROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)


def _client_size(hwnd):
    u32 = ctypes.windll.user32
    rc = _RECT()
    if not u32.GetClientRect(hwnd, ctypes.byref(rc)):
        return 0, 0
    return rc.right - rc.left, rc.bottom - rc.top


def _visible_windows():
    """当前会话里所有有标题且可见的顶层窗口。"""
    u32 = ctypes.windll.user32
    windows = []

    def cb(h, _):
        if not u32.IsWindowVisible(h):
            return True
        n = u32.GetWindowTextLengthW(h)
        if not n:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        u32.GetWindowTextW(h, buf, n + 1)
        cls = ctypes.create_unicode_buffer(256)
        u32.GetClassNameW(h, cls, 256)
        w, ht = _client_size(h)
        windows.append((h, buf.value, w, ht, cls.value))
        return True

    u32.EnumWindows(_ENUM_PROC(cb), 0)
    return windows


def _print_windows(limit=30):
    for hwnd, title, w, ht, cls in _visible_windows()[:limit]:
        print(f"  hwnd={hwnd}  {w}x{ht}  class={cls}  title={title}")


def _find_window(title):
    """先精确找标题，再按标题包含关系挑客户区最大的那个可见窗口。"""
    u32 = ctypes.windll.user32
    hwnd = u32.FindWindowW(None, title)
    if hwnd and u32.IsWindowVisible(hwnd):
        return hwnd

    needle = title.strip().casefold()
    hits = [(w * ht, h)
            for h, text, w, ht, _ in _visible_windows()
            if needle and needle in text.casefold()]
    return max(hits)[1] if hits else None


def _window_info(hwnd):
    u32 = ctypes.windll.user32
    n = u32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    u32.GetWindowTextW(hwnd, buf, n + 1)
    w, ht = _client_size(hwnd)
    return buf.value, w, ht


def _auto_find_game(preferred):
    """按常见标题找冒险岛窗口，返回 (hwnd, 匹配到的标题)。"""
    for title in dict.fromkeys((preferred, *GAME_TITLE_HINTS)):
        hwnd = _find_window(title)
        if hwnd:
            return hwnd, title
    return None, preferred


class _BmpInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


def grab_client(hwnd):
    """读游戏窗口客户区。返回 BGR numpy；失败抛异常。"""
    u32 = ctypes.windll.user32
    gdi = ctypes.windll.gdi32

    rc = _RECT()
    if not u32.GetClientRect(hwnd, ctypes.byref(rc)):
        raise RuntimeError("GetClientRect 失败")
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w < 64 or h < 64:
        raise RuntimeError(f"游戏客户区尺寸异常 {w}x{h}")

    hdc = u32.GetDC(hwnd)
    if not hdc:
        raise RuntimeError("GetDC 失败")
    mdc = bmp = old = None
    try:
        mdc = gdi.CreateCompatibleDC(hdc)
        bmp = gdi.CreateCompatibleBitmap(hdc, w, h)
        old = gdi.SelectObject(mdc, bmp)
        if not gdi.BitBlt(mdc, 0, 0, w, h, hdc, 0, 0, 0x00CC0020):
            raise RuntimeError(f"BitBlt 失败（错误码 {ctypes.get_last_error()}）")
        bi = _BmpInfoHeader()
        bi.biSize = ctypes.sizeof(_BmpInfoHeader)
        bi.biWidth = w
        bi.biHeight = -h
        bi.biPlanes = 1
        bi.biBitCount = 32
        bi.biCompression = 0
        buf = (ctypes.c_char * (w * h * 4))()
        if not gdi.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0):
            raise RuntimeError("GetDIBits 失败")
        return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
    finally:
        if old:
            gdi.SelectObject(mdc, old)
        if bmp:
            gdi.DeleteObject(bmp)
        if mdc:
            gdi.DeleteDC(mdc)
        u32.ReleaseDC(hwnd, hdc)


def run_sender(args):
    _dpi_aware()
    if args.title == DEFAULT_TITLE:
        hwnd, matched = _auto_find_game(args.title)
    else:
        hwnd, matched = _find_window(args.title), args.title
    if not hwnd:
        print(f"未找到冒险岛游戏窗口：{args.title}", file=sys.stderr)
        print("当前会话可见的顶层窗口：", file=sys.stderr)
        _print_windows()
        print("发送端必须在游戏所在的 Windows 会话 / 虚拟机内运行；"
              "也可以用 --title 传入上面的准确标题。", file=sys.stderr)
        vm_windows = [text for _, text, _, _, _ in _visible_windows()
                      if "Virtual Machine Connection" in text or "虚拟机连接" in text]
        if vm_windows:
            print("检测到 Hyper-V 虚拟机连接窗口，说明发送端正运行在宿主机上。",
                  file=sys.stderr)
            print("请把 MXD_UDP_SteamSender.exe 和 UDP推流.bat 复制到虚拟机内运行。",
                  file=sys.stderr)
        return 2

    title, w, ht = _window_info(hwnd)
    print(f"已选择窗口：{title}（匹配 {matched}，hwnd={hwnd}，客户区 {w}x{ht}）")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    host = _auto_broadcast() if args.host == "auto" else args.host
    target = (host, args.port)
    if host.rsplit(".", 1)[-1] == "255":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        print(f"广播到 {host}:{args.port}")
    period = 1.0 / max(1.0, args.fps)
    frame_id = 0
    next_t = time.perf_counter()
    print(f"发送到 {args.host}:{args.port}  {args.width}x{args.height} "
          f"q{args.quality}  {args.fps} FPS")

    try:
        while True:
            tick = time.perf_counter()
            img = grab_client(hwnd)
            if img is None:
                time.sleep(0.1)
                continue
            if args.width and args.height and \
                    (img.shape[1] != args.width or img.shape[0] != args.height):
                img = cv2.resize(img, (args.width, args.height),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
            if not ok:
                continue
            payload = buf.tobytes()
            chunks = [payload[i:i + args.mtu]
                      for i in range(0, len(payload), args.mtu)] or [b""]
            for idx, chunk in enumerate(chunks):
                pkt = HEADER.pack(MAGIC, frame_id, idx, len(chunks), len(payload)) + chunk
                sock.sendto(pkt, target)
            frame_id = (frame_id + 1) & 0xFFFFFFFF
            next_t = max(next_t + period, tick + period)
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        return 0
    finally:
        sock.close()


def run_receiver(args):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((args.bind, args.port))
    sock.settimeout(1.0)
    print(f"监听 {args.bind}:{args.port}")

    frame_id = None
    chunk_count = 0
    payload_len = 0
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
            except KeyboardInterrupt:
                break

            if len(data) < HEADER.size or data[:4] != MAGIC:
                continue
            _, fid, idx, total, plen = HEADER.unpack(data[:HEADER.size])
            payload = data[HEADER.size:]
            if fid != frame_id:
                frame_id = fid
                chunk_count = total
                payload_len = plen
                chunks = {}
            if idx >= chunk_count:
                continue
            chunks[idx] = payload
            if len(chunks) != chunk_count:
                continue
            if sum(map(len, chunks.values())) != payload_len:
                continue
            payload = b"".join(chunks[i] for i in range(chunk_count))
            img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                latest = img
                latest_ts = time.time()
                count += 1
            chunks = {}

            now = time.perf_counter()
            if now - t0 >= 1.0:
                fps = count / (now - t0)
                age = (time.time() - latest_ts) * 1000 if latest_ts else -1
                shape = list(latest.shape[:2]) if latest is not None else None
                print(f"fps {fps:5.1f}  frame {shape}  age {age:6.1f}ms")
                count, t0 = 0, now

            if args.preview and latest is not None:
                vis = latest.copy()
                cv2.putText(vis, f"{count} fps", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.imshow("udp", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if args.preview:
            cv2.destroyAllWindows()
        sock.close()
    return 0


def run_list(args):
    _dpi_aware()
    print("可见窗口（hwnd / 客户区尺寸 / 窗口类 / 标题）：")
    _print_windows()
    return 0


def main():
    _relax_console_errors()
    interactive = len(sys.argv) == 1 and sys.stdin.isatty()
    if len(sys.argv) == 1:
        sys.argv.extend(["sender", "--host", "auto"])

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    sender = sub.add_parser("sender", help="VM 内发送端")
    sender.add_argument("--host", default="auto",
                        help="宿主机 IP，或局域网广播地址")
    sender.add_argument("--port", type=int, default=9999)
    sender.add_argument("--title", default=DEFAULT_TITLE)
    sender.add_argument("--width", type=int, default=1366)
    sender.add_argument("--height", type=int, default=768)
    sender.add_argument("--fps", type=float, default=60.0)
    sender.add_argument("--quality", type=int, default=70)
    sender.add_argument("--mtu", type=int, default=MTU_DEFAULT)
    sender.set_defaults(func=run_sender)

    receiver = sub.add_parser("receiver", help="宿主机接收端")
    receiver.add_argument("--bind", default="0.0.0.0")
    receiver.add_argument("--port", type=int, default=9999)
    receiver.add_argument("--preview", action="store_true",
                          help="用 OpenCV 窗口预览")
    receiver.set_defaults(func=run_receiver)

    listing = sub.add_parser("list", help="列出当前系统可见窗口的标题")
    listing.set_defaults(func=run_list)

    args = parser.parse_args()
    try:
        rc = args.func(args)
    except KeyboardInterrupt:
        rc = 130
    if interactive:
        try:
            input("Press Enter to exit...")
        except EOFError:
            pass
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
