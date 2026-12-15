# -*- coding: utf-8 -*-
"""把 YOLO 权重的原始输出实时画到画面上。

流程只有抓帧、predict、画框/掩码三步，模型这一帧给出什么就上屏什么。

用法（在项目根目录执行）：
    python tools/raw_yolo_preview.py
    python tools/raw_yolo_preview.py --weights models/monster_detector/amd_nvidia_gpu/best.pt --conf 0.25 --imgsz 736
    python tools/raw_yolo_preview.py --source frame.png --once --out raw.jpg

默认抓调试模式的 mdxs 模拟器窗口，默认权重是测谎的 detect 模型。
Esc / q 退出预览。
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import win32gui

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webui"))

from capture import screen, window  # noqa: E402


DEFAULT_WEIGHTS = (ROOT / "models" / "lie_detector" / "amd_nvidia_gpu"
                   / "best.pt")
WINDOW_TITLE = "raw YOLO | Esc/q quit"
PALETTE = (
    (60, 220, 60), (60, 140, 255), (255, 180, 40),
    (220, 80, 220), (40, 220, 220), (255, 100, 100),
    (160, 160, 255), (180, 255, 120),
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_window(title=""):
    """优先找 mdxs 模拟器；给 --title 时按关键字找任意可见窗口。"""
    key = title.strip().casefold()
    if key:
        hits = []

        def visit(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                text = win32gui.GetWindowText(hwnd)
                if key in text.casefold():
                    hits.append((hwnd, text))

        win32gui.EnumWindows(visit, None)
        if not hits:
            return None
        return hits[0][0]

    hwnd = window.find_debug_window()
    if hwnd:
        return hwnd

    # 模拟器进程没写 PID 文件时（单独启动 exe / 服务没开），按 Tk 窗口兜底。
    hits = []

    def visit(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        if win32gui.GetClassName(hwnd) != "TkTopLevel":
            return
        l, t, r, b = win32gui.GetClientRect(hwnd)
        if r - l >= 200 and b - t >= 150:
            hits.append(((r - l) * (b - t), hwnd))

    win32gui.EnumWindows(visit, None)
    if not hits:
        return None
    return max(hits)[1]


def window_frames(hwnd, timeout=0.0):
    last_error = ""
    start = time.monotonic()
    while True:
        try:
            frame = screen.grab_window(hwnd)
            if frame is not None and int(frame[::8, ::8].max()) >= 8:
                last_error = ""
                yield frame
                continue
            msg = "窗口画面为空"
        except Exception as exc:  # noqa: BLE001  窗口最小化/重建时重试
            msg = f"{type(exc).__name__}: {exc}"
        if msg != last_error:
            print(f"[抓屏] {msg}", flush=True)
            last_error = msg
        if timeout and time.monotonic() - start >= timeout:
            raise TimeoutError(msg)
        time.sleep(0.2)


def image_frames(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("cv2.imread 返回空图")

    def frames():
        while True:
            yield frame

    return frames()


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cv2.VideoCapture 打不开")

    def frames():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                yield frame
        finally:
            cap.release()

    return frames()


def draw_detections(frame, result):
    """逐条画模型输出：分割轮廓 + 检测框/类别/置信度，不做任何筛选。"""
    vis = frame.copy()
    h, w = vis.shape[:2]
    masks = getattr(result, "masks", None)
    if masks is not None and len(masks):
        for polygon in masks.xyn:
            pts = np.asarray([[p[0] * w, p[1] * h] for p in polygon], np.int32)
            if len(pts) >= 3:
                cv2.polylines(vis, [pts.reshape(-1, 1, 2)], True,
                              (0, 230, 230), 2, cv2.LINE_AA)

    boxes = getattr(result, "boxes", None)
    if boxes is None or not len(boxes):
        return vis, 0
    names = getattr(result, "names", {}) or {}
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        color = PALETTE[cls % len(PALETTE)]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2, cv2.LINE_AA)
        label = f"{names.get(cls, cls)} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, int(y1) - 5)
        cv2.rectangle(vis, (int(x1), ty - th - 4),
                      (int(x1) + tw + 6, ty + 3), (20, 20, 20), -1)
        cv2.putText(vis, label, (int(x1) + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return vis, len(boxes)


def infer(model, frame, args):
    result = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                           device=args.device, verbose=False)[0]
    return draw_detections(frame, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                    help="YOLO .pt 权重，默认 models/lie_detector/amd_nvidia_gpu/best.pt")
    ap.add_argument("--source", default="window",
                    help="window（默认，抓 mdxs 模拟器）或图片/视频路径")
    ap.add_argument("--title", default="",
                    help="按标题关键字抓其它窗口，例如 --title mdxs")
    ap.add_argument("--conf", type=float, default=0.05,
                    help="传给 predict 的置信度门限，默认 0.05")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fps", type=float, default=0.0, help="预览节流，0=不限")
    ap.add_argument("--once", action="store_true", help="只识别一帧并保存，不开预览窗")
    ap.add_argument("--out", default="raw_yolo_preview.jpg", help="--once 的输出文件")
    args = ap.parse_args()

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001  老系统退回系统级 DPI 感知
        ctypes.windll.user32.SetProcessDPIAware()

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"权重文件不存在：{weights}", flush=True)
        return 2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    print(f"[权重] {weights}  task={model.task}  names={model.names}", flush=True)
    print(f"[推理] conf={args.conf} imgsz={args.imgsz} device={args.device} "
          f"（只画模型原始输出）", flush=True)

    if args.source == "window":
        hwnd = find_window(args.title)
        if not hwnd:
            print("没有找到 mdxs 模拟器窗口；用 --title 指定窗口标题关键字", flush=True)
            return 2
        print(f"[窗口] hwnd={hwnd:#x} {win32gui.GetWindowText(hwnd)!r}", flush=True)
        frames = window_frames(hwnd, timeout=5.0 if args.once else 0.0)
    else:
        source = Path(args.source)
        if not source.is_file():
            print(f"画面来源不存在：{source}", flush=True)
            return 2
        if source.suffix.casefold() in IMAGE_SUFFIXES:
            factory = image_frames
        else:
            factory = video_frames
        try:
            frames = factory(source)
        except ValueError as exc:
            print(f"画面打不开：{source}（{exc}）", flush=True)
            return 2
        print(f"[来源] {source}", flush=True)

    if args.once:
        try:
            frame = next(frames)
        except TimeoutError as exc:
            print(f"抓不到窗口画面：{exc}", flush=True)
            return 2
        vis, count = infer(model, frame, args)
        if not cv2.imwrite(args.out, vis):
            print(f"保存失败：{args.out}", flush=True)
            return 2
        print(f"[完成] {count} 个检测 -> {args.out}", flush=True)
        return 0

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    period = 1.0 / args.fps if args.fps > 0 else 0.0
    nxt = time.perf_counter()
    frames_done = 0
    t0 = time.perf_counter()
    try:
        while True:
            vis, count = infer(model, next(frames), args)
            h, w = vis.shape[:2]
            cv2.putText(vis, f"raw YOLO  {count} det  {w}x{h}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_TITLE, vis)
            frames_done += 1
            now = time.perf_counter()
            if now - t0 >= 1.0:
                print(f"[预览] {frames_done / (now - t0):.1f} fps  "
                      f"推理+绘制 {(now - t0) / frames_done * 1000:.0f} ms  "
                      f"当前 {count} 个检测", flush=True)
                frames_done, t0 = 0, now
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if period:
                nxt += period
                delay = nxt - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    nxt = time.perf_counter()
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
