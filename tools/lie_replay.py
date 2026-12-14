# -*- coding: utf-8 -*-
"""测谎取证回放器：按 frames.jsonl 把 frame-*.jpg 当视频播放。

用法：
    python tools/lie_replay.py                 # 自动选最新一局
    python tools/lie_replay.py <session目录>   # 指定一局
    python tools/lie_replay.py 20261209-164209-534
    python tools/lie_replay.py <目录> --info   # 只看元数据，不开窗口

回放节奏：
    默认按每帧保存的 t 时间戳（真实时间间隔）；
    --fps N 固定 N FPS；
    --use-frame-fps 按每帧 meta 里的 fps 字段。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
from infra import paths as apppaths  # noqa: E402


WINDOW = "MXD Lie Replay"
FONT = cv2.FONT_HERSHEY_SIMPLEX
TRACK_HELP = "T / button: replay YoloTracker on saved detections"


def _tracker_source():
    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(
            Path(sys._MEIPASS) / "webui" / "runtime" / "lie_track_core.py"  # type: ignore[attr-defined]
        )
        candidates.append(
            Path(sys.executable).resolve().parent / "webui" / "runtime" / "lie_track_core.py"
        )
    candidates.append(
        Path(__file__).resolve().parent.parent / "webui" / "runtime" / "lie_track_core.py"
    )
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (start, *start.parents):
            candidates.append(parent / "webui" / "runtime" / "lie_track_core.py")
    for p in candidates:
        if p.is_file():
            return p
    return None


def _run_saved_tracker(rows, session):
    """用 frames.jsonl 里保存的 dets 重跑 YoloTracker，不推理、不控鼠标。"""
    src = _tracker_source()
    if src is None:
        return None, None, "找不到 track_core.py"
    spec = importlib.util.spec_from_file_location("lie_track_core_replay", str(src))
    if spec is None or spec.loader is None:
        return None, None, "无法加载 track_core.py"
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    default_fps = float(session.get("track_fps") or core.TRACK_FPS)
    tracker = core.YoloTracker(fps=default_fps)
    positions, states = [], []
    for meta, _ in rows:
        try:
            fps = float(meta.get("infer_fps") or meta.get("fps") or default_fps)
        except (TypeError, ValueError):
            fps = default_fps
        tracker.set_fps(fps)
        dets = []
        for d in meta.get("dets") or []:
            if len(d) < 6:
                continue
            try:
                dets.append(tuple(float(v) for v in d[:8]))
            except (TypeError, ValueError):
                continue
        states.append(str(tracker.update(dets)))
        positions.append([round(float(tracker.pos[0]), 1),
                          round(float(tracker.pos[1]), 1)] if tracker.pos else None)
    return positions, states, ""


def _debug_roots(explicit=None):
    if explicit:
        return [Path(explicit)]
    found = [apppaths.debug_dir()]
    starts = [Path.cwd()]
    if getattr(sys, "frozen", False):
        starts.append(Path(sys.executable).resolve().parent)
    else:
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            candidates = [parent / "webui" / "lie_debug"]
            profiles = parent / "webui" / "profiles"
            if profiles.is_dir():
                candidates.extend(sorted(profiles.glob("*/lie_debug"),
                                         reverse=True))
            for p in candidates:
                if p.is_dir() and p not in found:
                    found.append(p)
    return found


def _session_dir(arg, root):
    roots = root if isinstance(root, list) else [root]
    if arg:
        p = Path(arg)
        if not p.exists():
            p = next((r / arg for r in roots if (r / arg).exists()), p)
        if p.is_file() and p.name == "frames.jsonl":
            p = p.parent
        if not p.is_dir() or not (p / "frames.jsonl").is_file():
            raise SystemExit(f"找不到取证目录或 frames.jsonl: {arg}")
        return p
    dirs = []
    for r in roots:
        dirs.extend(d for d in r.iterdir()
                    if d.is_dir() and (d / "frames.jsonl").is_file())
    if not dirs:
        raise SystemExit("找不到可回放的取证目录：" + ", ".join(str(r) for r in roots))
    return max(dirs, key=lambda d: d.stat().st_mtime)


def _load(directory):
    session = {}
    sp = directory / "session.json"
    if sp.is_file():
        try:
            session = json.loads(sp.read_text("utf-8"))
        except Exception:
            session = {}
    rows = []
    for line in (directory / "frames.jsonl").read_text("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            meta = json.loads(line)
        except Exception:
            continue
        name = meta.get("file") or f"frame-{int(meta.get('idx', 0)):06d}.jpg"
        path = directory / name
        if path.is_file():
            rows.append((meta, path))
    rows.sort(key=lambda x: float(x[0].get("t", x[0].get("idx", 0))))
    if not rows:
        raise SystemExit(f"{directory} 里没有可读取的帧")
    return session, rows


def _text(img, lines, org=(10, 22), color=(235, 235, 235), scale=0.48):
    x, y = org
    for line in lines:
        cv2.putText(img, line, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), FONT, scale, color, 1, cv2.LINE_AA)
        y += int(17 * scale / 0.48)


def _draw(meta, session, img, idx, total, paused, speed, mode,
          overlay, draw_dets, st=None):
    if draw_dets:
        for det in meta.get("dets") or []:
            if len(det) < 4:
                continue
            try:
                cx, cy, bw, bh = [float(v) for v in det[:4]]
            except (TypeError, ValueError):
                continue
            conf = float(det[4]) if len(det) > 4 else 0.0
            cls = int(det[5]) if len(det) > 5 else -1
            x1, y1 = int(round(cx - bw / 2)), int(round(cy - bh / 2))
            x2, y2 = int(round(cx + bw / 2)), int(round(cy + bh / 2))
            color = (90, 220, 90) if cls in (0, 1) else (90, 170, 235)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
            cv2.putText(img, f"{conf:.2f}", (x1, max(12, y1 - 3)),
                        FONT, 0.35, color, 1, cv2.LINE_AA)
    pos = meta.get("pos")
    if pos and len(pos) >= 2:
        px, py = int(round(float(pos[0]))), int(round(float(pos[1])))
        cv2.circle(img, (px, py), 7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(img, (px, py), (0, 255, 255),
                       cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

    h, w = img.shape[:2]
    if st is not None and st.get("track") and st.get("track_positions"):
        positions = st["track_positions"]
        trail_start = max(0, idx - 30)
        for j in range(trail_start, idx):
            p0, p1 = positions[j], positions[j + 1]
            if p0 and p1:
                cv2.line(img,
                         (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))),
                         (0, 180, 255), 2, cv2.LINE_AA)
        p = positions[idx] if idx < len(positions) else None
        if p:
            px, py = int(round(p[0])), int(round(p[1]))
            cv2.circle(img, (px, py), 9, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(img, (px, py), 3, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(img, "TRACK", (px + 10, max(14, py - 8)),
                        FONT, 0.38, (255, 0, 255), 1, cv2.LINE_AA)

    if st is not None:
        x1, y1, x2, y2 = _button_rect(w)
        on = bool(st.get("track"))
        color = (40, 150, 40) if on else (55, 55, 65)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (230, 230, 230), 1, cv2.LINE_AA)
        label = "TRACK ON" if on else "TRACK OFF"
        cv2.putText(img, label, (x1 + 10, y1 + 24), FONT, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)

    if not overlay:
        return
    t = float(meta.get("t", 0.0))
    sid = str(session.get("id") or "session")
    fps_rec = meta.get("fps")
    fps_txt = f"{float(fps_rec):.1f}" if fps_rec is not None else "-"
    infer = meta.get("infer_fps")
    infer_txt = f"{float(infer):.1f}" if infer is not None else "-"
    lines = [
        f"{sid}  frame {idx + 1}/{total}  t={t:.3f}s"
        f"  save_fps={fps_txt}  infer_fps={infer_txt}",
        f"state={meta.get('state', '-')}  dets={meta.get('det_count', 0)}"
        f"  speed={speed:.2f}x  mode={mode}"
        + ("  [PAUSED]" if paused else ""),
    ]
    if st is not None and st.get("track"):
        track_states = st.get("track_states")
        jstate = "-"
        if track_states and idx < len(track_states):
            jstate = str(track_states[idx])
        lines.append(f"replay-tracker: {jstate}  (no mouse control)")
    if st is not None and st.get("track_error"):
        lines.append(f"track error: {st['track_error']}")
    last_event = ""
    for event in session.get("events") or []:
        try:
            if float(event.get("t", 1e18)) <= t:
                last_event = str(event.get("event", ""))
            else:
                break
        except (TypeError, ValueError):
            continue
    if last_event:
        lines.append(f"event: {last_event}")
    _text(img, lines)
    help_y = max(h - 20, h - 20)
    cv2.putText(img,
                "SPACE pause | <-/-> step | UP/DOWN speed | O overlay | D dets"
                " | T track | L loop | R restart | Q quit",
                (10, help_y), FONT, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    progress = (idx + 1) / max(1, total)
    cv2.line(img, (0, h - 3), (int(w * progress), h - 3), (0, 220, 0), 3)


def _handle_key(key, st, total):
    if key == -1:
        return False
    k = key & 0xFF
    if k in (27, ord("q"), ord("Q")):
        return True
    if k == 32:
        st["paused"] = not st["paused"]
    elif k in (81,):                      # left arrow
        st["idx"] = max(0, st["idx"] - 1)
        st["paused"] = True
    elif k in (83,):                      # right arrow
        st["idx"] = min(total - 1, st["idx"] + 1)
        st["paused"] = True
    elif k in (82, ord("+"), ord("=")):   # up arrow / +
        st["speed"] = min(8.0, st["speed"] * 1.25)
    elif k in (84, ord("-"), ord("_")):   # down arrow / -
        st["speed"] = max(0.1, st["speed"] / 1.25)
    elif k == 26:                         # Home
        st["idx"] = 0
    elif k == 25:                         # End
        st["idx"] = total - 1
    elif k in (ord("o"), ord("O")):
        st["overlay"] = not st["overlay"]
    elif k in (ord("d"), ord("D")):
        st["dets"] = not st["dets"]
    elif k in (ord("l"), ord("L")):
        st["loop"] = not st["loop"]
    elif k in (ord("r"), ord("R")):
        st["idx"] = 0
        st["paused"] = False
    elif k in (ord("t"), ord("T")):
        st["track_click"] = True
    return False


def _button_rect(width):
    return int(width) - 150, 8, int(width) - 10, 42


def _on_mouse(event, x, y, flags, param):
    st = param or {}
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    width = int(st.get("w") or 750)
    x1, y1, x2, y2 = _button_rect(width)
    if x1 <= x <= x2 and y1 <= y <= y2:
        st["track_click"] = True


def _info(directory, session, rows):
    ts = [float(m.get("t", 0.0)) for m, _ in rows]
    fps = [float(m["fps"]) for m, _ in rows if m.get("fps") is not None]
    print(f"session: {directory}")
    print(f"frames:  {len(rows)}")
    print(f"time:    {ts[0]:.3f}s .. {ts[-1]:.3f}s  duration {ts[-1] - ts[0]:.3f}s")
    print(f"result:  {session.get('result', '-')}  reason={session.get('reason', '-')}")
    print(f"track_fps in session.json: {session.get('track_fps', '-')}")
    print(f"preview_fps in session.json: {session.get('preview_fps', '-')}")
    print(f"record_fps in session.json: {session.get('record_fps', '-')}")
    if fps:
        print("save fps field: min {:.2f} max {:.2f} avg {:.2f}".format(
            min(fps), max(fps), statistics.mean(fps)))
    infer = [float(m["infer_fps"]) for m, _ in rows if m.get("infer_fps") is not None]
    if infer:
        print("infer fps field: min {:.2f} max {:.2f} avg {:.2f}".format(
            min(infer), max(infer), statistics.mean(infer)))
    intervals = np.diff(ts)
    if len(intervals):
        print("frame interval: min {:.3f}s max {:.3f}s avg {:.3f}s".format(
            float(intervals.min()), float(intervals.max()),
            float(intervals.mean())))
    events = session.get("events") or []
    if events:
        print("events:")
        for e in events:
            print(f"  t={float(e.get('t', 0)):8.3f}s  {e.get('event', '')}")


def run(args):
    root = _debug_roots(args.root)
    directory = _session_dir(args.session, root)
    session, rows = _load(directory)
    if args.info:
        _info(directory, session, rows)
        return 0

    st = {
        "idx": 0, "paused": False, "speed": max(0.1, args.speed),
        "overlay": not args.no_overlay, "dets": not args.no_dets,
        "loop": args.loop, "seek": None,
        "w": 750, "track": False, "track_click": False,
        "track_positions": None, "track_states": None, "track_error": "",
    }

    def on_track(value):
        st["seek"] = int(value)

    # 按图片原始像素尺寸开窗口；不要继承上次手动拉大的窗口尺寸。
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("frame", WINDOW, 0, len(rows) - 1, on_track)
    cv2.setMouseCallback(WINDOW, _on_mouse, st)
    print(f"replay: {directory}  frames={len(rows)}")
    print("SPACE pause, arrows step/speed, O overlay, D dets, T track,"
          " L loop, R restart, Q quit")

    try:
        while True:
            if st["track_click"]:
                st["track_click"] = False
                if st["track"]:
                    st["track"] = False
                    st["track_error"] = ""
                else:
                    positions, states, err = _run_saved_tracker(rows, session)
                    st["track_error"] = err
                    if err:
                        print(f"track error: {err}")
                    else:
                        st["track_positions"] = positions
                        st["track_states"] = states
                        st["track"] = True
                        print("replay tracker on (no mouse control)")
            if st["seek"] is not None:
                st["idx"] = max(0, min(len(rows) - 1, st["seek"]))
                st["seek"] = None
            if st["idx"] >= len(rows):
                if st["loop"]:
                    st["idx"] = 0
                else:
                    st["idx"] = len(rows) - 1
                    st["paused"] = True
            idx = st["idx"]
            meta, path = rows[idx]
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                st["idx"] = idx + 1
                continue
            st["w"] = img.shape[1]

            mode = "timestamp"
            if args.fps > 0:
                interval = 1.0 / args.fps
                mode = "fixed-fps"
            elif args.use_frame_fps:
                try:
                    recorded = float(meta.get("fps") or 0)
                except (TypeError, ValueError):
                    recorded = 0.0
                interval = 1.0 / recorded if 0.2 <= recorded <= 240 else 0.1
                mode = "frame-fps"
            else:
                if idx + 1 < len(rows):
                    next_t = float(rows[idx + 1][0].get("t", meta.get("t", 0)))
                else:
                    next_t = float(meta.get("t", 0)) + 0.1
                interval = max(0.0, next_t - float(meta.get("t", 0)))

            view = img.copy()
            _draw(meta, session, view, idx, len(rows), st["paused"],
                  st["speed"], mode, st["overlay"], st["dets"], st)
            cv2.imshow(WINDOW, view)
            cv2.setTrackbarPos("frame", WINDOW, idx)

            wait_s = 0.05 if st["paused"] else max(0.001, interval / st["speed"])
            due = time.monotonic() + wait_s
            while time.monotonic() < due:
                remaining = max(1, int((due - time.monotonic()) * 1000))
                key = cv2.waitKeyEx(min(50, remaining))
                if key == -1:
                    continue
                if _handle_key(key, st, len(rows)):
                    cv2.destroyAllWindows()
                    return 0
                if st["seek"] is not None:
                    break
            if not st["paused"] and st["seek"] is None:
                st["idx"] = idx + 1
    finally:
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="测谎取证回放器")
    p.add_argument("session", nargs="?", default="",
                   help="取证目录名/路径；省略则选最新一局")
    p.add_argument("--root", default="",
                   help="测谎取证目录，默认读 AppData/MapleStoryFarm/debug")
    p.add_argument("--fps", type=float, default=0.0,
                   help="固定回放 FPS；0=按保存的时间戳")
    p.add_argument("--use-frame-fps", action="store_true",
                   help="按每帧 JSON 里的 fps 字段回放")
    p.add_argument("--speed", type=float, default=1.0, help="初始倍速")
    p.add_argument("--loop", action="store_true", help="循环播放")
    p.add_argument("--no-overlay", action="store_true", help="不画文字信息")
    p.add_argument("--no-dets", action="store_true", help="不画检测框")
    p.add_argument("--info", action="store_true", help="只打印元数据")
    p.add_argument("--track-check", action="store_true",
                   help="只验证保存的 dets 能跑通回放追踪器")
    args = p.parse_args()
    if args.track_check:
        roots = _debug_roots(args.root)
        directory = _session_dir(args.session, roots)
        session, rows = _load(directory)
        positions, states, err = _run_saved_tracker(rows, session)
        if err:
            raise SystemExit(f"track check failed: {err}")
        print(f"track check: frames={len(rows)} positions={len(positions or [])}"
              f" filled={sum(1 for p in (positions or []) if p)}")
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
