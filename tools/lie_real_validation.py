from __future__ import annotations

"""Timeline-paced, live end-to-end lie detector validation on real hardware.

Only direct children of the debug root that contain ``manual_annotations.json``
are inspected.  ``debug/pass`` is skipped on subsequent runs.  A session is
moved into ``debug/pass`` only after every annotated frame is captured and its
real cursor hit rate is strictly above the pass threshold (95% by default).

For every manually annotated session:
  1. Load the saved ``frames.jsonl`` timeline and derive the real playback
     schedule and effective FPS from it.
  2. Let the desktop simulator play annotated frames at that schedule.
  3. Capture the real simulator window and run the production YOLO weights at
     the same configured inference scale as live WebUI detection.
  4. Feed the primary detections and raw frames into the shared production
     causal fusion, drive CH9329 hardware mouse to every solved position, and
     read the real cursor with
     Win32 GetCursorPos.
  5. Compare the real cursor against manual annotations and report hit rate.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_SOURCE = REPO_ROOT / "tools" / "input_simulator.py"
DEFAULT_DEBUG_ROOT = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "TimeSaver" / "debug"
)
DEFAULT_OUTPUT = REPO_ROOT / "test" / "manual" / "lie_real_validation" / "results"
TRACK_ROI = (308, 116, 750, 500)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read_json(path, retries=3):
    for _ in range(retries):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            time.sleep(0.01)
    return None


def _is_annotated_debug_session(folder, root, include_pass=False):
    try:
        candidate = Path(folder).expanduser().resolve()
        debug_root = Path(root).expanduser().resolve()
    except OSError:
        return False
    allowed_parents = {debug_root}
    if include_pass:
        allowed_parents.add(debug_root / "pass")
    return (candidate.is_dir()
            and candidate.parent in allowed_parents
            and candidate.name.casefold() != "pass"
            and (candidate / "manual_annotations.json").is_file())


def _attached_sessions(root, include_pass=False):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []
    folders = [folder.resolve() for folder in sorted(root.iterdir())
               if _is_annotated_debug_session(folder, root)]
    if include_pass and (root / "pass").is_dir():
        folders.extend(
            folder.resolve() for folder in sorted((root / "pass").iterdir())
            if _is_annotated_debug_session(folder, root, include_pass=True))
    return folders


def _resolve_session(value, root, include_pass=False):
    root = Path(root).expanduser().resolve()
    raw = Path(value).expanduser()
    candidates = [raw, root / value]
    if not raw.is_absolute():
        candidates.extend([REPO_ROOT / value, Path.cwd() / value])
    for candidate in candidates:
        if _is_annotated_debug_session(candidate, root,
                                       include_pass=include_pass):
            return candidate.resolve()
    raise FileNotFoundError(
        f"debug 根目录下找不到带 manual_annotations.json 的验证会话：{value}")


def _result_qualifies(row, pass_rate):
    frames = int(row.get("frames_sampled") or 0)
    expected = int(row.get("frames_expected") or 0)
    return (frames > 0
            and frames == expected
            and int(row.get("capture_verified") or 0) == expected
            and not row.get("frames_missed")
            and not row.get("missed_frame_indexes")
            and int(row.get("hits") or 0) / frames >= float(pass_rate))


def _move_session_to_pass(folder, root):
    root = Path(root).expanduser().resolve()
    folder = Path(folder).expanduser().resolve()
    if (folder.parent != root or folder.name.casefold() == "pass"
            or not (folder / "manual_annotations.json").is_file()):
        raise ValueError(f"只能移动 debug 根目录下的人工标注会话：{folder}")
    pass_root = root / "pass"
    destination = pass_root / folder.name
    if destination.exists():
        raise FileExistsError(f"pass 中已存在同名会话，未覆盖：{destination}")
    pass_root.mkdir(parents=True, exist_ok=True)
    folder.rename(destination)
    return destination.resolve()


def _session_data(folder):
    """Return annotated frames, metadata, per-frame timeline, and effective FPS."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from input_simulator import build_frame_timeline, load_frame_folder_entries

    folder = Path(folder)
    manual = _read_json(folder / "manual_annotations.json")
    if not isinstance(manual, dict) or not manual:
        raise ValueError(f"人工标注为空或格式错误：{folder}")
    metas, session = load_frame_folder_entries(folder)
    if not metas:
        raise RuntimeError(f"人工标注没有对应的图片：{folder}")
    first_meta = metas[0][1]
    fallback_fps = float(
        first_meta.get("fps")
        or session.get("record_fps")
        or session.get("avg_record_fps")
        or 15.0
    )
    fallback_fps = min(240.0, max(1.0, fallback_fps))
    times, duration, timeline_fps, skipped_gaps = build_frame_timeline(
        metas, fallback_fps)
    fps = timeline_fps if timeline_fps > 0.0 else fallback_fps
    return {
        "manual": manual,
        "session": session,
        "metas": metas,
        "times": times,
        "duration": duration,
        "fps": fps,
        "timeline_fps": timeline_fps,
        "record_fps": float(session.get("record_fps")
                             or session.get("avg_record_fps") or 0.0),
        "skipped_gaps": skipped_gaps,
    }


def _client_origin(hwnd):
    import win32gui
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return int(x), int(y)


def _signature(frame):
    """Coarse perceptual signature, robust to small window-colour rounding."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(small.tobytes(), digest_size=8).hexdigest()


def _source_roi_image(path, roi=TRACK_ROI):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    x, y, w, h = (int(value) for value in roi)
    if image.shape[1] == w and image.shape[0] == h:
        return image
    return image[y:y + h, x:x + w]


def _write_step(step_file, token):
    temporary = step_file.with_suffix(step_file.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(str(token), encoding="ascii")
    for attempt in range(8):
        try:
            os.replace(temporary, step_file)
            return
        except OSError:
            if attempt == 7:
                raise
            time.sleep(0.002)


def _raise_debug_window(hwnd, foreground=False):
    """Keep the simulator above transient top-level windows during capture."""
    if not hwnd:
        return False
    try:
        import win32con
        import win32gui
    except ImportError:
        return False
    try:
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
        if not foreground:
            flags |= win32con.SWP_NOACTIVATE
        win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
        if foreground:
            win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:  # noqa: BLE001
        return False


def _grab_client_region(hwnd, roi):
    """Read the simulator's rendered client pixels without desktop compositing."""
    import win32con
    import win32gui
    import win32ui

    x, y, w, h = (int(value) for value in roi)
    hdc = win32gui.GetDC(hwnd)
    if not hdc:
        raise RuntimeError("读取模拟器客户区 DC 失败")
    source = win32ui.CreateDCFromHandle(hdc)
    memory = None
    bitmap = None
    try:
        memory = source.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(source, w, h)
        memory.SelectObject(bitmap)
        memory.BitBlt((0, 0), (w, h), source, (x, y), win32con.SRCCOPY)
        bits = bitmap.GetBitmapBits(True)
        if len(bits) < w * h * 4:
            raise RuntimeError("模拟器客户区抓屏返回数据不完整")
        # GetBitmapBits returns the 32-bit BGRX surface top-down; dropping the
        # padding byte gives the BGR frame expected by OpenCV and YOLO.
        return (np.frombuffer(bits, dtype=np.uint8)
                  .reshape(h, w, 4)[:, :, :3].copy())
    finally:
        if memory is not None:
            try:
                memory.DeleteDC()
            except Exception:  # noqa: BLE001
                pass
        if bitmap is not None:
            try:
                win32gui.DeleteObject(bitmap.GetHandle())
            except Exception:  # noqa: BLE001
                pass
        win32gui.ReleaseDC(hwnd, hdc)


def _capture_confirmed(sct, origin, roi, expected_sig, retries=30, hwnd=None):
    frame = None
    x, y, w, h = (int(value) for value in roi)
    region = {"left": origin[0] + x, "top": origin[1] + y,
              "width": w, "height": h}
    for attempt in range(retries):
        if hwnd is not None:
            # Desktop BitBlt can return stale pixels when another window covers
            # the simulator or when a prior simulator window left a compositor
            # residue. Capturing the simulator's own client DC yields the exact
            # pixels it rendered and stays correct even when occluded.
            frame = np.ascontiguousarray(_grab_client_region(hwnd, roi))
        else:
            raw = np.asarray(sct.grab(region))
            frame = np.ascontiguousarray(raw[:, :, :3])
        if _signature(frame) == expected_sig:
            return frame, True
        if hwnd is not None and attempt in (1, 4, 9, 19):
            _raise_debug_window(hwnd)
        time.sleep(0.001 if hwnd is not None else 0.005)
    return frame, False


def _configured_scales():
    from runtime import lie

    cfg = lie.LIE_MODES.get(lie.DEFAULT_LIE_MODE, {})
    primary = cfg.get("imgsz") or 640
    if isinstance(primary, (list, tuple)):
        primary = primary[0]
    primary = int(primary)
    return [primary] + [int(size) for size in lie.LIVE_MULTI_SCALES
                        if int(size) != primary]


def _detect_live_detections(model, frame):
    """Run the same detection post-processing as the live lie tracker."""
    from runtime import lie
    from runtime import lie_track_core

    primary = _configured_scales()[0]
    result = model.predict(frame, imgsz=primary, conf=lie.LIVE_DET_CONF,
                           verbose=False, device="cpu")[0]
    primary_dets = lie_track_core.detections_from_result(result)
    # Live uses this function for both the primary detection path and any
    # configured extra scales. Reusing it here keeps validation candidate
    # boxes and confidence scores identical to real gameplay.
    return lie._live_selector_detections(
        lie_track_core, frame, lie.LIVE_DET_CONF, primary_dets)


def _screen_size():
    user32 = ctypes.windll.user32
    return max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))


def _prioritize_simulator(pid):
    """Keep the renderer on its frame clock while CPU inference runs."""
    try:
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL,
                                         wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x0200, False, int(pid))
        if not handle:
            return False
        try:
            return bool(kernel32.SetPriorityClass(handle, 0x00000080))
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def evaluate(
    folders,
    *,
    debug_root=DEFAULT_DEBUG_ROOT,
    hid_port="",
    output_dir=DEFAULT_OUTPUT,
    hit_radius=40.0,
    ready_timeout=35.0,
    simulator_exe="",
    pass_rate=0.99,
    include_pass=False,
):
    """Run annotated sessions through timeline-paced live capture and CH9329."""
    pass_rate = float(pass_rate)
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"pass_rate 必须在 0~1 之间：{pass_rate}")
    root = Path(debug_root).expanduser().resolve()
    selected = ([_resolve_session(value, root, include_pass=include_pass)
                 for value in folders]
                if folders else _attached_sessions(root, include_pass=include_pass))
    if not selected:
        raise FileNotFoundError(
            f"{root} 下没有待验证的人工标注会话（pass 目录已跳过）")

    isolated = Path(tempfile.mkdtemp(prefix="maplie-real-"))
    os.environ["TIMESAVER_DATA_DIR"] = str(isolated / "data")
    os.environ.pop("TIMESAVER_HEADLESS", None)
    installed_models = (
        Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        / "TimeSaver" / "resources" / "models" / "lie_detector"
    )
    isolated_models = isolated / "data" / "resources" / "models" / "lie_detector"
    if installed_models.is_dir():
        try:
            shutil.copytree(installed_models, isolated_models,
                            copy_function=os.link)
        except OSError:
            if isolated_models.exists():
                shutil.rmtree(isolated_models)
            shutil.copytree(installed_models, isolated_models)
    webui = str(REPO_ROOT / "webui")
    if webui not in sys.path:
        sys.path.insert(0, webui)

    from capture import window
    from inputs import hid
    from inputs.screen_geometry import cursor_pos
    from runtime import botrun, lie, lie_live_fusion
    from runtime import lie_reticle
    from runtime.lie_viterbi import START as VITERBI_START

    port = str(hid_port or hid.find_port(timeout=0.25) or "")
    if not port:
        raise RuntimeError("没有找到应答的 CH9329（检查小板与 CH343 串口）")
    lie_live_fusion.preload_models()
    model = lie._load_model()
    warm = np.zeros((TRACK_ROI[3], TRACK_ROI[2], 3), dtype=np.uint8)
    configured_scales = _configured_scales()
    for warm_size in configured_scales:
        model.predict(warm, imgsz=warm_size, conf=0.005,
                      verbose=False, device="cpu")
    lie_live_fusion.warm_up_models()
    auxiliary_weights = lie_live_fusion.weight_info()
    weights = Path(lie.WEIGHTS)
    sct = mss.MSS()

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    result_path = output_dir / f"real_validation_{stamp}.json"
    all_rows = []
    hardware = botrun.game_bot.sender
    simulator = None
    simulator_log = None
    step_file = None
    status_file = None
    try:
        hardware.configure("hid", port)
        hardware.start()
        deadline = time.perf_counter() + 8.0
        while time.perf_counter() < deadline and hardware.hid is None:
            time.sleep(0.05)
        if hardware.hid is None:
            raise RuntimeError("CH9329 打开失败：" + str(hardware.err or "未知错误"))
        if hardware.active_route() != "hid":
            raise RuntimeError("鼠标出口未使用 CH9329 硬件：" + hardware.describe())

        for folder in selected:
            info = _session_data(folder)
            manual = info["manual"]
            session_meta = info["session"]
            metas = info["metas"]
            names = [path.name for path, _meta in metas]
            available = len(names)
            timeline_times = info["times"]
            fps = info["fps"]

            first_image = cv2.imread(str(metas[0][0]), cv2.IMREAD_COLOR)
            if first_image is None:
                raise RuntimeError(f"无法读取验证图片：{metas[0][0]}")
            raw_roi = metas[0][1].get("source_roi") or session_meta.get("source_roi")
            if isinstance(raw_roi, (list, tuple)) and len(raw_roi) == 4:
                roi = tuple(int(round(float(value))) for value in raw_roi)
            else:
                roi = TRACK_ROI
            if roi[2] <= 0 or roi[3] <= 0:
                raise RuntimeError(f"无效的测谎 ROI：{roi}")
            cropped_source = metas[0][1].get("frame_kind") == "manual_crop"

            expected_sigs = []
            for path, _meta in metas:
                source_roi_image = _source_roi_image(path, roi)
                if source_roi_image is None or source_roi_image.size == 0:
                    raise RuntimeError(f"无法读取验证图片：{path}")
                expected_sigs.append(_signature(source_roi_image))

            status_file = isolated / "status.json"
            step_file = isolated / "step.txt"
            ack_file = isolated / "ack.txt"
            status_file.unlink(missing_ok=True)
            ack_file.unlink(missing_ok=True)
            step_file.unlink(missing_ok=True)
            log_path = output_dir / f"simulator-{folder.name}.log"
            simulator_log = log_path.open("w", encoding="utf-8")
            launch = ([str(Path(simulator_exe).expanduser().resolve())]
                      if simulator_exe else [sys.executable, str(SIMULATOR_SOURCE)])
            command = launch + [
                "--offline",
                "--start-paused",
                "--step-file", str(step_file),
                "--status-file", str(status_file),
                "--ack-file", str(ack_file),
                "--preload",
                str(folder),
            ]
            simulator = subprocess.Popen(
                command,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=simulator_log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            _prioritize_simulator(simulator.pid)
            deadline = time.perf_counter() + ready_timeout
            hwnd = None
            status = None
            while time.perf_counter() < deadline:
                hwnd = window.find_debug_window()
                status = _read_json(status_file, retries=1)
                if hwnd and status and status.get("frame_total") and status.get("paused"):
                    break
                if simulator.poll() is not None:
                    raise RuntimeError(
                        f"模拟器提前退出 code={simulator.returncode}，日志：{log_path}")
                time.sleep(0.05)
            if not hwnd or not status:
                raise RuntimeError("等待模拟器窗口或回放状态超时")
            window.set_game_window_provider(window.find_debug_window)
            origin = _client_origin(hwnd)
            _raise_debug_window(hwnd, foreground=True)

            fusion = lie_live_fusion.LiveLieFusion(
                start=VITERBI_START, params=lie.LIVE_STREAM_PARAMS)
            samples = []
            missed_frames = []
            capture_ok = 0
            previous_cursor = cursor_pos()
            cursor_moved = 0.0
            target_lock = threading.Lock()
            current_roi_target = [None]
            current_target_index = [-1]
            current_selected = [False]
            current_inferred_at = [None]
            mover_ref = [None]
            worker_errors = []
            frame_condition = threading.Condition()
            latest_frame = [None]
            stop_inference = [False]
            first_inferred = threading.Event()

            @lie_live_fusion.pause_gc_collection
            def inference_loop():
                while True:
                    with frame_condition:
                        while latest_frame[0] is None and not stop_inference[0]:
                            frame_condition.wait(0.05)
                        if latest_frame[0] is None and stop_inference[0]:
                            return
                        frame_index, frame = latest_frame[0]
                        # Match the live loop: consume the newest captured
                        # frame and drop stale ones instead of building a lagging queue.
                        latest_frame[0] = None
                    try:
                        detect_frame = lie_reticle.prepare_live_detection_frame(
                            fusion, frame)
                        detections, v2style = fusion.predict_primary_and_temporal(
                            frame,
                            lambda: _detect_live_detections(model, detect_frame),
                        )
                        outcome = fusion.update(detections, v2style)
                        selected = outcome.selected
                        solved = outcome.target
                        with target_lock:
                            current_roi_target[0] = solved
                            current_target_index[0] = frame_index
                            current_selected[0] = selected is not None
                            current_inferred_at[0] = time.perf_counter()
                            mover = mover_ref[0]
                        if mover is not None:
                            mover.set_target(solved[0], solved[1])
                        first_inferred.set()
                    except Exception as exc:  # noqa: BLE001
                        worker_errors.append(exc)

            inference_thread = threading.Thread(
                target=inference_loop, daemon=True, name="lie-validate-infer")
            inference_thread.start()

            def finalize_sample(pending, now):
                nonlocal previous_cursor, cursor_moved
                actual = cursor_pos()
                if actual is None:
                    raise RuntimeError("Win32 GetCursorPos 读取失败")
                if previous_cursor is not None:
                    cursor_moved += math.hypot(
                        actual[0] - previous_cursor[0],
                        actual[1] - previous_cursor[1])
                previous_cursor = actual
                index = pending["index"]
                name = pending["name"]
                meta = pending["meta"]
                gt_client = (float(meta["manual_gt_client"][0]),
                             float(meta["manual_gt_client"][1]))
                expected = (origin[0] + gt_client[0],
                            origin[1] + gt_client[1])
                cursor_error = math.hypot(actual[0] - expected[0],
                                          actual[1] - expected[1])
                expected_offset = float(timeline_times[index])
                actual_offset = pending["captured_at"] - first_captured_at
                with target_lock:
                    applied_roi = current_roi_target[0]
                    applied_index = current_target_index[0]
                    applied_selected = current_selected[0]
                    inferred_at = current_inferred_at[0]
                mover_status = (mover_ref[0].control_status()
                                if mover_ref[0] is not None else {})
                mouse_target = mover_status.get("target")
                mouse_sent_at = mover_status.get("last_set_at")
                gt_roi = (gt_client[0] - roi[0], gt_client[1] - roi[1])
                tracker_error = (
                    math.hypot(applied_roi[0] - gt_roi[0],
                               applied_roi[1] - gt_roi[1])
                    if applied_roi is not None else float("inf")
                )
                samples.append({
                    "frame_index": index,
                    "frame_file": name,
                    "scheduled_ms": round(expected_offset * 1000.0, 2),
                    "captured_ms": round(actual_offset * 1000.0, 2),
                    "schedule_lag_ms": round(
                        (actual_offset - expected_offset) * 1000.0, 2),
                    "evaluated_after_capture_ms": round(
                        (now - pending["captured_at"]) * 1000.0, 2),
                    "inferred_after_capture_ms": round(
                        (inferred_at - pending["captured_at"]) * 1000.0, 2)
                    if inferred_at is not None else None,
                    "mouse_sent_after_capture_ms": round(
                        (mouse_sent_at - pending["captured_at"]) * 1000.0, 2)
                    if mouse_sent_at else None,
                    "manual_gt": manual.get(name),
                    "manual_gt_client": [gt_client[0], gt_client[1]],
                    "expected_screen": [expected[0], expected[1]],
                    "tracker_pos": (
                        [round(applied_roi[0], 2), round(applied_roi[1], 2)]
                        if applied_roi is not None else None),
                    "tracker_from_frame": int(applied_index),
                    "tracker_error_px": round(tracker_error, 3),
                    "selected_detection": bool(applied_selected),
                    "mouse_target": (
                        [int(round(mouse_target[0])),
                         int(round(mouse_target[1]))]
                        if mouse_target is not None else None),
                    "actual_cursor": [int(actual[0]), int(actual[1])],
                    "error_px": round(cursor_error, 3),
                    "hit": cursor_error <= hit_radius,
                })

            # Playback is owned by the simulator. Capture each drawn frame in
            # the main thread while detection and real mouse output run in
            # parallel, so processing never slows the frames.jsonl clock.
            # Seed frame 0 while the simulator is still paused, mirroring the
            # live start-up where the first selected target snaps the cursor.
            seed_deadline = time.perf_counter() + 3.0
            while time.perf_counter() < seed_deadline:
                seed_status = _read_json(status_file, retries=1)
                seed_drawn = (seed_status or {}).get("drawn_frame_index")
                if seed_drawn is not None and int(seed_drawn) == 0:
                    break
                time.sleep(0.005)
            else:
                raise RuntimeError(f"{folder.name} 等待首帧绘制超时")
            seed_frame, seed_ok = _capture_confirmed(
                sct, origin, roi, expected_sigs[0], retries=30, hwnd=hwnd)
            if not seed_ok:
                raise RuntimeError(
                    f"{folder.name} 首帧抓屏与素材不一致：{names[0]}")
            _write_step(ack_file, "0,0")
            with frame_condition:
                latest_frame[0] = (0, seed_frame)
                frame_condition.notify()
            if not first_inferred.wait(timeout=2.0):
                if worker_errors:
                    raise RuntimeError(
                        f"YOLO 推理失败：{type(worker_errors[0]).__name__}: "
                        f"{worker_errors[0]}")
                raise RuntimeError(f"{folder.name} 首帧推理超时")
            seed_roi = current_roi_target[0]
            if seed_roi is None:
                raise RuntimeError(f"{folder.name} 首帧没有可用跟踪位置")
            mover = lie._SmoothMouse(
                origin[0] + roi[0], origin[1] + roi[1],
                roi[2] / float(lie.TRACK_W), roi[3] / float(lie.TRACK_H),
                initial_target=seed_roi,
            )
            mover_ref[0] = mover
            time.sleep(0.04)
            pending_at = time.perf_counter()
            first_captured_at = pending_at
            last_captured_at = pending_at
            capture_ok = 1
            highest_captured = 0
            last_key = (0, 0)
            pending = {
                "index": 0,
                "name": names[0],
                "meta": metas[0][1],
                "captured_at": pending_at,
            }
            _write_step(step_file, "play")
            deadline = time.perf_counter() + max(5.0, float(info["duration"]) + 15.0)
            try:
                while time.perf_counter() < deadline:
                    if simulator.poll() is not None:
                        raise RuntimeError(
                            f"模拟器运行中退出 code={simulator.returncode}，日志：{log_path}")
                    if worker_errors:
                        raise RuntimeError(
                            f"YOLO 推理失败：{type(worker_errors[0]).__name__}: "
                            f"{worker_errors[0]}")
                    status = _read_json(status_file, retries=1)
                    if not status:
                        time.sleep(0.001)
                        continue
                    drawn = status.get("drawn_frame_index")
                    if drawn is None or int(drawn) < 0:
                        time.sleep(0.001)
                        continue
                    cycle = int(status.get("drawn_cycle") or 0)
                    index = int(drawn)
                    key = (cycle, index)
                    if key == last_key:
                        time.sleep(0.001)
                        continue
                    last_key = key
                    now = time.perf_counter()
                    if pending is not None:
                        finalize_sample(pending, now)
                        pending = None
                    if highest_captured == available - 1:
                        break
                    if cycle != 0:
                        break
                    if index < highest_captured:
                        continue
                    if index > highest_captured + 1:
                        missed_frames.extend(
                            range(highest_captured + 1, index))
                    frame, ok = _capture_confirmed(
                        sct, origin, roi, expected_sigs[index], retries=30,
                        hwnd=hwnd)
                    captured_at = time.perf_counter()
                    _write_step(ack_file, f"{cycle},{index}")
                    if first_captured_at is None:
                        first_captured_at = captured_at
                    last_captured_at = captured_at
                    highest_captured = index
                    if not ok:
                        missed_frames.append(index)
                        continue
                    capture_ok += 1
                    with frame_condition:
                        latest_frame[0] = (index, frame)
                        frame_condition.notify()
                    pending = {
                        "index": index,
                        "name": names[index],
                        "meta": metas[index][1],
                        "captured_at": captured_at,
                    }
                if pending is not None:
                    finalize_sample(pending, time.perf_counter())
                    pending = None
                if highest_captured + 1 < available:
                    missed_frames.extend(range(highest_captured + 1, available))
            finally:
                with frame_condition:
                    stop_inference[0] = True
                    frame_condition.notify_all()
                inference_thread.join(timeout=3.0)
                if mover_ref[0] is not None:
                    mover_ref[0].stop()

            if worker_errors:
                raise RuntimeError(
                    f"YOLO 推理失败：{type(worker_errors[0]).__name__}: "
                    f"{worker_errors[0]}")
            mover_status = (mover_ref[0].control_status()
                            if mover_ref[0] is not None else {})
            if mover_status.get("last_error"):
                raise RuntimeError(
                    "CH9329 鼠标控制失败：" + str(mover_status["last_error"]))

            frames = len(samples)
            mouse_moves = int(mover_status.get("set_calls") or 0)
            schedule_lags = [row["schedule_lag_ms"] for row in samples]
            captured_fps = 0.0
            if frames >= 2 and last_captured_at > first_captured_at:
                captured_fps = (frames - 1) / (last_captured_at - first_captured_at)
            hits = sum(bool(row["hit"]) for row in samples)
            tracker_hits = sum(row["tracker_error_px"] <= hit_radius
                               for row in samples)
            errors = [row["error_px"] for row in samples]
            already_in_pass = folder.parent == (root / "pass")
            row = {
                "folder": str(folder),
                "name": folder.name,
                "frames_expected": available,
                "manual_missing_images": max(0, len(manual) - available),
                "frames_sampled": frames,
                "frames_missed": len(missed_frames),
                "missed_frame_indexes": sorted(set(missed_frames)),
                "hits": hits,
                "hit40": hits / max(1, frames),
                "tracker_hit40": tracker_hits / max(1, frames),
                "accuracy_pass": False,
                "pass": False,
                "moved": False,
                "moved_to": None,
                "move_error": "",
                "mean_error_px": sum(errors) / max(1, frames),
                "max_error_px": max(errors, default=0.0),
                "capture_verified": capture_ok,
                "capture_backend": "window_gdi_client",
                "source_cropped": cropped_source,
                "source_roi": list(roi),
                "fps": fps,
                "captured_fps": round(captured_fps, 3),
                "timeline_fps": info["timeline_fps"],
                "record_fps": info["record_fps"],
                "skipped_timeline_gaps": info["skipped_gaps"],
                "playback_duration_s": round(info["duration"], 4),
                "mean_schedule_lag_ms": round(
                    sum(schedule_lags) / max(1, len(schedule_lags)), 2),
                "max_schedule_lag_ms": round(max(schedule_lags, default=0.0), 2),
                "mouse_move_calls": mouse_moves,
                "cursor_moved_px": round(cursor_moved, 2),
                "samples": samples,
            }
            row["accuracy_pass"] = _result_qualifies(row, pass_rate)
            if row["accuracy_pass"] and already_in_pass:
                row["pass"] = True
            elif row["accuracy_pass"]:
                try:
                    destination = _move_session_to_pass(folder, root)
                except Exception as exc:  # noqa: BLE001
                    row["move_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    row["moved"] = True
                    row["moved_to"] = str(destination)
                    row["pass"] = True
            all_rows.append(row)
            move_note = ""
            if row["moved"]:
                move_note = f" MOVED->{row['moved_to']}"
            elif row["move_error"]:
                move_note = f" MOVE_FAILED={row['move_error']}"
            print(
                f"{folder.name}: {hits}/{frames} {row['hit40'] * 100:.2f}% "
                f"tracker={row['tracker_hit40'] * 100:.2f}% "
                f"mean={row['mean_error_px']:.1f}px max={row['max_error_px']:.1f}px "
                f"fps={fps:.2f} cap={captured_fps:.2f} "
                f"missed={len(missed_frames)} lag={row['mean_schedule_lag_ms']:.1f}ms "
                f"moves={mouse_moves} "
                f"{'PASS' if row['accuracy_pass'] else 'FAIL'}"
                + move_note,
                flush=True,
            )

            hardware.release_all()
            window.set_game_window_provider(None)
            if simulator is not None:
                simulator.terminate()
                try:
                    simulator.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    simulator.kill()
                    simulator.wait(timeout=5.0)
                simulator = None
            if simulator_log is not None:
                simulator_log.close()
                simulator_log = None
            time.sleep(0.15)

        frame_count = sum(row["frames_sampled"] for row in all_rows)
        hit_count = sum(row["hits"] for row in all_rows)
        scale_label = "+".join(str(size) for size in configured_scales)
        report = {
            "schema": "timesaver.lie-real-validation/4",
            "method": (
                "frames.jsonl timeline + simulator screen capture + production "
                f"YOLO {scale_label} + shared causal temporal fusion + "
                "CH9329 real mouse + GetCursorPos; move sessions meeting "
                "pass_rate into debug/pass"
                + ("; pass sessions included read-only" if include_pass else "")
            ),
            "capture_backend": "window_gdi_client",
            "debug_root": str(root),
            "hid_port": port,
            "input_route": hardware.active_route(),
            "weights": str(weights),
            "weight_files": {
                "primary": {
                    "path": str(weights),
                    "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                },
                **auxiliary_weights,
            },
            "fusion": lie_live_fusion.describe(),
            "hit_radius_px": hit_radius,
            "pass_rate": pass_rate,
            "sessions": all_rows,
            "passed": sum(bool(row["pass"]) for row in all_rows),
            "overall": {
                "frames": frame_count,
                "hits": hit_count,
                "hit40": hit_count / max(1, frame_count),
            },
            "created_at": time.time(),
        }
        result_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"PROMOTED {report['passed']}/{len(all_rows)} "
            f"{report['overall']['hit40'] * 100:.2f}% REPORT {result_path}",
            flush=True,
        )
        return report
    finally:
        try:
            sct.close()
        except Exception:
            pass
        try:
            hardware.release_all()
        except Exception:
            pass
        try:
            window.set_game_window_provider(None)
        except Exception:
            pass
        if simulator is not None and simulator.poll() is None:
            simulator.terminate()
            try:
                simulator.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                simulator.kill()
        if simulator_log is not None:
            simulator_log.close()
        try:
            hardware.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="debug 待验会话 + 在线轨迹 + CH9329 真鼠标；命中率超过阈值自动移入 pass")
    parser.add_argument("sessions", nargs="*",
                        help="debug 根目录下的会话名称或目录；省略则读取所有未入 pass 的人工标注会话")
    parser.add_argument("--debug-root", default=str(DEFAULT_DEBUG_ROOT))
    parser.add_argument("--hid-port", default="",
                        help="CH9329 串口；省略自动扫描 CH343")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--hit-radius", type=float, default=40.0)
    parser.add_argument("--pass-rate", type=float, default=0.99,
                        help="真实光标命中率达到该值时可移入 debug/pass（默认 0.99）")
    parser.add_argument("--ready-timeout", type=float, default=35.0)
    parser.add_argument("--simulator-exe", default="")
    parser.add_argument(
        "--include-pass", action="store_true",
        help="同时验证 debug/pass 中已有会话；pass 会话只读验证且不会移动")
    args = parser.parse_args()
    evaluate(
        args.sessions,
        debug_root=args.debug_root,
        hid_port=args.hid_port,
        output_dir=args.output_dir,
        hit_radius=args.hit_radius,
        ready_timeout=args.ready_timeout,
        simulator_exe=args.simulator_exe,
        pass_rate=args.pass_rate,
        include_pass=args.include_pass,
    )


if __name__ == "__main__":
    main()
