from __future__ import annotations

"""Frame-accurate end-to-end lie detector validation on real hardware.

For every manually annotated session:
  1. Play each annotated frame in the desktop simulator, one frame at a time.
  2. Capture the real simulator window and run the installed production YOLO
     weights at 640 and 960 with the same multi-scale merge as WebUI validation.
  3. Solve the target trajectory with the WebUI scene-wide Viterbi solver.
  4. Drive CH9329 hardware mouse to the solved position and read the OS cursor
     with Win32 GetCursorPos.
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
import time
from pathlib import Path

import cv2
import mss
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_SOURCE = REPO_ROOT / "tools" / "input_simulator.py"
DEFAULT_DEBUG_ROOT = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "MapleStoryFarm" / "debug"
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


def _attached_sessions(root):
    rows = []
    for base in (root, root / "pass"):
        if not base.is_dir():
            continue
        for folder in sorted(base.iterdir()):
            if (folder.is_dir()
                    and (folder / "manual_annotations.json").is_file()):
                rows.append(folder.resolve())
    return rows


def _resolve_session(value, root):
    raw = Path(value).expanduser()
    candidates = [raw, root / value, root / "pass" / value]
    if not raw.is_absolute():
        candidates.extend([REPO_ROOT / value, Path.cwd() / value])
    for candidate in candidates:
        if (candidate.is_dir()
                and (candidate / "manual_annotations.json").is_file()):
            return candidate.resolve()
    raise FileNotFoundError(
        f"找不到带 manual_annotations.json 的验证会话：{value}")


def _session_info(folder):
    manual = _read_json(folder / "manual_annotations.json")
    if not isinstance(manual, dict) or not manual:
        raise ValueError(f"人工标注为空或格式错误：{folder}")
    session = _read_json(folder / "session.json") or {}
    fps = float(session.get("record_fps") or 0.0)
    if not 8.0 <= fps <= 60.0:
        fps = 15.0
    return manual, session, fps


def _client_origin(hwnd):
    import win32gui
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return int(x), int(y)


def _signature(frame):
    """Coarse perceptual signature, robust to small window-colour rounding."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(small.tobytes(), digest_size=8).hexdigest()


def _source_roi_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    if image.shape[1] == TRACK_ROI[2] and image.shape[0] == TRACK_ROI[3]:
        return image
    x, y, w, h = TRACK_ROI
    return image[y:y + h, x:x + w]


def _write_step(step_file, index):
    temporary = step_file.with_suffix(step_file.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(str(int(index)), encoding="ascii")
    for attempt in range(8):
        try:
            os.replace(temporary, step_file)
            return
        except OSError:
            if attempt == 7:
                raise
            time.sleep(0.002)


def _wait_frame(status_file, step_file, index, name, timeout=10.0, process=None):
    _write_step(step_file, index)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _read_json(status_file, retries=1)
        if (status and status.get("frame_index") is not None
                and int(status["frame_index"]) == index
                and status.get("frame_file") == name
                and status.get("paused") is True):
            return status
        time.sleep(0.003)
    last = _read_json(status_file, retries=1)
    step = step_file.read_text(encoding="ascii", errors="replace").strip() if step_file.is_file() else "?"
    raise TimeoutError(
        f"等待模拟器显示第 {index} 帧 {name} 超时 step={step} "
        f"exit={None if process is None else process.poll()} status={last}")


def _capture_confirmed(sct, origin, expected_sig, retries=30):
    frame = None
    x, y, w, h = TRACK_ROI
    region = {"left": origin[0] + x, "top": origin[1] + y,
              "width": w, "height": h}
    for _ in range(retries):
        raw = np.asarray(sct.grab(region))
        frame = np.ascontiguousarray(raw[:, :, :3])
        if _signature(frame) == expected_sig:
            return frame, True
        time.sleep(0.005)
    return frame, False


def _detect_boxes(model, frame):
    from runtime import lie_validation
    groups = []
    for imgsz in (640, 960):
        result = model.predict(frame, imgsz=imgsz, conf=0.005,
                               verbose=False, device="cpu")[0]
        groups.append(lie_validation._extract_boxes(result))
    return lie_validation._merge_scale_boxes(groups)


def _screen_size():
    user32 = ctypes.windll.user32
    return max(1, user32.GetSystemMetrics(0)), max(1, user32.GetSystemMetrics(1))


def _move_and_settle(hardware, cursor_pos, target, timeout=0.60, tol=1.0):
    screen_w, screen_h = _screen_size()
    tx, ty = int(round(target[0])), int(round(target[1]))
    deadline = time.monotonic() + timeout
    latest = None
    last_absolute = 0.0
    while True:
        latest = cursor_pos()
        now = time.monotonic()
        if latest is not None:
            distance = math.hypot(int(latest[0]) - tx, int(latest[1]) - ty)
            if distance <= tol:
                return latest
            if now - last_absolute >= 0.02:
                hardware.mouse_move_abs(tx, ty, screen_w, screen_h)
                last_absolute = now
        else:
            hardware.mouse_move_abs(tx, ty, screen_w, screen_h)
            last_absolute = now
        if now >= deadline:
            return latest
        time.sleep(0.004)


def evaluate(
    folders,
    *,
    debug_root=DEFAULT_DEBUG_ROOT,
    hid_port="",
    output_dir=DEFAULT_OUTPUT,
    hit_radius=40.0,
    ready_timeout=35.0,
    simulator_exe="",
):
    """Run all annotated sessions through live capture, Viterbi, and CH9329."""
    root = Path(debug_root).expanduser().resolve()
    selected = ([_resolve_session(value, root) for value in folders]
                if folders else _attached_sessions(root))
    if not selected:
        raise FileNotFoundError(f"{root} 下没有带人工标注的验证会话")

    isolated = Path(tempfile.mkdtemp(prefix="maplie-real-"))
    os.environ["MAPLE_DATA_DIR"] = str(isolated / "data")
    os.environ.pop("MAPLE_HEADLESS", None)
    installed_models = (
        Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        / "MapleStoryFarm" / "resources" / "models" / "lie_detector"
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
    from runtime import botrun, lie
    from runtime.lie_ensemble_pkg import track_session as solve_trajectory

    port = str(hid_port or hid.find_port(timeout=0.25) or "")
    if not port:
        raise RuntimeError("没有找到应答的 CH9329（检查小板与 CH343 串口）")
    model = lie._load_model()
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
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and hardware.hid is None:
            time.sleep(0.05)
        if hardware.hid is None:
            raise RuntimeError("CH9329 打开失败：" + str(hardware.err or "未知错误"))

        for folder in selected:
            manual, session_meta, fps = _session_info(folder)
            names = sorted(
                name for name in manual
                if isinstance(name, str) and (folder / name).is_file()
                and (folder / name).suffix.lower() in IMAGE_EXTS
            )
            if not names:
                raise RuntimeError(f"人工标注没有对应的图片：{folder}")
            available = len(names)
            first_image = cv2.imread(str(folder / names[0]), cv2.IMREAD_COLOR)
            if first_image is None:
                raise RuntimeError(f"无法读取验证图片：{folder / names[0]}")
            cropped_source = (
                first_image.shape[1] == TRACK_ROI[2]
                and first_image.shape[0] == TRACK_ROI[3]
            )
            expected_sigs = []
            for name in names:
                roi = _source_roi_image(folder / name)
                if roi is None:
                    raise RuntimeError(f"无法读取验证图片：{folder / name}")
                expected_sigs.append(_signature(roi))
            status_file = isolated / "status.json"
            step_file = isolated / "step.txt"
            status_file.unlink(missing_ok=True)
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
                "--fps", format(fps, ".4f"),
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
            deadline = time.monotonic() + ready_timeout
            hwnd = None
            status = None
            while time.monotonic() < deadline:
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
            try:
                import win32con
                import win32gui
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                win32gui.SetWindowPos(
                    hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                    win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
                    | win32con.SWP_SHOWWINDOW)
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                pass

            # Pass 1: capture the real simulator window and run production YOLO.
            session_frames = []
            capture_ok = 0
            for index, name in enumerate(names):
                _wait_frame(status_file, step_file, index, name,
                            process=simulator)
                frame, ok = _capture_confirmed(sct, origin, expected_sigs[index])
                capture_ok += int(ok)
                boxes = _detect_boxes(model, frame)
                point = manual[name]
                raw_gt = (float(point["x"]), float(point["y"]))
                if cropped_source:
                    roti = raw_gt
                    gt_client = (raw_gt[0] + TRACK_ROI[0],
                                 raw_gt[1] + TRACK_ROI[1])
                else:
                    gt_client = raw_gt
                    roti = (raw_gt[0] - TRACK_ROI[0],
                            raw_gt[1] - TRACK_ROI[1])
                session_frames.append({
                    "name": name, "boxes": boxes, "gt": list(roti),
                    "gt_client": list(gt_client),
                })
            if capture_ok != available:
                raise RuntimeError(
                    f"{folder.name} 抓屏内容与素材不一致：{capture_ok}/{available}")

            # Same scene-wide Viterbi solver used by the WebUI validation.
            trajectory = solve_trajectory({"frames": session_frames})
            tracker_errors = [math.dist(p, f["gt"])
                              for p, f in zip(trajectory, session_frames)]
            tracker_hit = sum(e <= hit_radius for e in tracker_errors) / available

            # Pass 2: drive CH9329 to every solved point and read the real cursor.
            samples = []
            for index, (name, solved) in enumerate(zip(names, trajectory)):
                _wait_frame(status_file, step_file, index, name,
                            process=simulator)
                target = (origin[0] + TRACK_ROI[0] + float(solved[0]),
                          origin[1] + TRACK_ROI[1] + float(solved[1]))
                actual = _move_and_settle(hardware, cursor_pos, target)
                if actual is None:
                    raise RuntimeError("Win32 GetCursorPos 读取失败")
                gt_client = session_frames[index]["gt_client"]
                expected = (origin[0] + gt_client[0], origin[1] + gt_client[1])
                error = math.hypot(actual[0] - expected[0],
                                   actual[1] - expected[1])
                samples.append({
                    "frame_index": index,
                    "frame_file": name,
                    "manual_gt": manual[name],
                    "manual_gt_client": gt_client,
                    "expected_screen": [expected[0], expected[1]],
                    "tracker_pos": [round(float(solved[0]), 2),
                                    round(float(solved[1]), 2)],
                    "mouse_target": [int(round(target[0])), int(round(target[1]))],
                    "actual_cursor": [int(actual[0]), int(actual[1])],
                    "error_px": round(error, 3),
                    "hit": error <= hit_radius,
                })

            frames = len(samples)
            hits = sum(bool(row["hit"]) for row in samples)
            errors = [row["error_px"] for row in samples]
            row = {
                "folder": str(folder),
                "name": folder.name,
                "frames_expected": available,
                "manual_missing_images": max(0, len(manual) - available),
                "frames_sampled": frames,
                "hits": hits,
                "hit40": hits / max(1, frames),
                "tracker_hit40": tracker_hit,
                "pass": frames == available and hits / max(1, frames) >= 0.99,
                "mean_error_px": sum(errors) / max(1, frames),
                "max_error_px": max(errors, default=0.0),
                "capture_verified": capture_ok,
                "source_cropped": cropped_source,
                "fps": fps,
                "samples": samples,
            }
            all_rows.append(row)
            print(
                f"{folder.name}: {hits}/{frames} {row['hit40'] * 100:.2f}% "
                f"tracker={tracker_hit * 100:.2f}% "
                f"mean={row['mean_error_px']:.1f}px max={row['max_error_px']:.1f}px "
                f"{'PASS' if row['pass'] else 'FAIL'}",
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
            time.sleep(0.2)

        frame_count = sum(row["frames_sampled"] for row in all_rows)
        hit_count = sum(row["hits"] for row in all_rows)
        report = {
            "schema": "maplestoryfarm.lie-real-validation/2",
            "method": "simulator screen capture + production YOLO 640+960 + WebUI scene-wide Viterbi + CH9329 + GetCursorPos",
            "debug_root": str(root),
            "hid_port": port,
            "weights": str(weights),
            "hit_radius_px": hit_radius,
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
            f"TOTAL {report['passed']}/{len(all_rows)} "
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
        description="模拟器 + 生产检测模型 + 全局 Viterbi + CH9329 + 真实光标命中率验收")
    parser.add_argument("sessions", nargs="*",
                        help="会话目录、名称或 pass/名称；省略则读取 debug 下全部人工标注会话")
    parser.add_argument("--debug-root", default=str(DEFAULT_DEBUG_ROOT))
    parser.add_argument("--hid-port", default="",
                        help="CH9329 串口；省略自动扫描 CH343")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--hit-radius", type=float, default=40.0)
    parser.add_argument("--ready-timeout", type=float, default=35.0)
    parser.add_argument("--simulator-exe", default="")
    args = parser.parse_args()
    evaluate(
        args.sessions,
        debug_root=args.debug_root,
        hid_port=args.hid_port,
        output_dir=args.output_dir,
        hit_radius=args.hit_radius,
        ready_timeout=args.ready_timeout,
        simulator_exe=args.simulator_exe,
    )


if __name__ == "__main__":
    main()

