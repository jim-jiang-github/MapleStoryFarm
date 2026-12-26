# -*- coding: utf-8 -*-
"""测谎验证集回放：YOLO 缓存/推理、实时目标选择器回放、拟人鼠标和标注视频。

这套流程由测谎 WebUI 直接调用；所有中间结果都写进应用数据目录，不再依赖
C:\\lie 下的临时脚本。人工标注只参与误差计算，不参与轨迹选择。
"""
import hashlib
import json
import math
import random
import re
import threading
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from infra import model_catalog, yolo_compat
from infra import paths as apppaths
from runtime.lie_mouse import DEFAULTS as MOUSE_DEFAULTS, simulate_mouse_path
from runtime.lie_viterbi import track_session as _legacy_track_session


def track_session(session, start=None, params=None):
    # 验证与真实挂机必须使用同一套纯因果流式跟踪器和生产参数。
    if params is None:
        from runtime.lie import LIVE_STREAM_PARAMS
        params = LIVE_STREAM_PARAMS
    return _legacy_track_session(session, start=start, params=params)

TARGET = (750, 500)
ROI = (308, 116, 1058, 616)
FRAME_W = 1508
FRAME_H = 602
HEADER_H = 62
FOOTER_H = 40
COLORS = {
    "bg": (18, 20, 28),
    "header": (27, 31, 42),
    "border": (80, 88, 105),
    "manual": (255, 224, 0),
    "target": (0, 225, 255),
    "mouse": (100, 255, 130),
    "white_shape": (0, 190, 255),
    "vortex": (255, 135, 0),
    "background_shape": (255, 70, 215),
    "text": (245, 247, 250),
    "muted": (180, 188, 202),
    "shadow": (5, 6, 10),
}
_FONT_CACHE = {}
_job_lock = threading.RLock()
_job = {
    "running": False,
    "stage": "idle",
    "label": "待机",
    "pct": 0,
    "current": "",
    "done": 0,
    "total": 0,
    "error": "",
    "root": "",
    "weights": "",
}
_thread = None


def validation_root():
    path = Path(apppaths.DATA_ROOT) / "lie_validation"
    path.mkdir(parents=True, exist_ok=True)
    return path


def videos_root():
    path = validation_root() / "videos"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_root():
    return str(apppaths.DEBUG_ROOT)


def _model_roots():
    roots = [Path(apppaths.RESOURCE_ROOT) / "models" / "lie_detector",
             Path(apppaths.DATA_ROOT) / "models" / "lie_detector",
             Path(apppaths.RES_DIR).parent / "models" / "lie_detector"]
    return [root for root in roots if root.is_dir()]


def _catalog_entries():
    try:
        return model_catalog.discover("lie_detector")
    except Exception:  # noqa: BLE001  验证工具不应因模型目录问题崩溃
        return []


def _find_model(name):
    wanted = str(name or "").strip()
    for entry in _catalog_entries():
        path = Path(entry["path"])
        if path.is_file() and wanted in (path.name, entry["id"], entry["label"]):
            return str(path.resolve())
    for root in _model_roots():
        for folder in ("", "amd_nvidia_gpu", "amd_gpu", "nvidia_gpu", "cpu", "intel_gpu"):
            candidate = Path(wanted) if not folder else Path(folder) / wanted
            path = root / candidate
            if path.is_file():
                return str(path.resolve())
    return ""


def list_models():
    names = set()
    for entry in _catalog_entries():
        path = Path(entry["path"])
        if path.is_file() and path.suffix.lower() in {".pt", ".xml"}:
            names.add(path.name)
    for root in _model_roots():
        for folder in ("", "amd_nvidia_gpu", "amd_gpu", "nvidia_gpu", "cpu", "intel_gpu"):
            names.update(p.name for p in (root / folder).glob("*.pt"))
    return sorted(names)


def default_weights():
    return _find_model("best.pt")


def config():
    with _job_lock:
        running = bool(_job["running"])
    return {
        "root": default_root(),
        "weights": default_weights(),
        "models": list_models(),
        "output": str(videos_root()),
        "running": running,
        "method": "YOLO 多候选 + 实时目标选择器 + 拟人鼠标",
    }


def _manual(folder):
    path = folder / "manual_annotations.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _image_size(path):
    with Image.open(path) as im:
        return im.size


def list_sessions(root=None, weights=None):
    base = Path(root or default_root())
    if not base.is_dir():
        raise FileNotFoundError(f"验证集目录不存在：{base}")
    cache = _cache_path(base, _resolve_weights(weights))
    cached_names = set()
    if cache.is_file():
        try:
            cached_names = {s["folder"] for s in json.loads(cache.read_text(encoding="utf-8")).get("sessions", [])}
        except (OSError, ValueError, TypeError):
            cached_names = set()
    rows = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        manual = _manual(folder)
        files = sorted(folder.glob("*.jpg"))
        if not manual or not files:
            continue
        names = {p.name for p in files}
        cropped = _image_size(files[0]) != TARGET
        rows.append({
            "folder": folder.name,
            "frames": sum(1 for name in manual if name in names),
            "cropped": cropped,
            "has_images": True,
            "cached": folder.name in cached_names,
        })
    return rows


def _resolve_weights(weights):
    path = Path(weights or default_weights())
    if path.is_file():
        return path.resolve()
    found = _find_model(path.name)
    if found:
        return Path(found)
    return path.resolve()


def _weights_digest(weights):
    h = hashlib.sha256()
    with Path(weights).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _cache_path(root, weights):
    weights = _resolve_weights(weights)
    try:
        digest = _weights_digest(weights)
    except OSError:
        digest = hashlib.sha256(str(weights).encode("utf-8")).hexdigest()
    key = hashlib.sha256(
        (str(Path(root).resolve()) + "|" + digest + "|detect-live-640-v3").encode("utf-8")
    ).hexdigest()[:16]
    return validation_root() / f"detections_{key}.json"


def _load_cache(path):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data.get("sessions"), list):
        return data
    return None


def _extract_boxes(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None or not len(boxes):
        return []
    rows = boxes.data.detach().cpu().tolist()
    return [[int(row[5]), float(row[4]),
             float(row[0]), float(row[1]), float(row[2]), float(row[3])]
            for row in rows]


def _merge_scale_boxes(groups, radius=10.0):
    merged = []
    for boxes in groups:
        for box in boxes:
            cls, conf = int(box[0]), float(box[1])
            cx = (float(box[2]) + float(box[4])) / 2.0
            cy = (float(box[3]) + float(box[5])) / 2.0
            found = None
            for row in merged:
                if row[0] != cls:
                    continue
                mx = (float(row[2]) + float(row[4])) / 2.0
                my = (float(row[3]) + float(row[5])) / 2.0
                if math.hypot(cx - mx, cy - my) <= radius:
                    found = row
                    break
            if found is None:
                merged.append([cls, conf, float(box[2]), float(box[3]),
                               float(box[4]), float(box[5])])
            else:
                found[1] = min(1.0, max(found[1], conf) + 0.25 * min(found[1], conf))
                found[2] = min(found[2], float(box[2]))
                found[3] = min(found[3], float(box[3]))
                found[4] = max(found[4], float(box[4]))
                found[5] = max(found[5], float(box[5]))
    merged.sort(key=lambda row: -row[1])
    return merged


def build_detections(root, folders, weights, progress=None):
    """Run YOLO on validation frames and cache all boxes for repeatable tests."""
    def report(stage, label, pct, current="", done=0, total=0):
        if progress:
            progress(stage, label, pct, current, done, total)

    root = Path(root)
    weights = _resolve_weights(weights)
    if not root.is_dir():
        raise FileNotFoundError(f"验证集目录不存在：{root}")
    if not weights.is_file():
        raise FileNotFoundError(f"权重文件不存在：{weights}")
    cache_path = _cache_path(root, weights)
    payload = _load_cache(cache_path) or {
        "weights": str(weights),
        "root": str(root),
        "crop_roi_fullscreen": list(ROI),
        "target_size": list(TARGET),
        "method": "YOLO live scales (640) conf=0.005 cpu; same-class merge radius 10",
        "sessions": [],
    }
    by_name = {s["folder"]: s for s in payload["sessions"]}
    folders = list(folders)
    report("detect", "读取检测缓存", 0, "", 0, len(folders))
    model = None
    for index, folder_name in enumerate(folders, 1):
        folder = root / folder_name
        manual = _manual(folder)
        files = sorted(folder.glob("*.jpg"))
        if not manual or not files:
            continue
        cached = by_name.get(folder_name)
        needed = set(manual) - {f["name"] for f in cached.get("frames", [])} if cached else set(manual)
        if cached and not needed:
            report("detect", "使用已缓存检测结果", round(index * 100 / max(1, len(folders))),
                   folder_name, index, len(folders))
            continue
        cropped = _image_size(files[0]) != TARGET
        images = []
        frames = []
        for path in files:
            name = path.name
            if name not in needed:
                continue
            with Image.open(path) as im:
                image = im.convert("RGB")
            if cropped:
                image = image.crop(ROI).resize(TARGET)
            # Ultralytics YOLO expects OpenCV-style BGR arrays. Convert explicitly
            # so validation preprocessing follows the same convention as training.
            images.append(np.asarray(image, dtype=np.uint8)[..., ::-1].copy())
            x, y = float(manual[name]["x"]), float(manual[name]["y"])
            if cropped:
                x = (x - ROI[0]) * TARGET[0] / (ROI[2] - ROI[0])
                y = (y - ROI[1]) * TARGET[1] / (ROI[3] - ROI[1])
            frames.append({"name": name, "gt": [x, y]})
        if model is None:
            report("detect", "加载 YOLO 模型", round((index - 1) * 100 / max(1, len(folders))),
                   "", index - 1, len(folders))
            yolo_compat.enable_xml_openvino_support()
            from ultralytics import YOLO  # noqa: PLC0415  延迟导入，避免拖慢服务启动
            model = YOLO(str(weights))
        if images:
            from runtime import lie

            cfg = lie.LIE_MODES.get(lie._model_mode(), {})
            configured = cfg.get("imgsz") or 640
            primary = int(configured[0]) if isinstance(configured, (list, tuple)) else int(configured)
            scales = [primary]
            scales.extend(int(value) for value in lie.LIVE_MULTI_SCALES
                          if int(value) != primary)
            grouped = [[] for _ in images]
            for imgsz in scales:
                results = model.predict(images, imgsz=imgsz, conf=0.005, verbose=False,
                                        device="cpu", batch=32)
                for index, result in enumerate(results):
                    grouped[index].append(_extract_boxes(result))
            for frame, groups in zip(frames, grouped):
                frame["boxes"] = _merge_scale_boxes(groups)
        if cached:
            merged = {f["name"]: f for f in cached.get("frames", [])}
            merged.update({f["name"]: f for f in frames})
            cached["frames"] = [merged[name] for name in manual if name in merged]
        else:
            cached = {"folder": folder_name, "cropped_from_fullscreen": cropped,
                      "manual_frames": len(manual), "frames": frames}
            by_name[folder_name] = cached
        payload["sessions"] = [by_name[name] for name in sorted(by_name)]
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        report("detect", "检测验证帧", round(index * 100 / max(1, len(folders))),
               folder_name, index, len(folders))
    return payload


def _font(size, bold=False):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            result = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = result
            return result
    result = ImageFont.load_default()
    _FONT_CACHE[key] = result
    return result


FONT_TITLE = _font(19, True)
FONT_SMALL = _font(13)
FONT_LABEL = _font(13, True)
FONT_FOOTER = _font(14)


def _label(draw, xy, text, color, font=FONT_SMALL):
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    x = max(2, min(int(x), TARGET[0] - w - 8))
    y = max(2, min(int(y), TARGET[1] - h - 7))
    draw.rectangle((x, y, x + w + 6, y + h + 5), fill=COLORS["header"])
    draw.text((x + 3, y + 1), text, fill=color, font=font)


def _marker(draw, point, color, name=None, big=False):
    x, y = int(round(point[0])), int(round(point[1]))
    r = 14 if big else 10
    draw.ellipse((x - r, y - r, x + r, y + r), outline=COLORS["shadow"], width=5)
    draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=3)
    draw.line((x - 18, y, x + 18, y), fill=color, width=2)
    draw.line((x, y - 18, x, y + 18), fill=color, width=2)
    if name:
        _label(draw, (x + 14, y - 28), name, color, FONT_LABEL)


def _trajectory(draw, points, color, width=2, every=12):
    if len(points) < 2:
        return
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    draw.line(pts, fill=COLORS["shadow"], width=width + 3, joint="curve")
    draw.line(pts, fill=color, width=width, joint="curve")
    for i in range(0, len(pts), every):
        x, y = pts[i]
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)


def _boxes_for(frame):
    rows = []
    for box in frame.get("boxes", []):
        cls, conf = int(box[0]), float(box[1])
        if (cls in (0, 1) and conf >= 0.25) or (cls == 2 and conf >= 0.01):
            rows.append((cls, conf, box[2], box[3], box[4], box[5]))
    rows.sort(key=lambda row: {2: 0, 0: 1, 1: 2}.get(row[0], 9))
    return rows


def _draw_boxes(draw, boxes):
    for cls, conf, x1, y1, x2, y2 in boxes:
        color, short = (
            (COLORS["background_shape"], "BG") if cls == 2 else
            (COLORS["white_shape"], "W") if cls == 0 else
            (COLORS["vortex"], "V")
        )
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        ty = y1 - 19 if y1 >= 22 else min(y2 + 3, TARGET[1] - 22)
        _label(draw, (x1, ty), f"{short} {conf:.2f}", color, FONT_LABEL)


def _swatch(draw, x, y, color, text):
    draw.rectangle((x, y + 2, x + 13, y + 15), outline=color, width=2)
    draw.text((x + 19, y), text, fill=COLORS["text"], font=FONT_FOOTER)
    return x + 23 + draw.textlength(text, font=FONT_FOOTER) + 22


def render_validation_frame(image, frame, target, mouse_path, manual_path,
                            index, total, session_name, fps, error,
                            mouse_error, reaction_ms):
    canvas = Image.new("RGB", (FRAME_W, FRAME_H), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, FRAME_W, HEADER_H - 1), fill=COLORS["header"])
    draw.rectangle((TARGET[0], HEADER_H, TARGET[0] + 7, HEADER_H + TARGET[1] - 1),
                   fill=COLORS["border"])
    left = image.copy()
    ld = ImageDraw.Draw(left)
    _trajectory(ld, manual_path[:index + 1], COLORS["manual"], width=2)
    _marker(ld, manual_path[index], COLORS["manual"], "人工", big=True)
    canvas.paste(left, (0, HEADER_H))
    right = image.copy()
    rd = ImageDraw.Draw(right)
    _draw_boxes(rd, _boxes_for(frame))
    _trajectory(rd, target[:index + 1], COLORS["target"], width=2, every=15)
    _trajectory(rd, mouse_path[:index + 1], COLORS["mouse"], width=3, every=10)
    _marker(rd, target[index], COLORS["target"], "目标", big=True)
    _marker(rd, mouse_path[index], COLORS["mouse"], "鼠标", big=True)
    _marker(rd, manual_path[index], COLORS["manual"], big=False)
    canvas.paste(right, (TARGET[0] + 8, HEADER_H))
    draw.text((12, 8), f"人工标注  |  {session_name}", fill=COLORS["text"], font=FONT_TITLE)
    draw.text((12, 35), f"帧 {index + 1:03d}/{total:03d}  fps={fps:.2f}",
              fill=COLORS["muted"], font=FONT_SMALL)
    draw.text((TARGET[0] + 20, 8),
              f"YOLO + Viterbi 跟踪 + 拟人鼠标  |  目标误差 {error:.1f}px",
              fill=COLORS["text"], font=FONT_TITLE)
    draw.text((TARGET[0] + 20, 35),
              f"鼠标-目标 {mouse_error:.1f}px  反应 {reaction_ms:.0f}ms",
              fill=COLORS["muted"], font=FONT_SMALL)
    y = HEADER_H + TARGET[1] + 9
    x = 12
    x = _swatch(draw, x, y, COLORS["manual"], "人工点/轨迹")
    x = _swatch(draw, x, y, COLORS["target"], "目标点/轨迹")
    x = _swatch(draw, x, y, COLORS["mouse"], "拟人鼠标轨迹")
    x = _swatch(draw, x, y, COLORS["white_shape"], "W")
    x = _swatch(draw, x, y, COLORS["vortex"], "V")
    _swatch(draw, x, y, COLORS["background_shape"], "BG")
    return canvas


def _fps(folder):
    path = folder / "session.json"
    if not path.is_file():
        return 15.0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 15.0
    return min(20.0, max(10.0, float(data.get("record_fps")
                                     or data.get("avg_record_fps") or 15.0)))


def _safe_name(name):
    clean = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).name)
    return clean or "session"


def status():
    with _job_lock:
        result = dict(_job)
    return result


def latest_report():
    path = validation_root() / "report.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def video_path(name):
    safe = Path(name).name
    if not safe.endswith(".mp4") or safe != _safe_name(safe):
        return None
    for path in videos_root().rglob(safe):
        if path.is_file():
            return path
    return None


def _set_progress(stage, label, pct, current="", done=0, total=0):
    with _job_lock:
        _job.update({"stage": stage, "label": label, "pct": round(float(pct), 1),
                     "current": current, "done": int(done), "total": int(total)})


def start_validation(root, weights, folders=None):
    with _job_lock:
        if _job["running"]:
            return {"ok": False, "msg": "已有验证任务在运行"}
        root = str(Path(root or default_root()).resolve())
        weights = str(_resolve_weights(weights))
        if not Path(root).is_dir():
            return {"ok": False, "msg": f"验证集目录不存在：{root}"}
        if not Path(weights).is_file():
            return {"ok": False, "msg": f"权重文件不存在：{weights}"}
        if folders is None:
            folders = [row["folder"] for row in list_sessions(root)]
        folders = [_safe_name(name) for name in folders]
        if not folders:
            return {"ok": False, "msg": "没有选择验证集"}
        _job.update({"running": True, "stage": "starting", "label": "准备中",
                     "pct": 0, "current": "", "done": 0, "total": len(folders),
                     "error": "", "root": root, "weights": weights})
    global _thread
    _thread = threading.Thread(target=_run_validation, args=(root, weights, folders),
                               daemon=True, name="lie-validation")
    _thread.start()
    return {"ok": True, **status()}


def _run_validation(root, weights, folders):
    try:
        payload = build_detections(root, folders, weights, _set_progress)
        sessions = {s["folder"]: s for s in payload.get("sessions", [])}
        out_dir = videos_root() / _safe_name(Path(weights).stem)
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "method": "YOLO 多候选 + Viterbi 连续轨迹 + 拟人鼠标；人工标注仅计算误差",
            "weights": str(weights),
            "root": str(root),
            "sessions": [],
        }
        total = len(folders)
        for done, folder_name in enumerate(folders, 1):
            session = sessions.get(folder_name)
            folder = Path(root) / folder_name
            if not session or not folder.is_dir():
                continue
            _set_progress("track", "生成标注视频", round(done * 100 / max(1, total)),
                          folder_name, done - 1, total)
            fps = _fps(folder)
            target = track_session(session)
            manual = [tuple(frame["gt"]) for frame in session["frames"]]
            seed = zlib.crc32(folder_name.encode("utf-8")) & 0xFFFFFFFF
            reaction_ms = random.Random(seed).uniform(*MOUSE_DEFAULTS["reaction_delay"]) * 1000.0
            mouse = simulate_mouse_path(target, fps, TARGET[0], TARGET[1], seed=seed)
            errors = [math.dist(p, g) for p, g in zip(target, manual)]
            mouse_errors = [math.dist(p, m) for p, m in zip(target, mouse)]
            jumps = [math.dist(target[i], target[i - 1]) for i in range(1, len(target))]
            files = {p.name: p for p in folder.glob("*.jpg")}
            video = out_dir / f"{_safe_name(folder_name)}_human_mouse.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (FRAME_W, FRAME_H))
            if not writer.isOpened():
                raise RuntimeError(f"无法创建视频：{video}")
            try:
                for i, (frame, manual_point) in enumerate(zip(session["frames"], manual)):
                    path = files.get(frame["name"])
                    if path is None:
                        continue
                    with Image.open(path) as im:
                        image = im.convert("RGB")
                    if image.size != TARGET:
                        image = image.crop(ROI).resize(TARGET)
                    canvas = render_validation_frame(
                        image, frame, target, mouse, manual, i, len(session["frames"]),
                        folder_name, fps, errors[i], mouse_errors[i], reaction_ms,
                    )
                    writer.write(np.asarray(canvas)[:, :, ::-1].copy())
            finally:
                writer.release()
            cap = cv2.VideoCapture(str(video))
            readback = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            report["sessions"].append({
                "folder": folder_name,
                "frames": len(session["frames"]),
                "readback": readback,
                "hit25": sum(e <= 25 for e in errors) / max(1, len(errors)),
                "hit40": sum(e <= 40 for e in errors) / max(1, len(errors)),
                "hit60": sum(e <= 60 for e in errors) / max(1, len(errors)),
                "mean_error": sum(errors) / max(1, len(errors)),
                "mouse_mean_error": sum(mouse_errors) / max(1, len(mouse_errors)),
                "reaction_ms": reaction_ms,
                "max_jump": max(jumps, default=0.0),
                "video": video.name,
            })
            _set_progress("track", "生成标注视频", round(done * 100 / max(1, total)),
                          folder_name, done, total)
        frames = sum(s["frames"] for s in report["sessions"])
        if frames:
            report["overall"] = {
                "frames": frames,
                "hit25": sum(s["hit25"] * s["frames"] for s in report["sessions"]) / frames,
                "hit40": sum(s["hit40"] * s["frames"] for s in report["sessions"]) / frames,
                "hit60": sum(s["hit60"] * s["frames"] for s in report["sessions"]) / frames,
                "mean_error": sum(s["mean_error"] * s["frames"] for s in report["sessions"]) / frames,
                "mouse_mean_error": sum(s["mouse_mean_error"] * s["frames"] for s in report["sessions"]) / frames,
                "max_jump": max(s["max_jump"] for s in report["sessions"]),
            }
        report_path = validation_root() / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        _set_progress("done", "完成", 100, "", total, total)
    except Exception as exc:  # noqa: BLE001
        with _job_lock:
            _job["error"] = f"{type(exc).__name__}: {exc}"
            _job["stage"] = "error"
            _job["label"] = "失败"
    finally:
        with _job_lock:
            _job["running"] = False
