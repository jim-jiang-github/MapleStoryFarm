# -*- coding: utf-8 -*-
"""用纯 CPU / OpenVINO 测谎模型跑 12 个验证集，输出成功率和命中率。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "webui"))

from PIL import Image
from ultralytics import YOLO

from runtime.lie_viterbi import track_session

TARGET = (750, 500)
ROI = (308, 116, 1058, 616)
SESSIONS = (
    "20261209-235246-906",
    "20261210-002244-022",
    "20261210-005510-222",
    "20261212-113558-786",
    "20261212-160900-095",
    "20261212-165959-266",
    "20261213-005602-365",
    "20261213-155206-649",
    "20261213-170807-220",
    "20261213-192207-709",
    "20261213-200507-620",
    "20261213-204907-577",
)


def default_root() -> Path:
    return Path.home() / "Downloads" / "lie_debug"


def default_model() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return (Path(appdata) / "MapleStoryFarm" / "resources" / "models"
            / "lie_detector" / "cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="CPU OpenVINO 测谎验证集测试")
    parser.add_argument("--root", type=Path, default=default_root(),
                        help="验证集根目录，默认 ~/Downloads/lie_debug")
    parser.add_argument("--model", type=Path, default=default_model(),
                        help="OpenVINO 模型目录")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("report_cpu.json"),
                        help="报告输出路径")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(__file__).with_name("cache"),
                        help="检测框缓存目录")
    parser.add_argument("--no-cache", action="store_true",
                        help="忽略缓存，重新推理全部帧")
    return parser.parse_args()


def model_digest(model: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in model.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(model)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def read_manual(folder: Path):
    path = folder / "manual_annotations.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_frames(folder: Path, manual: dict, names=None):
    files = {p.name: p for p in folder.glob("*.jpg")}
    names = sorted(manual if names is None else names)
    images = []
    frames = []
    for name in names:
        path = files.get(name)
        if path is None or name not in manual:
            continue
        with Image.open(path) as image:
            image = image.convert("RGB")
        cropped = image.size != TARGET
        if cropped:
            image = image.crop(ROI).resize(TARGET)
        x, y = float(manual[name]["x"]), float(manual[name]["y"])
        if cropped:
            x = (x - ROI[0]) * TARGET[0] / (ROI[2] - ROI[0])
            y = (y - ROI[1]) * TARGET[1] / (ROI[3] - ROI[1])
        frames.append({"name": name, "gt": [x, y]})
        images.append(image)
    return frames, images


def extract_boxes(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None or not len(boxes):
        return []
    rows = boxes.data.detach().cpu().tolist()
    return [[int(row[5]), float(row[4]),
             float(row[0]), float(row[1]), float(row[2]), float(row[3])]
            for row in rows]


def load_cache(path: Path):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data.get("sessions"), dict):
        return data
    return None


def detect_session(folder: Path, model, cache: dict, digest: str, use_cache: bool):
    manual = read_manual(folder)
    if not manual:
        return None
    cached = cache["sessions"].get(folder.name)
    cached_names = {f["name"] for f in cached.get("frames", [])} if cached else set()
    needed = set(manual) - cached_names
    if needed:
        frames, images = load_frames(folder, manual, needed)
        if images:
            results = model.predict(images, imgsz=640, conf=0.005, verbose=False,
                                    device="cpu", batch=32)
            for frame, result in zip(frames, results):
                frame["boxes"] = extract_boxes(result)
        merged = {f["name"]: f for f in (cached or {}).get("frames", [])}
        merged.update({f["name"]: f for f in frames})
        cached = {
            "model_digest": digest,
            "manual_frames": len(manual),
            "frames": [merged[name] for name in sorted(manual) if name in merged],
        }
        cache["sessions"][folder.name] = cached
    else:
        cached["frames"] = [f for f in cached["frames"] if f["name"] in manual]
    return cached["frames"]


def session_metrics(frames, path):
    errors = [math.dist(point, frame["gt"]) for frame, point in zip(frames, path)]
    jumps = [math.dist(path[i], path[i - 1]) for i in range(1, len(path))]
    return {
        "frames": len(frames),
        "path_frames": len(path),
        "success": len(path) == len(frames) and bool(frames),
        "hit25": sum(e <= 25 for e in errors) / max(1, len(errors)),
        "hit40": sum(e <= 40 for e in errors) / max(1, len(errors)),
        "hit60": sum(e <= 60 for e in errors) / max(1, len(errors)),
        "mean_error": sum(errors) / max(1, len(errors)),
        "max_error": max(errors, default=0.0),
        "max_jump": max(jumps, default=0.0),
    }


def aggregate(rows):
    frames = sum(row["frames"] for row in rows)
    def weighted(name):
        return sum(row[name] * row["frames"] for row in rows) / max(1, frames)
    return {
        "sessions": len(rows),
        "successful_sessions": sum(1 for row in rows if row["success"]),
        "session_success_rate": sum(1 for row in rows if row["success"]) / max(1, len(rows)),
        "frames": frames,
        "hit25": weighted("hit25"),
        "hit40": weighted("hit40"),
        "hit60": weighted("hit60"),
        "mean_error": weighted("mean_error"),
        "max_error": max(row["max_error"] for row in rows),
        "max_jump": max(row["max_jump"] for row in rows),
    }


def main():
    args = parse_args()
    root = args.root.resolve()
    model_path = args.model.resolve()
    if not root.is_dir():
        raise SystemExit(f"验证集目录不存在：{root}")
    if not model_path.is_dir():
        raise SystemExit(f"CPU OpenVINO 模型目录不存在：{model_path}")
    model_file = model_path / "best.xml"
    if not model_file.is_file():
        raise SystemExit(f"CPU OpenVINO 模型文件不存在：{model_file}")
    digest = model_digest(model_path)
    cache_path = args.cache_dir.resolve() / f"detections_{digest}.json"
    cache = load_cache(cache_path) if not args.no_cache else None
    if cache is None:
        cache = {"model": str(model_path), "model_digest": digest, "sessions": {}}
    cache["model"] = str(model_path)
    cache["model_digest"] = digest

    print(f"验证集：{root}")
    print(f"CPU 模型：{model_path}")
    model = YOLO(str(model_file), task="detect")
    rows = []
    for index, name in enumerate(SESSIONS, 1):
        folder = root / name
        if not folder.is_dir():
            print(f"[{index:02d}/{len(SESSIONS)}] 缺少目录，跳过：{name}")
            continue
        frames = detect_session(folder, model, cache, digest, not args.no_cache)
        if not frames:
            print(f"[{index:02d}/{len(SESSIONS)}] 没有标注帧，跳过：{name}")
            continue
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")),
                              encoding="utf-8")
        path = track_session({"frames": frames})
        metrics = session_metrics(frames, path)
        metrics["folder"] = name
        rows.append(metrics)
        print(f"[{index:02d}/{len(SESSIONS)}] {name} "
              f"frames={metrics['frames']} hit25={metrics['hit25']:.2%} "
              f"hit40={metrics['hit40']:.2%} mean={metrics['mean_error']:.2f}px")

    report = {
        "method": "YOLO OpenVINO CPU + 实时目标选择器回放；人工标注只计算误差",
        "root": str(root),
        "model": str(model_path),
        "model_digest": digest,
        "roi": list(ROI),
        "target_size": list(TARGET),
        "inference": {"imgsz": 640, "conf": 0.005, "device": "cpu", "batch": 32},
        "success_definition": "验证集完成检测、轨迹求解，且轨迹帧数等于人工标注帧数",
        "hit_definition": "轨迹点相对人工标注的欧氏误差不超过 25/40/60 像素的帧比例",
        "sessions": rows,
        "overall": aggregate(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n汇总")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
    print(f"报告：{args.output}")


if __name__ == "__main__":
    main()
